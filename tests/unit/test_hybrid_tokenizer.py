"""Hybrid aksara tokenizer (spec v2 §3.3, ADR-0033)."""

import json

import pytest
import torch

from strataocr.core.errors import ValidationFailed
from strataocr.core.unicode import normalize
from strataocr.recognition.decode import beam_decode, greedy_decode, script_consistent_decode
from strataocr.recognition.tokenizer import (
    HybridAksaraTokenizer,
    build_hybrid_vocab,
    build_standard_vocab,
    load_tokenizer,
    tokenizer_from_dict,
)

BASE = build_standard_vocab()
TEXTS = ["नमस्ते दुनिया क्षेत्र", "प्रश्न क्षेत्र नमस्ते", "മലയാളം ന്നു ന്നു", "தமிழ் க்ஷ", "Hello 123", "ಕನ್ನಡ ಕನ್ನಡ"] * 3


@pytest.fixture(scope="module")
def tok():
    t, _ = build_hybrid_vocab(BASE, TEXTS, min_count=3)
    return t


def test_round_trip_for_every_script_and_unseen_clusters(tok):
    samples = TEXTS + ["অসমীয়া বাংলা", "ગુજરાતી", "ਪੰਜਾਬੀ", "తెలుగు", "ಕ್ಷ್ಮ", "a‍b", "₹ 1,234.50 — “quote”",
                       "നൻമ ൻ", "ஸ்ரீ"]
    for s in samples:
        assert tok.decode(tok.encode(s)) == normalize(s)


def test_frequent_aksaras_are_single_tokens_and_rare_ones_are_spelled(tok):
    assert "क्षे" in tok.tokens and "ന്നു" in tok.tokens
    ids = tok.encode("क्षेत्र")
    assert tok.tokens[ids[0]] == "क्षे"
    rare = "ঙ্ক্ষ"  # never in the training texts: spelled with code points
    assert [tok.tokens[i] for i in tok.encode(rare)] == list(normalize(rare))
    assert len(tok.encode("नमस्ते")) < len(BASE.encode("नमस्ते"))


def test_invalid_vocabularies_are_refused():
    with pytest.raises(ValidationFailed, match="one Indic aksara"):
        HybridAksaraTokenizer(tokens=(*BASE.tokens, "कम"))  # two aksaras
    with pytest.raises(ValidationFailed, match="one Indic aksara"):
        HybridAksaraTokenizer(tokens=(*BASE.tokens, "ab"))  # not Indic
    with pytest.raises(ValidationFailed, match="outside the vocabulary"):
        HybridAksaraTokenizer(tokens=("<blank>", "क", "्", "क्ष"))  # ष is not a code-point token
    with pytest.raises(ValidationFailed, match="duplicate"):
        HybridAksaraTokenizer(tokens=(*BASE.tokens, "क्ष", "क्ष"))


def test_serialisation_and_type_dispatch(tok, tmp_path):
    tok.save(tmp_path / "v.json")
    back = load_tokenizer(tmp_path / "v.json")
    assert isinstance(back, HybridAksaraTokenizer) and back.tokens == tok.tokens and back.sha256 == tok.sha256
    assert tokenizer_from_dict(BASE.to_dict()).sha256 == BASE.sha256  # code-point vocabularies load as before
    assert json.loads((tmp_path / "v.json").read_text())["type"] == "hybrid_aksara"
    assert tok.sha256 != BASE.sha256


def test_vocabulary_is_deterministic_and_thresholded():
    a, rep = build_hybrid_vocab(BASE, TEXTS, min_count=3)
    b, _ = build_hybrid_vocab(BASE, list(reversed(TEXTS)), min_count=3)
    assert a.tokens == b.tokens  # order does not depend on the input order
    c, _ = build_hybrid_vocab(BASE, TEXTS, min_count=100)
    assert c.tokens == BASE.tokens
    assert rep["aksara_tokens"] == len(a) - len(BASE)
    assert rep["scripts"]["Devanagari"]["multi_codepoint_covered"] > 0.5


def _log_probs(tok, path):
    """(T, 1, C) log-probs whose best path is ``path`` (token ids, 0 = blank)."""
    lp = torch.full((len(path), 1, len(tok)), -20.0)
    for t, k in enumerate(path):
        lp[t, 0, k] = -0.1
    return lp


def test_decoders_keep_one_score_per_code_point(tok):
    k = tok.tokens.index("क्षे")
    t = tok.tokens.index("त")
    path = [k, 0, t]
    lens = torch.tensor([len(path)])
    for d in (greedy_decode(_log_probs(tok, path), lens, tok)[0],
              script_consistent_decode(_log_probs(tok, path), lens, tok)[0],
              beam_decode(_log_probs(tok, path), lens, tok, 4)[0]):
        assert d.text == "क्षेत"
        assert len(d.char_scores) == len(d.text) == 5
