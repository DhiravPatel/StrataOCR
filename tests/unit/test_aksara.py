"""Aksara segmentation (spec v2 §3.4) and the aksara error rate (§13.1)."""

import importlib.util
import random
import unicodedata
from pathlib import Path

import pytest

from strataocr.core.aksara import aksaras, category
from strataocr.core.indic_syllabic import RANGES, UCD_VERSION
from strataocr.core.unicode import graphemes, normalize
from strataocr.evaluation.metrics import clustered_breakdown, evaluate_pairs, pair_counts

ROOT = Path(__file__).resolve().parents[2]


def _generator():
    spec = importlib.util.spec_from_file_location("gen_indic_syllabic", ROOT / "scripts/gen_indic_syllabic.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_generated_table_matches_the_pinned_ucd_source():
    gen = _generator()
    assert gen.UCD_VERSION == UCD_VERSION == unicodedata.unidata_version  # NFC and the tables use one UCD
    expected = gen.render(gen.SOURCE.read_bytes())
    assert (ROOT / "strataocr/core/indic_syllabic.py").read_text(encoding="utf-8") == expected


def test_generator_rejects_a_modified_source():
    gen = _generator()
    with pytest.raises(SystemExit, match="does not match the pin"):
        gen.render(gen.SOURCE.read_bytes() + b"\n")


def test_table_is_sorted_disjoint_and_consistent_with_unicodedata():
    for (s0, e0, _), (s1, _, _) in zip(RANGES, RANGES[1:], strict=False):
        assert s0 <= e0 < s1
    for s, e, cat in RANGES:
        for cp in range(s, e + 1):
            ch = chr(cp)
            if cat == "Virama":
                assert unicodedata.combining(ch) == 9, hex(cp)
            if cat == "Vowel_Dependent":
                assert unicodedata.category(ch) in ("Mn", "Mc"), hex(cp)
            if cat == "Consonant" and unicodedata.name(ch, ""):
                assert unicodedata.category(ch) == "Lo", hex(cp)
    assert category("क") == "Consonant" and category("a") is None and category("‍") == "Joiner"


@pytest.mark.parametrize(("text", "expected"), [
    ("नमस्ते", ["न", "म", "स्ते"]),
    ("क्षत्रिय", ["क्ष", "त्रि", "य"]),
    ("स्त्री", ["स्त्री"]),
    ("বাংলা র্ক", ["বাং", "লা", " ", "র্ক"]),
    ("ಕನ್ನಡ", ["ಕ", "ನ್ನ", "ಡ"]),                       # \X (regex) splits ನ್ನ: Kannada is not an InCB linker
    ("ਪ੍ਰੇਮ ਪੱਕਾ", ["ਪ੍ਰੇ", "ਮ", " ", "ਪੱ", "ਕਾ"]),      # Gurmukhi subjoined ra; addak is a modifier
    ("తెలుగు ప్రశ్న", ["తె", "లు", "గు", " ", "ప్ర", "శ్న"]),
    ("ന്റെ ക്ക ർ", ["ന്റെ", " ", "ക്ക", " ", "ർ"]),
    ("தமிழ் கற்க", ["த", "மி", "ழ்", " ", "க", "ற்", "க"]),  # Tamil pulli does not join
    ("க்ஷேத்ரம் ஸ்ரீ", ["க்ஷே", "த்", "ர", "ம்", " ", "ஸ்ரீ"]),  # except the KSSA and SHRI ligatures
    ("ൎക", ["ൎക"]),                                       # dot reph joins the next consonant
    ("क्‌ष", ["क्‌", "ष"]),                      # ZWNJ: explicit virama, two units
    ("क्‍ष", ["क्‍ष"]),                          # ZWJ: half form, one unit
    ("ന്‍ക", ["ന്‍", "ക"]),                      # old chillu encoding
    ("इि", ["इि"]),                                       # orphan vowel sign stays with its predecessor
    ("Hello, é! 42", list("Hello, ") + ["é", "!", " ", "4", "2"]),
])
def test_segmentation_examples(text, expected):
    text = normalize(text)
    assert aksaras(text) == [normalize(e) for e in expected]


def test_non_indic_text_segments_as_graphemes():
    s = "Ünïcode, naïve café — 3.14 é"
    assert aksaras(s) == graphemes(s)


SCRIPT_BLOCKS = {"Devanagari": 0x0900, "Bengali": 0x0980, "Gurmukhi": 0x0A00, "Gujarati": 0x0A80, "Tamil": 0x0B80,
                 "Telugu": 0x0C00, "Kannada": 0x0C80, "Malayalam": 0x0D00}


def _chars(block: int, cat: str) -> list[str]:
    return [chr(cp) for cp in range(block, block + 0x80)
            if category(chr(cp)) == cat and unicodedata.name(chr(cp), "") and normalize(chr(cp)) == chr(cp)]


@pytest.mark.parametrize("script", sorted(SCRIPT_BLOCKS))
def test_generated_valid_syllables_segment_one_to_one(script):
    """Random valid syllables (spec grammar) joined together segment back into exactly those syllables."""
    block = SCRIPT_BLOCKS[script]
    cons, matras = _chars(block, "Consonant"), _chars(block, "Vowel_Dependent")
    virama = _chars(block, "Virama")[0]
    mods = _chars(block, "Bindu") + _chars(block, "Visarga")
    rng = random.Random(20261203)
    for _ in range(200):
        syllables = []
        for _ in range(rng.randint(1, 6)):
            n_cons = 1 if script == "Tamil" else rng.randint(1, 3)
            syl = virama.join(rng.choice(cons) for _ in range(n_cons))
            if rng.random() < 0.6:
                syl += rng.choice(matras)
            elif script == "Tamil" and rng.random() < 0.3:
                syl += virama
            if mods and rng.random() < 0.2:
                syl += rng.choice(mods)
            syllables.append(syl)
        text = "".join(syllables)
        if normalize(text) != text:  # composed matra sequences: NFC changes the string, skip
            continue
        assert aksaras(text) == syllables, (script, syllables)


def test_aksara_counts_in_metrics():
    c = pair_counts("क्षत्रिय", "क्षत्रय")
    assert (c["aks"], c["aks_err"]) == (3, 1)
    assert (c["graphs"], c["chars"]) == (3, 8)
    o = evaluate_pairs([("ಕನ್ನಡ", "ಕನಡ", "kn")])["strict"]["overall"]
    assert o["aksaras"] == 3 and o["aksara_errors"] == 1 and o["aer"] == round(1 / 3, 6)


def test_clustered_breakdown_reports_aer_only_with_aksara_counts():
    rows = [{"group": "hi", "cluster": f"p{i}", "char_err": 1, "chars": 10, "graph_err": 1, "graphs": 5,
             "aks_err": 1, "aks": 4} for i in range(12)]
    out = clustered_breakdown(rows)["hi"]
    assert out["aer"] == 0.25 and out["aer_ci95"] == [0.25, 0.25]
    legacy = clustered_breakdown([{k: v for k, v in r.items() if k not in ("aks", "aks_err")} for r in rows])["hi"]
    assert "aer" not in legacy and legacy["cer"] == 0.1
