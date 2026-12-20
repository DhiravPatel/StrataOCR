"""Language model that re-ranks uncertain words (ADR-0040)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
import torch

from strataocr.pipeline.calibration import config_fingerprint
from strataocr.pipeline.ocr import PipelineConfig, _check_config, pipeline_config_with
from strataocr.recognition.decode import _token_scripts
from strataocr.recognition.language_model import WordLanguageModel, _model, aligned_scores, n_best
from strataocr.recognition.tokenizer import load_tokenizer

ROOT = Path(__file__).resolve().parents[2]
TOK = load_tokenizer(ROOT / "configs/recognition/vocab-v1.json")
SCRIPTS = _token_scripts(TOK)


def rows(steps: list[dict[str, float]]) -> torch.Tensor:
    """One time step per dict of token -> probability, with a blank step after each; the rest is spread thinly."""
    out = []
    for step in steps:
        p = torch.full((len(TOK.tokens),), 1e-6)
        for token, prob in step.items():
            p[TOK.tokens.index(token)] = prob
        blank = torch.full((len(TOK.tokens),), 1e-6)
        blank[TOK.blank_index] = 1.0
        out += [p.log(), blank.log()]
    return torch.stack(out)


def choose(text: str, steps: list[dict[str, float]], weight: float = 0.5) -> str:
    return WordLanguageModel(weight).choose(text, [rows(steps)], TOK.tokens, SCRIPTS, TOK.blank_index)


def test_search_matches_a_hand_count():
    # tokens: blank, a, b. Two steps; "a" = a-a, a-blank, blank-a
    p = torch.tensor([[0.5, 0.4, 0.1], [0.3, 0.6, 0.1]]).log()
    best = dict(n_best(p, [True, True, True], 0))
    assert math.exp(best[(1,)]) == pytest.approx(0.4 * 0.6 + 0.4 * 0.3 + 0.5 * 0.6)
    assert math.exp(best[()]) == pytest.approx(0.15)
    assert sum(math.exp(v) for v in best.values()) == pytest.approx(1.0)
    assert (2,) not in dict(n_best(p, [True, True, False], 0))


def test_a_near_tie_goes_to_the_real_spelling_and_clear_evidence_stays():
    near = [{"t": 1}, {"b": 0.52, "h": 0.48}, {"e": 1}]
    assert choose("tbe", near) == "the"
    assert choose("tbe", [{"t": 1}, {"b": 0.9999, "h": 1e-5}, {"e": 1}]) == "tbe"
    hindi = [{"न": 1}, {"ह": 1}, {"ी": 0.55, "ा": 0.02, "ि": 0.45}, {"ं": 1}]
    assert choose("नहिं", hindi) == "नहीं"


def test_numbers_marks_and_mixed_scripts_are_left_alone():
    near = [{"1": 0.5, "l": 0.5}, {"0": 0.5, "o": 0.5}]
    assert choose("10", near) == "10"
    assert choose("।", [{"।": 0.6, "l": 0.4}]) == "।"
    assert choose("aक", [{"a": 0.6, "e": 0.4}, {"क": 0.6, "फ": 0.4}]) == "aक"


@pytest.mark.parametrize(("good", "bad"), [("the", "tbe"), ("है", "हे़"), ("ગુજરાત", "ગુજરાલ"), ("ഒരു", "ഒറു"),
                                           ("করে", "কবে়"), ("ਹੈ", "ਹੇੈ"), ("மற்றும்", "மறறும்")])
def test_every_script_prefers_its_words(good, bad):
    from strataocr.core.unicode import char_script

    model = _model(char_script(good[0]))
    assert model is not None and model.bonus(good, 0.5) > model.bonus(bad, 0.5)


def test_letter_chances_sum_to_at_most_one():
    model = _model("Latin")
    assert model is not None
    for history in ("^^^^", "^^th", "zzzz"):
        total = sum(model._p(history, c) for c in model.counts[0][""])
        assert 0.5 < total <= 1.0 + 1e-9


def test_changed_letters_never_look_more_certain():
    assert aligned_scores("tbe", "the", [0.9, 0.4, 0.8]) == [0.9, 0.4, 0.8]
    assert aligned_scores("ab", "axb", [0.9, 0.7]) == [0.9, 0.7, 0.7]
    assert aligned_scores("abc", "ab", [0.9]) == [0.9, 0.9]


def test_on_by_default_and_checked():
    assert PipelineConfig().lm_weight == 0.5 and PipelineConfig().use_partner
    off = pipeline_config_with({"lm_weight": None})
    assert off.lm_weight is None and config_fingerprint(off) != config_fingerprint(PipelineConfig())
    for bad in (0.0, -1.0, 9.0):
        with pytest.raises(ValueError, match="lm_weight"):
            _check_config(pipeline_config_with({"lm_weight": bad}))
        with pytest.raises(ValueError, match="weight"):
            WordLanguageModel(bad)


def test_runs_inside_the_recognizer(tmp_path):
    from types import SimpleNamespace

    import numpy as np

    from strataocr.recognition.inference import Recognizer
    from strataocr.recognition.model import RecognizerConfig, StrataRecNet

    torch.manual_seed(0)
    net = StrataRecNet(RecognizerConfig(vocab_size=len(TOK.tokens), channels=[8, 8, 8, 8], hidden_size=16))
    rec = Recognizer(net, TOK, SimpleNamespace(), "cpu", 512)
    images = [np.random.default_rng(i).integers(0, 255, (48, 60 + 20 * i), dtype=np.uint8) for i in range(4)]
    plain, ranked = rec.recognize(images), rec.recognize(images, language_model=WordLanguageModel(0.5))
    for a, b in zip(plain, ranked, strict=True):
        assert (a.score, a.min_char_score) == (b.score, b.min_char_score) and len(b.char_scores) == len(b.text)
    with pytest.raises(ValueError, match="greedy"):
        rec.recognize(images, beam_width=4, language_model=WordLanguageModel(0.5))
    assert json.dumps([r.text for r in ranked])


def test_word_lists_ship_with_the_installed_package():
    import tomllib

    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["tool"]["setuptools"]["package-data"]
    shipped = {p for pattern in data["strataocr"] for p in (ROOT / "strataocr").glob(pattern)}
    assert set((ROOT / "strataocr/synthetic/lexicon/words").glob("*.txt")) <= shipped


def test_two_recognizers_share_the_decision():
    from strataocr.recognition.language_model import reading_log_probs

    first, second = rows([{"4": 0.55, "9": 0.45}]), rows([{"9": 0.9, "4": 0.1}])
    lm = WordLanguageModel(0.5)
    assert lm.choose("4", [first], TOK.tokens, SCRIPTS, TOK.blank_index) == "4"  # alone, numbers stay as read
    assert lm.choose("4", [first, second], TOK.tokens, SCRIPTS, TOK.blank_index) == "9"
    assert lm.choose("aक", [first, second], TOK.tokens, SCRIPTS, TOK.blank_index) == "aक"
    four, nine = (TOK.tokens.index(c) for c in "49")
    got = reading_log_probs([first, second], [(four,), (nine,)], TOK.blank_index)
    assert got == pytest.approx([(math.log(0.55) + math.log(0.1)) / 2, (math.log(0.45) + math.log(0.9)) / 2], abs=0.01)


def test_partner_must_match_and_is_really_used():
    from types import SimpleNamespace

    import numpy as np

    from strataocr.recognition.inference import Recognizer
    from strataocr.recognition.model import RecognizerConfig, StrataRecNet

    def recognizer(seed: int, height: int = 48) -> Recognizer:
        torch.manual_seed(seed)
        cfg = RecognizerConfig(vocab_size=len(TOK.tokens), channels=[8, 8, 8, 8], hidden_size=16, input_height=height)
        return Recognizer(StrataRecNet(cfg), TOK, SimpleNamespace(), "cpu", 512)

    a, b = recognizer(0), recognizer(1)
    calls = []
    real = b.model.forward
    b.model.forward = lambda *x: calls.append(1) or real(*x)
    images = [np.random.default_rng(i).integers(0, 255, (48, 80), dtype=np.uint8) for i in range(3)]
    out = a.recognize(images, language_model=WordLanguageModel(0.5), partner=b)
    assert calls and len(out) == 3 and all(len(r.char_scores) == len(r.text) for r in out)
    with pytest.raises(ValueError, match="same vocabulary"):
        a.recognize(images, language_model=WordLanguageModel(0.5), partner=recognizer(1, 64))
    with pytest.raises(ValueError, match="partner needs"):
        a.recognize(images, partner=b)


def test_partner_follows_the_settings_and_is_named():
    from types import SimpleNamespace

    from strataocr.pipeline.ocr import OCRPipeline
    from strataocr.pipeline.profiles import profile_config

    pipe = OCRPipeline.__new__(OCRPipeline)
    pipe._partner, pipe._partner_ref, pipe.cfg = SimpleNamespace(), SimpleNamespace(), PipelineConfig()
    assert pipe.partner is pipe._partner and pipe.partner_ref is pipe._partner_ref
    for cfg in (profile_config("fast"), pipeline_config_with({"use_partner": False}),
                pipeline_config_with({"lm_weight": None})):
        pipe.cfg = cfg
        assert pipe.partner is None and pipe.partner_ref is None
