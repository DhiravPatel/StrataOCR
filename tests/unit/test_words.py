"""Varied training words (ADR-0037)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from strataocr.core.unicode import LANGUAGE_SCRIPTS, normalize, scripts_in
from strataocr.synthetic.crops import CropsConfig, _page_config, config_dict
from strataocr.synthetic.words import UNUSED, WordSampler, _visible, word_lists

ROOT = Path(__file__).resolve().parents[2]
LANGS = ("bn", "en", "gu", "hi", "kn", "ml", "mr", "pa", "ta", "te")
VOCAB = set(json.loads((ROOT / "configs/recognition/vocab-v1.json").read_text(encoding="utf-8"))["tokens"]) | {" "}


def draw(lang: str, n: int = 3000) -> list[str]:
    rng = np.random.default_rng(5)
    return [WordSampler().word(lang, rng) for _ in range(n)]


@pytest.mark.parametrize("lang", LANGS)
def test_word_lists_are_clean(lang):
    authored, cldr = word_lists(lang)
    assert len(authored) > 400 and len(cldr) > 900
    for w in (*authored, *cldr):
        assert w.strip("\u200c\u200d") == w  # a joiner alone draws nothing
        assert normalize(w) == w and set(w) <= VOCAB and set(scripts_in(w)) == {LANGUAGE_SCRIPTS[lang]}, w


@pytest.mark.parametrize("lang", LANGS)
def test_words_are_varied_readable_labels(lang):
    words = draw(lang)
    assert len(set(words)) > 1800  # the old sampler repeated about 50 words for two thirds of all draws
    assert all(w and w == normalize(w) and set(w) <= VOCAB for w in words)
    assert max(words.count(w) for w in set(words)) < 30
    ends = sum(w[-1] in ",.;:?!।-”\"’)" for w in words) / len(words)
    assert 0.1 < ends < 0.25


@pytest.mark.parametrize("lang", LANGS)
def test_v3_adds_marks_and_drops_unused_letters(lang):
    rng = np.random.default_rng(5)
    s = WordSampler("v3")
    words = [s.word(lang, rng) for _ in range(6000)]
    assert all(w and w == normalize(w) and set(w) <= VOCAB for w in words)
    text = " ".join(words)
    assert "—" in text
    assert not set("ऎऒऴॆॊ" if lang in ("hi", "mr") else UNUSED.get(lang, "")[:1]) & set(text)
    if lang in ("hi", "bn", "pa"):
        assert words.count("।") > 60 and words.count("॥") > 20 and any(w[0] == "॥" and len(w) > 2 for w in words)
        assert sum(w[-1] == "।" and len(w) > 1 for w in words) > 100
    if lang == "en":
        assert "।" not in text


def test_unknown_version_is_refused():
    with pytest.raises(ValueError, match="unknown word rules"):
        WordSampler("v9")


def test_only_joiners_with_a_visible_effect_are_kept():
    assert _visible("\u200dക്\u200cഷ\u200c") == "ക്\u200cഷ"  # Malayalam explicit virama stays
    assert _visible("র\u200d্য") == "র\u200d্য" and _visible("ൻ\u200dക") == "ൻക"


def test_same_words_in_every_process():
    code = "from tests.unit.test_words import draw; print(ascii(draw('ml', 300) + draw('en', 300)))"
    out = [subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=True,
                          env={**os.environ, "PYTHONHASHSEED": seed}).stdout for seed in ("1", "2")]
    assert out[0] == out[1] == ascii(draw("ml", 300) + draw("en", 300)) + "\n"


def test_option_is_off_by_default_and_reaches_the_pages():
    base = {"dataset": {"id": "d", "name": "n", "description": "x"}, "output_dir": "o", "languages": {"en": 1.0},
            "pages": {"train": 1}}
    off, on = CropsConfig(**base), CropsConfig(**base, text="v2")
    assert "text" not in config_dict(off) and "text" not in _page_config(off)
    assert config_dict(on)["text"] == _page_config(on)["text"] == "v2"
