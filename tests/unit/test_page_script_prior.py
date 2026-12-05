"""Page-level script prior (ADR-0005 amendment 2) and the opt-in Latin page prior (T-086)."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

from strataocr.pipeline.ocr import OCRPipeline, PipelineConfig


def script(texts, **kw):
    return OCRPipeline.page_script(SimpleNamespace(cfg=replace(PipelineConfig(), **kw)), texts)


ENGLISH = ["The quick brown fox jumps over the lazy dog"] * 3


def test_dominant_indic_script_wins():
    assert script(["नमस्ते दुनिया भारत देश", "हिंदी पाठ यहाँ है", "a b"]) == "Devanagari"


def test_latin_prior_needs_a_clear_latin_page():
    stray = [*ENGLISH, "aટ"]  # one Gujarati letter among ~110 Latin letters
    assert PipelineConfig().page_latin_min_share == 0.97  # chosen on real validation (T-086)
    assert script(stray, page_latin_min_share=None) is None  # off
    assert script(stray) == "Latin"
    assert script(ENGLISH, page_latin_min_share=0.97) is None  # nothing to fix: no non-Latin letter
    bilingual = [*ENGLISH, "नमस्ते दुनिया"]  # real Hindi words on an English page: share below the threshold
    assert script(bilingual, page_latin_min_share=0.97) is None
    assert script(["ab", "ટ"], page_latin_min_share=0.5) is None  # too few letters to judge
