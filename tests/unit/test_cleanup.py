"""Word clean-up from line and page context (ADR-0037)."""

from __future__ import annotations

import numpy as np
import pytest

from strataocr.pipeline.cleanup import clean_word, danda_attachments, noise_words
from strataocr.pipeline.ocr import OCRPipeline
from strataocr.pipeline.reading_order import Box
from strataocr.pipeline.schema import Word


@pytest.mark.parametrize(("text", "script", "want"), [
    ("l", "Devanagari", "।"), ("I", "Bengali", "।"), ("|", "Gurmukhi", "।"), ("ll", "Gurmukhi", "॥"),
    ("।।", "Devanagari", "॥"), ("हैl", "Devanagari", "है।"), ("ਕਾਰll", "Gurmukhi", "ਕਾਰ॥"), ("हैI”", "Devanagari", "है।”"),
    ("II", "Devanagari", "II"), ("Il", "Devanagari", "Il"), ("all", "Devanagari", "all"), ("l", "Tamil", "l"),
    ("l", None, "l"), ("I", "Latin", "I"), ("।", "Latin", "I"), ("।", "Devanagari", "।"),
    ("છેાડ", "Gujarati", "છોડ"), ("જાેઈ", "Gujarati", "જોઈ"), ("कोई", "Devanagari", "कोई"),
])
def test_clean_word(text, script, want):
    got, scores = clean_word(text, [0.9] * len(text), script)
    assert got == want and len(scores) == len(want)


def test_a_merged_code_point_gets_the_lower_score():
    assert clean_word("છેાડ", [0.9, 0.4, 0.8, 0.7], "Gujarati") == ("છોડ", [0.9, 0.4, 0.7])


GURMUKHI = [("ਅਸੰਖ ਭਗਤ ਗੁਣ ਗਿਆਨ ਵੀਚਾਰ ਅਸੰਖ ਸਤੀ ਅਸੰਖ ਦਾਤਾਰ", 0.9)]


def test_low_scoring_words_in_a_foreign_script_are_noise():
    page = [*GURMUKHI, ("శ్తథ", 0.3), ("క", 0.7), ("ਕਰ", 0.2), ("abc", 0.2), ("12", 0.1)]
    assert noise_words(page, 0.6, 20) == {1}  # not a sure word, the page's own script, Latin or a number


def test_a_real_second_language_is_kept():
    assert noise_words([*GURMUKHI, ("नमस्ते दुनिया", 0.9), ("भारत", 0.3)], 0.6, 20) == set()


def test_a_page_with_little_sure_text_is_not_judged():
    assert noise_words([("ਕਰ", 0.9), ("శ్తథ", 0.3)], 0.6, 20) == set()


@pytest.mark.parametrize(("texts", "script", "want"), [
    (["थी", "।", "वह", "॥"], "Devanagari", [1, 3]),
    (["ছিল", "।”"], "Bengali", [1]),
    (["ਹੈ", "।"], "Gurmukhi", []),  # Gurmukhi books mostly print it attached
    (["॥", "१", "॥"], "Devanagari", []),  # verse numbers stay apart
    (["१२", "।"], "Devanagari", []),  # after a digit
    (["थी", "।", "।"], "Devanagari", [1]),  # a run of dandas: only the first joins
    (["I", "।"], "Latin", []),
    (["।", "वह"], "Devanagari", []),  # nothing before it
])
def test_danda_attachments(texts, script, want):
    assert danda_attachments(texts, script) == want


def _word(text, x0, score):
    return Word(polygon=[(x0, 0.0), (x0 + 10, 0.0), (x0 + 10, 8.0), (x0, 8.0)], text=text, score=score,
                detection_score=0.9, script=None, min_char_score=score, calibrated_confidence=None)


def test_attach_joins_text_scores_and_boxes():
    words = [_word("थी", 0, 0.9), _word("।", 14, 0.6), _word("वह", 30, 0.8)]
    scores = [[0.9, 0.9], [0.6], [0.8, 0.8]]
    boxes = [Box(0, 0, 10, 8), Box(14, 0, 24, 8), Box(30, 0, 40, 8)]
    idx = OCRPipeline._attach([0, 1, 2], [1], words, scores, boxes, cal=lambda s: round(s / 2, 4))
    assert idx == [0, 2]
    assert words[0].text == "थी।"
    assert words[0].score == pytest.approx((0.9 * 2 + 0.6) / 3, abs=1e-4)
    assert words[0].min_char_score == 0.6
    assert words[0].calibrated_confidence == pytest.approx(words[0].score / 2, abs=1e-4)
    assert scores[0] == [0.9, 0.9, 0.6]
    assert (boxes[0].x0, boxes[0].x1) == (0, 24)
    xs = np.asarray(words[0].polygon)[:, 0]
    assert xs.min() == pytest.approx(0) and xs.max() == pytest.approx(24)

