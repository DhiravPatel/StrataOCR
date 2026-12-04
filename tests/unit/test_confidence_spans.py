"""Low-confidence spans (spec v2 REQ-OCR-006, §17): grapheme offsets, raw scores, no invented detail."""

import pytest

from strataocr.pipeline.confidence import low_confidence_spans, word_char_scores
from strataocr.pipeline.schema import Line


def test_word_char_scores_strip_and_fallback():
    assert word_char_scores(" ab ", [0.1, 0.9, 0.8, 0.2], 0.5) == [0.9, 0.8]
    assert word_char_scores("ab", [0.9], 0.5) == [0.5, 0.5]  # misaligned decoder scores: word score, not invented


def test_spans_are_grapheme_offsets_with_min_score():
    # "कि ab": क + ि is one grapheme; the space is unscored
    text = "कि ab"
    scores = [0.9, 0.3, None, 0.95, 0.2]
    low, spans = low_confidence_spans(text, scores, 0.6)
    assert low == 0.2
    assert spans == [(0, 1, 0.3), (3, 4, 0.2)]


def test_adjacent_low_graphemes_merge_and_spaces_split():
    low, spans = low_confidence_spans("abc de", [0.1, 0.5, 0.9, None, 0.4, 0.3], 0.6)
    assert spans == [(0, 2, 0.1), (4, 6, 0.3)] and low == 0.1
    assert low_confidence_spans("ab", [0.9, 0.95], 0.6) == (0.9, [])
    assert low_confidence_spans("", [], 0.6) == (None, [])
    with pytest.raises(ValueError):
        low_confidence_spans("ab", [0.9], 0.6)


def test_older_results_without_new_fields_still_validate():
    old = {"id": "l0", "polygon": [[0, 0], [1, 0], [1, 1], [0, 1]], "text": "x", "words": [], "reading_order": 0,
           "script": None, "language_hints": [], "score": 0.9, "low_confidence": False}
    line = Line.model_validate(old)
    assert line.min_token_score is None and line.low_confidence_spans == []
