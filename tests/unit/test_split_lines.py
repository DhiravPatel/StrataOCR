"""Detector components that join two text lines are cut (ADR-0045, rule 8)."""

from __future__ import annotations

import cv2
import numpy as np

from strataocr.detection.split_lines import split_tall_components


def _page(rows: int = 6) -> np.ndarray:
    """Rows of three words, 10 high and 40 wide, 24 apart."""
    prob = np.zeros((rows * 24 + 60, 200), np.float32)
    for r in range(rows):
        for c in range(3):
            prob[10 + 24 * r : 20 + 24 * r, 10 + 60 * c : 50 + 60 * c] = 0.98
    return prob


def _count(prob: np.ndarray) -> int:
    return cv2.connectedComponents((prob > 0.3).astype(np.uint8))[0] - 1


def test_ordinary_pages_are_untouched():
    prob = _page()
    out, cuts = split_tall_components(prob)
    assert cuts == 0 and out is prob


def test_a_thin_neck_between_lines_is_cut():
    prob = _page()
    prob[20:34, 28:31] = 0.97  # a descender joins the first word of rows 0 and 1
    assert _count(prob) == 17
    out, cuts = split_tall_components(prob)
    assert cuts == 1 and _count(out) == 18
    assert (out[10:20, 12:48] > 0.9).all() and (out[34:44, 12:48] > 0.9).all()  # the words themselves stay


def test_a_weak_wide_bridge_is_cut_by_level():
    prob = _page()
    prob[20:34, 10:50] = 0.45
    out, cuts = split_tall_components(prob)
    assert cuts == 1 and _count(out) == 18


def test_a_large_heading_is_left_alone():
    prob = _page()
    y = prob.shape[0] - 40
    yy = np.abs(np.arange(30) - 14.5)[:, None]
    prob[y : y + 30, 20:180] = np.clip(1.05 - yy / 22, 0.35, 0.98)  # weaker towards its edges, three words high
    out, cuts = split_tall_components(prob)
    assert cuts == 0 and out is prob


def test_few_words_give_no_word_height():
    prob = np.zeros((80, 120), np.float32)
    prob[10:50, 10:60] = 0.9
    prob[60:70, 10:60] = 0.9
    assert split_tall_components(prob)[1] == 0
