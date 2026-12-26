"""The page direction is judged on ordinary-sized words before pieces of drawings (ADR-0045, rule 9)."""

from types import SimpleNamespace

import numpy as np

from strataocr.pipeline.ocr import orientation_words


def _box(w, h, x=0):
    return SimpleNamespace(polygon=np.array([[x, 0], [x + w, 0], [x + w, h], [x, h]], float))


def _picked(boxes, count):
    at = {id(b): i for i, b in enumerate(boxes)}
    return [at[id(b)] for b in orientation_words(boxes, count)]


def test_large_drawing_pieces_come_after_the_words():
    words = [_box(60 + k, 20, 100 * k) for k in range(30)]
    pieces = [_box(150, 140), _box(90, 300)]
    assert _picked([*pieces, *words], 24) == list(range(31, 7, -1))  # the largest words first, no piece (0 and 1)


def test_the_rest_fills_up_a_small_sample():
    words = [_box(60, 20, 100 * k) for k in range(6)]
    piece = _box(80, 90)
    assert _picked([piece, *words], 24)[-1] == 0
    assert orientation_words([], 24) == []


def test_a_page_on_its_side_gives_the_same_words():
    sizes = [(60 + k, 20) for k in range(10)] + [(150, 140)]
    upright = [_box(w, h) for w, h in sizes]
    side = [_box(h, w) for w, h in sizes]
    assert _picked(upright, 8) == _picked(side, 8) == [9, 8, 7, 6, 5, 4, 3, 2]
