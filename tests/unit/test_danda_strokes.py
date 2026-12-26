"""Dandas printed apart from the word and missed by the detector (ADR-0045)."""

from __future__ import annotations

import threading
from types import SimpleNamespace

import numpy as np
import pytest

from strataocr.pipeline.danda_strokes import find_dandas, ink_mask
from strataocr.pipeline.ocr import OCRPipeline, PipelineConfig
from strataocr.pipeline.reading_order import Box

H = 40  # median word height


def _page(w: int = 900, h: int = 400) -> np.ndarray:
    return np.full((h, w), 230, np.uint8)


def _word(img: np.ndarray, x0: int, y0: int, x1: int) -> Box:
    """A headline with letter stems under it, as Devanagari, Bengali and Gurmukhi print."""
    img[y0 + 6:y0 + 11, x0 + 2:x1 - 2] = 20
    for x in range(x0 + 8, x1 - 6, 18):
        img[y0 + 6:y0 + 34, x:x + 5] = 20
    return Box(x0, y0, x1, y0 + H)


def _bar(img: np.ndarray, x: int, y0: int, y1: int, w: int = 5) -> None:
    img[y0:y1, x:x + w] = 20


def _find(img: np.ndarray, boxes: list[Box], texts: list[str] | None = None, script: str | None = "Devanagari"):
    return find_dandas(ink_mask(img, H), boxes, texts or ["थी"] * len(boxes), script, H)


def test_a_stroke_after_the_last_word_is_a_danda():
    img = _page()
    word = _word(img, 100, 100, 200)
    _bar(img, 215, 106, 135)
    [(n, text, box)] = _find(img, [word])
    assert (n, text) == (0, "।") and box.x0 == pytest.approx(215, abs=2) and box.y1 == pytest.approx(135, abs=2)
    assert _find(img, [word], ["ছিল"], "Bengali") and _find(img, [word], ["ਹੈ"], "Gurmukhi")


def test_a_stroke_between_two_words_belongs_to_the_first():
    img = _page()
    boxes = [_word(img, 100, 100, 200), _word(img, 250, 100, 350)]
    _bar(img, 218, 106, 135)
    assert [(n, t) for n, t, _ in _find(img, boxes)] == [(0, "।")]


def test_two_strokes_are_one_double_danda():
    img = _page()
    word = _word(img, 100, 100, 200)
    _bar(img, 215, 106, 135)
    _bar(img, 229, 106, 135)
    [(_, text, box)] = _find(img, [word])
    assert text == "॥" and box.x1 - box.x0 == pytest.approx(19, abs=3)


@pytest.mark.parametrize(("texts", "script"), [
    (["abc"], "Latin"), (["थी"], "Tamil"), (["थी"], None),  # other scripts have no danda
    (["थी।"], "Devanagari"), (["१२"], "Devanagari"), (["थी,"], "Devanagari"), ([""], "Devanagari"),
])
def test_only_after_a_letter_in_a_danda_script(texts, script):
    img = _page()
    word = _word(img, 100, 100, 200)
    _bar(img, 215, 106, 135)
    assert _find(img, [word], texts, script) == []


def _rule(img):  # a table rule or margin line through the whole page
    _bar(img, 215, 0, 400, 3)


def _row_rule(img):  # one row's piece of a table rule: from ruling to ruling
    img[90:93, 60:400] = img[148:151, 60:400] = 20
    _bar(img, 215, 90, 150, 3)


def _broken_rule(img):  # a worn margin line, printed in pieces
    for y in range(12, 390, 45):  # one piece ends inside the line; the next ones lie just outside it
        _bar(img, 215, y, y + 36, 3)


def _page_edge(img):  # the dark edge of the scan
    img[:, 215:] = 20


def _double_border(img):
    _bar(img, 212, 0, 400, 3)
    _bar(img, 222, 0, 400, 3)


def _exclamation(img):
    _bar(img, 215, 106, 126)
    _bar(img, 215, 131, 136)


def _faded_exclamation(img):  # the dot runs into the stem
    _bar(img, 213, 104, 122, 8)
    _bar(img, 216, 122, 130, 2)
    _bar(img, 213, 130, 136, 8)


def _more_text(img):  # the first stem of a word the detector missed
    _bar(img, 215, 106, 135)
    img[106:111, 225:245] = 20


def _speck(img):
    _bar(img, 215, 118, 126)


def _dash(img):
    img[118:123, 212:240] = 20


def _touching(img):  # the word's own vowel sign, cut off by a tight box
    _bar(img, 201, 106, 135)


@pytest.mark.parametrize("draw", [_rule, _row_rule, _broken_rule, _page_edge, _double_border, _exclamation,
                                  _faded_exclamation, _more_text, _speck, _dash, _touching])
def test_other_marks_are_not_dandas(draw):
    img = _page()
    word = _word(img, 100, 100, 200)
    draw(img)
    assert _find(img, [word]) == []


def test_dandas_of_verse_lines_stand_above_each_other():
    """Justified verse ends every line at the same place: aligned strokes are no sign of a rule."""
    img = _page()
    words = [_word(img, 100, y, 200) for y in (40, 104, 168)]
    for y in (46, 110, 174):
        _bar(img, 215, y, y + 29)
    assert all(len(_find(img, [w])) == 1 for w in words)


def test_a_word_at_the_page_edge_is_safe():
    img = _page(204)
    assert _find(img, [_word(img, 100, 100, 200)]) == []
    assert _find(img, [Box(100, 100, 230, 140)]) == []


def _run(img: np.ndarray, boxes: list[Box], texts: list[str], region: str | None = None, **cfg):
    """``OCRPipeline._process_page`` with a fixed detector and recognizer (and one layout region)."""
    found = [SimpleNamespace(polygon=np.array([[b.x0, b.y0], [b.x1, b.y0], [b.x1, b.y1], [b.x0, b.y1]], float),
                             score=0.9) for b in boxes]
    read = [SimpleNamespace(text=t, score=0.9, char_scores=[0.95] * (len(t) - 1) + [0.8]) for t in texts]
    pipe = object.__new__(OCRPipeline)
    pipe.cfg = PipelineConfig(detect_orientation=False, page_script_prior=False, noise_script_score=None,
                              word_counts="", **cfg)
    pipe._lock, pipe._partner, pipe.table_model = threading.Lock(), None, None
    pipe.detector = SimpleNamespace(detect=lambda gray, **k: found)
    pipe.recognizer = SimpleNamespace(recognize=lambda crops, **k: read)
    whole = SimpleNamespace(category=region, score=0.9, box=(0, 0, img.shape[1], img.shape[0]))
    pipe.layout = SimpleNamespace(predict=lambda *a, **k: [whole]) if region else None
    pipe.calibration = lambda: None
    return pipe._process_page(img, 0, None)


def _two_words() -> tuple[np.ndarray, list[Box]]:
    img = _page()
    boxes = [_word(img, 100, 100, 200), _word(img, 212, 100, 312)]
    _bar(img, 327, 106, 135)
    return img, boxes


def test_the_page_text_word_and_boxes_get_the_danda():
    img, boxes = _two_words()
    page = _run(img, boxes, ["वह", "थी"])
    line = page.blocks[0].lines[0]
    assert page.text == "वह थी।" and [w.text for w in line.words] == ["वह", "थी।"]
    assert line.words[1].score == 0.9  # the recognizer did not read the danda: its own score stays
    for shape in (line.words[1].polygon, line.polygon):
        assert max(x for x, _ in shape) == pytest.approx(332, abs=2)
    assert _run(img, boxes, ["वह", "थी"], danda_strokes=False).text == "वह थी"


def test_tables_get_no_dandas():
    img, boxes = _two_words()
    assert "।" not in _run(img, boxes, ["वह", "थी"], region="table").text
    assert _run(img, boxes, ["वह", "थी"], region="paragraph").text == "वह थी।"
