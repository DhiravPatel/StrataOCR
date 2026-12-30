"""Rows with boxes that reach into their neighbours, rows with undetected words, and higher word boxes (ADR-0045,
rules 15 to 17)."""

from __future__ import annotations

import threading
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from strataocr.pipeline.calibration import config_fingerprint
from strataocr.pipeline.ocr import OCRPipeline, PipelineConfig, _check_config
from strataocr.pipeline.reading_order import Box, LineGroup, group_lines, join_over_holes, row_boxes

H, PITCH, WIDE, STEP = 20, 40, 60, 70  # word height, distance of rows, word width, distance of words


def _page(rows: int = 4, words: int = 8) -> list[Box]:
    return [Box(n * STEP, r * PITCH, n * STEP + WIDE, r * PITCH + H) for r in range(rows) for n in range(words)]


def _rows(groups: list[LineGroup]) -> set[tuple[int, ...]]:
    return {tuple(g.word_indices) for g in groups}


def _stroke(boxes: list[Box], k: int) -> Box:
    """Word ``k`` with a pen stroke that covers the row above it as well."""
    b = boxes[k]
    return Box(b.x0, b.y0 - PITCH, b.x1, b.y1 + 2)


def test_ordinary_rows_are_the_same_with_the_rule():
    boxes = _page()
    want = {tuple(range(r * 8, r * 8 + 8)) for r in range(4)}
    assert _rows(group_lines(boxes)) == _rows(group_lines(boxes, tall=1.4)) == want


def test_a_word_reaching_into_the_row_above_does_not_break_the_rows():
    """The word above the stroke is covered by it: the detector gives one box for both."""
    boxes = _page(3)
    boxes[12] = _stroke(boxes, 12)
    del boxes[4]  # row 0: words 0-3, 4-6; row 1: 7-14 with the tall box 11; row 2: 15-22
    before, after = _rows(group_lines(boxes)), _rows(group_lines(boxes, tall=1.4))
    ordinary = [set(range(7)), set(range(7, 15)) - {11}, set(range(15, 23))]
    assert not all(any(part <= set(g) for g in before) for part in ordinary)  # the rule is needed here
    assert len(after) == 3 and all(any(part <= set(g) for g in after) for part in ordinary)


def test_a_drop_cap_leaves_both_of_its_rows_whole():
    boxes = [Box(0, 0, 50, 58), *(Box(60 + n * STEP, r * PITCH, 60 + n * STEP + WIDE, r * PITCH + H)
                                  for r in range(2) for n in range(5))]
    after = group_lines(boxes, tall=1.4)
    assert sorted(len(set(g.word_indices) - {0}) for g in after) == [5, 5]


def test_a_heading_in_large_type_stays_one_row():
    heading = [Box(n * 200, 0, n * 200 + 180, 3 * H) for n in range(3)]
    text = [replace(b, y0=b.y0 + 100, y1=b.y1 + 100) for b in _page()]
    assert (0, 1, 2) in _rows(group_lines([*heading, *text], tall=1.4))


def test_row_boxes_cut_the_tall_word_to_its_row_only():
    boxes = _page(3)
    boxes[12] = _stroke(boxes, 12)
    groups = group_lines(boxes, tall=1.4)
    cut = row_boxes(groups, boxes, 1.4)
    row = next(g for g in groups if 12 in g.word_indices)
    assert row.box is not None and row.box.h == cut[12].h == H
    assert boxes[12].h > 2 * H  # the input is left as it is: the output needs it
    assert [b for k, b in enumerate(cut) if k != 12] == [b for k, b in enumerate(boxes) if k != 12]
    assert row_boxes([], [], 1.4) == []


def _ink(boxes: list[Box]) -> np.ndarray:
    ink = np.zeros((4 * PITCH, 8 * STEP), np.uint8)
    for b in boxes:
        for x in range(int(b.x0), int(b.x1), 6):  # letters: strokes with white between them
            ink[int(b.y0):int(b.y1), x:x + 3] = 255
    return ink


def test_a_row_is_joined_over_words_that_were_not_detected():
    boxes = _page()
    ink = _ink(boxes)
    left = [b for k, b in enumerate(boxes) if k not in (11, 12)]  # two words of row 1 have no box
    groups = group_lines(left)
    assert len(groups) == 5
    joined = join_over_holes(groups, left, ink, 1.0)
    assert _rows(joined) == {tuple(range(8)), tuple(range(8, 14)), tuple(range(14, 22)), tuple(range(22, 30))}
    assert join_over_holes(groups, left, ink, 1.0, eligible=[False] * 5) == groups  # a table keeps its cells apart


def test_a_white_gutter_and_a_drawn_rule_in_it_stay():
    boxes = [b for k, b in enumerate(_page()) if k % 8 not in (3, 4)]
    ink = _ink(boxes)
    groups = group_lines(boxes)
    assert len(groups) == 8 and join_over_holes(groups, boxes, ink, 1.0) == groups
    ink[:, 4 * STEP - 5: 4 * STEP - 2] = 255  # a rule between two columns
    assert join_over_holes(groups, boxes, ink, 1.0) == groups


def test_two_holes_in_one_row_are_joined_in_order():
    boxes = _page()
    ink = _ink(boxes)
    left = [b for k, b in enumerate(boxes) if k not in (9, 10, 13, 14)]
    joined = join_over_holes(group_lines(left), left, ink, 1.0)
    assert len(joined) == 4 and (8, 9, 10, 11) in _rows(joined)


def _process(boxes: list[Box], ink: np.ndarray, **cfg):
    """``OCRPipeline._process_page`` with a fixed detector and recognizer: word ``k`` reads "w<k>"."""
    found = [SimpleNamespace(polygon=np.array([[b.x0, b.y0], [b.x1, b.y0], [b.x1, b.y1], [b.x0, b.y1]], float),
                             score=0.9) for b in boxes]
    read = [SimpleNamespace(text=f"w{k}", score=0.9, char_scores=[0.9] * len(f"w{k}")) for k in range(len(boxes))]
    pipe = object.__new__(OCRPipeline)
    pipe.cfg = PipelineConfig(detect_orientation=False, page_script_prior=False, noise_script_score=None,
                              skip_outside_page=False, word_counts="", **cfg)
    pipe._lock, pipe._partner, pipe.table_model = threading.Lock(), None, None
    pipe.detector = SimpleNamespace(detect=lambda gray, **k: found)
    pipe.recognizer = SimpleNamespace(recognize=lambda crops, **k: read)
    pipe.layout, pipe.calibration = None, lambda: None
    return pipe._process_page(255 - ink, 0, None)


def test_the_page_is_read_in_whole_rows_and_keeps_the_words_own_boxes():
    boxes = _page()
    ink = _ink(boxes)
    boxes[18] = _stroke(boxes, 18)  # row 2, reaches into row 1
    left = [b for k, b in enumerate(boxes) if k not in (10, 27, 28)]  # under the stroke; and a hole in row 3
    names = {id(b): f"w{k}" for k, b in enumerate(left)}
    want = [" ".join(names[id(b)] for b in boxes[r * 8:r * 8 + 8] if id(b) in names) for r in range(4)]
    before = _process(left, ink)
    assert [ln.text for b in before.blocks for ln in b.lines] != want
    page = _process(left, ink, row_tall_words=1.9, row_hole_white=1.0, row_box_height=0.9)
    lines = [ln for b in page.blocks for ln in b.lines]
    assert [ln.text for ln in lines] == want
    same = {w.text: w.polygon for b in before.blocks for ln in b.lines for w in ln.words}
    assert {w.text: w.polygon for ln in lines for w in ln.words} == same
    for block in page.blocks:  # a block holds its lines, and a line its words, at their full height
        for ln in block.lines:
            for outer, inner in ((block.polygon, ln.polygon), *((ln.polygon, w.polygon) for w in ln.words)):
                for axis in (0, 1):
                    assert min(p[axis] for p in outer) <= min(p[axis] for p in inner)
                    assert max(p[axis] for p in outer) >= max(p[axis] for p in inner)


@pytest.mark.parametrize("change", [{"row_tall_words": 1.4}, {"row_hole_white": 1.0}, {"row_box_height": 0.92}])
def test_the_settings_are_off_by_default_and_count_for_the_calibration(change):
    base = PipelineConfig()
    (name, _), = change.items()
    assert getattr(base, name) is None
    assert config_fingerprint(base) != config_fingerprint(replace(base, **change))
    _check_config(replace(base, **change))


@pytest.mark.parametrize("change", [{"row_tall_words": 1.0}, {"row_hole_white": 0.0}, {"row_hole_white": 3.0},
                                    {"row_box_height": 0.2}])
def test_values_that_make_no_sense_are_refused(change):
    with pytest.raises(ValueError):
        _check_config(replace(PipelineConfig(), **change))
