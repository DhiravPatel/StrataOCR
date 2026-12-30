"""Columns of one list read row by row, and noise lines (ADR-0045)."""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from strataocr.pipeline.ocr import OCRPipeline, PipelineConfig, _check_config, pipeline_config_with
from strataocr.pipeline.reading_order import (
    Box,
    LineGroup,
    Unit,
    assemble_blocks,
    drop_noise_lines,
    drop_stray_marks,
    merge_row_units,
    row_order,
    split_at_known_gutters,
    trim_edge_marks,
)


def _book_list(rows: int = 6, jitter: float = 1.0) -> list[Box]:
    """title - author - price; the price sits a pixel higher than the title of its row."""
    out = []
    for r in range(rows):
        y = 40.0 * r
        out += [Box(0, y, 180, y + 20), Box(220, y + jitter, 380, y + 20 + jitter), Box(420, y - jitter, 450, y + 20)]
    return out


def _regions(right: str) -> list[tuple[str, float, Box]]:
    return [("list", 0.9, Box(-5, -5, 185, 240)), (right, 0.9, Box(215, -5, 385, 240)),
            (right, 0.9, Box(415, -5, 455, 240))]


def _order(units) -> list[int]:
    return [i for u in units for i in u.lines]


def test_book_list_columns_read_row_by_row():
    boxes = _book_list()
    apart = assemble_blocks(boxes, 20.0, _regions("table"))
    assert _order(apart) != list(range(18))  # off: column by column
    joined = assemble_blocks(boxes, 20.0, _regions("table"), row_merge_width=14.0)
    assert len(joined) == 1 and _order(joined) == list(range(18))


def test_columns_of_running_text_are_not_joined():
    boxes = [Box(x, 30.0 * r, x + 400, 30.0 * r + 20) for x in (0, 440) for r in range(8)]
    regions = [("list", 0.9, Box(0, 0, 400, 240)), ("paragraph", 0.9, Box(440, 0, 840, 240))]
    units = assemble_blocks(boxes, 20.0, regions, row_merge_width=14.0)
    assert len(units) == 2 and _order(units) == list(range(16))
    # narrow columns stay apart too when neither is a table, form or list
    narrow = [Box(x, 30.0 * r, x + 150, 30.0 * r + 20) for x in (0, 190) for r in range(8)]
    regions = [("paragraph", 0.9, Box(0, 0, 150, 240)), ("paragraph", 0.9, Box(190, 0, 340, 240))]
    assert _order(assemble_blocks(narrow, 20.0, regions, row_merge_width=14.0)) == list(range(16))


def _beside_running_text(left: list[Box], left_type: str) -> tuple[list[Box], list[tuple[str, float, Box]]]:
    """``left`` as one region beside a paragraph of eight lines, each 20 x the word height wide."""
    text = [Box(500, 30.0 * r, 900, 30.0 * r + 20) for r in range(8)]
    box = Box(min(b.x0 for b in left), min(b.y0 for b in left), max(b.x1 for b in left), max(b.y1 for b in left))
    return [*left, *text], [(left_type, 0.9, box), ("paragraph", 0.9, Box(500, 0, 900, 240))]


def test_a_short_unit_is_not_joined_to_running_text():
    """The layout model labels the last word of a wrapped list item as a form field."""
    for left in ([Box(0, 90, 60, 110)], [Box(0, 30.0 * r, 100, 30.0 * r + 20) for r in range(8)]):
        for kind in ("form_field", "list"):
            boxes, regions = _beside_running_text(left, kind)
            units = assemble_blocks(boxes, 20.0, regions, row_merge_width=14.0)
            assert len(units) == 2 and _order(units) == _order(assemble_blocks(boxes, 20.0, regions))


def test_a_long_side_list_is_not_joined_to_a_short_paragraph():
    """The skills of a CV beside its first paragraph: more lines than the text beside them."""
    side = [Box(0, 30.0 * r, 100, 30.0 * r + 20) for r in range(12)]
    boxes, regions = _beside_running_text(side, "list")
    units = assemble_blocks(boxes, 20.0, regions, row_merge_width=14.0)
    assert len(units) == 2 and _order(units) == _order(assemble_blocks(boxes, 20.0, regions))


def test_a_heading_or_caption_beside_a_wide_unit_keeps_its_place_and_type():
    boxes = [*[Box(0, 30.0 * r, 400, 30.0 * r + 20) for r in range(8)], Box(500, 60, 640, 80)]
    for wide, short in (("list", "heading"), ("table", "caption")):
        regions = [(wide, 0.9, Box(0, 0, 400, 240)), (short, 0.9, Box(500, 60, 640, 80))]
        units = assemble_blocks(boxes, 20.0, regions, row_merge_width=14.0)
        assert sorted((u.type, u.lines) for u in units) == sorted([(short, [8]), (wide, list(range(8)))])


def test_a_caption_beside_a_table_is_not_a_cell():
    """Each cell is a line of its own, so the table counts as narrow however long the caption is."""
    cells = [Box(x, 40.0 * r, x + 80, 40.0 * r + 20) for r in range(6) for x in (0, 150, 300)]
    for right in (640, 860):
        regions = [("table", 0.9, Box(-5, -5, 385, 230)), ("caption", 0.9, Box(455, 85, right + 5, 115))]
        units = assemble_blocks([*cells, Box(460, 90, right, 110)], 20.0, regions, row_merge_width=14.0)
        assert sorted((u.type, u.lines) for u in units) == [("caption", [18]), ("table", list(range(18)))]


def test_long_titles_beside_a_narrow_column_are_read_row_by_row():
    """Titles 15 x the word height wide: only the narrower of two row types has to be narrow."""
    boxes = [Box(x0, 40.0 * r, x1, 40.0 * r + 20) for r in range(6) for x0, x1 in ((0, 300), (340, 400))]
    for right in ("table", "form_field", "list"):
        regions = [("list", 0.9, Box(0, 0, 300, 220)), (right, 0.9, Box(340, 0, 400, 220))]
        units = assemble_blocks(boxes, 20.0, regions, row_merge_width=14.0)
        assert len(units) == 1 and _order(units) == list(range(12))


def test_long_text_rows_join_a_table_column_only_when_they_have_fewer_lines():
    """The layout model labels the long first rows of a table as text and its number column as a table."""
    for rows, joined in ((2, True), (5, True), (6, False)):
        boxes = [*[Box(0, 40.0 * r, 400, 40.0 * r + 20) for r in range(rows)],
                 *[Box(440, 40.0 * r, 500, 40.0 * r + 20) for r in range(6)]]
        regions = [("text", 0.9, Box(0, 0, 400, 40.0 * rows)), ("table", 0.9, Box(440, 0, 500, 240))]
        units = assemble_blocks(boxes, 20.0, regions, row_merge_width=14.0)
        assert (len(units) == 1) == joined and sorted(_order(units)) == list(range(rows + 6))
        if joined:
            assert units[0].type == "table" and _order(units)[:4] == [0, rows, 1, rows + 1]


def test_every_line_is_kept_once_with_figures_and_loose_lines():
    boxes = [*_book_list(), Box(0, 400, 300, 420)]
    regions = [*_regions("form_field"), ("figure", 0.9, Box(500, 0, 700, 200))]
    units = assemble_blocks(boxes, 20.0, regions, row_merge_width=14.0)
    assert sorted(_order(units)) == list(range(19)) and any(u.type == "figure" and not u.lines for u in units)


def test_row_order_survives_pixel_jitter():
    boxes = [Box(200, 0, 250, 20), Box(0, 2, 150, 22), Box(200, 41, 250, 61), Box(0, 40, 150, 60)]
    assert row_order([0, 1, 2, 3], boxes) == [1, 0, 3, 2]


def test_noise_lines_are_dropped_but_hard_pages_are_kept():
    groups = [LineGroup([0, 1]), LineGroup([2]), LineGroup([3, 4])]
    kept, n = drop_noise_lines(groups, [0.9, 0.8, 0.3, 0.55, 0.5], 0.5)
    assert n == 1 and [g.word_indices for g in kept] == [[0, 1], [3, 4]]
    assert drop_noise_lines(groups, [0.4, 0.4, 0.9, 0.3, 0.2], 0.5) == (groups, 0)  # 1 of 5 words would be left
    assert drop_noise_lines([], [], 0.5) == ([], 0)


def test_settings_are_checked():
    cfg = pipeline_config_with({"row_merge_width": None, "min_line_score": None})
    assert cfg.row_merge_width is None and cfg.min_line_score is None
    for bad in ({"min_line_score": 1.0}, {"min_line_score": 0.0}, {"row_merge_width": 0.0}, {"gutter_short_side": 0.0},
                {"join_cut_words": 0.0}, {"join_line_ends": 0.0}, {"word_spaces": 0.0}):
        with pytest.raises(ValueError):
            _check_config(pipeline_config_with(bad))
    assert PipelineConfig().min_line_score == 0.5


def _justified_columns(joined_rows: tuple[int, ...], rows: int = 10) -> tuple[list[LineGroup], list[Box]]:
    """Two columns of three-word lines with wide word spaces (24) and a gutter of 30; ``joined_rows`` run across it."""
    boxes: list[Box] = []
    groups: list[LineGroup] = []
    for r in range(rows):
        y, ids = 30.0 * r, []
        for x in (0, 104, 208, 318, 422, 526):
            ids.append(len(boxes))
            boxes.append(Box(x, y, x + 80, y + 20))
        for part in ([ids] if r in joined_rows else [ids[:3], ids[3:]]):
            groups.append(LineGroup(part, Box(boxes[part[0]].x0, y, boxes[part[-1]].x1, y + 20)))
    return groups, boxes


def test_a_justified_line_splits_where_its_neighbours_do():
    groups, boxes = _justified_columns((0, 5))
    out = split_at_known_gutters(groups, boxes)
    assert len(out) == 20 and all(len(g.word_indices) == 3 for g in out)
    assert sorted(k for g in out for k in g.word_indices) == list(range(60))
    units = assemble_blocks([g.box for g in out], 20.0, None, col_gap=0.5)
    text = [k for i in _order(units) for k in out[i].word_indices]
    assert text == [6 * r + c for half in (0, 3) for r in range(10) for c in range(half, half + 3)]


def test_lines_without_enough_neighbours_or_outside_text_regions_stay_whole():
    groups, boxes = _justified_columns(tuple(range(2, 10)))  # only two rows show the gutter
    assert split_at_known_gutters(groups, boxes) == groups
    groups, boxes = _justified_columns((5,))
    assert split_at_known_gutters(groups, boxes, eligible=[False] * len(groups)) == groups
    assert split_at_known_gutters([], []) == []


def _short_row(keep: list[int], rows: int = 10, short: int = 4) -> tuple[list[LineGroup], list[Box]]:
    """``_justified_columns`` with one row that runs across the gutter and holds only the words ``keep`` of its six."""
    groups, boxes = _justified_columns((short,), rows)
    ids = [6 * short + c for c in keep]
    at = next(i for i, g in enumerate(groups) if g.word_indices[0] == 6 * short)
    groups[at] = LineGroup(ids, Box(boxes[ids[0]].x0, 30.0 * short, boxes[ids[-1]].x1, 30.0 * short + 20))
    return groups, boxes


@pytest.mark.parametrize("keep", [[0, 1, 2, 3], [2, 3, 4, 5]])  # one word, 4 word heights wide, on one side
def test_the_short_last_line_of_a_paragraph_splits_at_a_well_known_gutter(keep):
    groups, boxes = _short_row(keep)
    assert split_at_known_gutters(groups, boxes) == groups  # off
    out = split_at_known_gutters(groups, boxes, short_side=0.5)
    assert len(out) == 20 and sorted(k for g in out for k in g.word_indices) == sorted(
        k for g in groups for k in g.word_indices)
    text = [k for i in _order(assemble_blocks([g.box for g in out], 20.0, None, col_gap=0.5))
            for k in out[i].word_indices]
    assert text == sorted(text, key=lambda k: (k % 6 >= 3, k))  # the left column, then the right one
    assert split_at_known_gutters(groups, boxes, short_side=5.0) == groups  # shorter than allowed
    assert split_at_known_gutters(groups, boxes, short_side=0.5, eligible=[False] * len(groups)) == groups


def test_a_short_side_needs_six_rows_and_a_long_other_side():
    for rows, lines in ((6, 11), (7, 14)):  # 5 and 6 rows that show the gutter
        groups, boxes = _short_row([0, 1, 2, 3], rows)
        assert len(split_at_known_gutters(groups, boxes, short_side=0.5)) == lines
    groups, boxes = _short_row([2, 3])
    assert split_at_known_gutters(groups, boxes, short_side=0.5) == groups


def _with_row(xs: list[tuple[float, float]], right_from: float = 318) -> tuple[list[LineGroup], list[Box]]:
    """Ten rows of two columns (the right one starts at ``right_from``) and one more line with words at ``xs``."""
    groups, boxes = _justified_columns(())
    if right_from != 318:
        for i, b in enumerate(boxes):
            if i % 6 == 3:
                boxes[i] = Box(right_from, b.y0, b.x1, b.y1)
        groups = [LineGroup(g.word_indices, Box(boxes[g.word_indices[0]].x0, g.box.y0, g.box.x1, g.box.y1))
                  for g in groups if g.box is not None]
    ids = list(range(len(boxes), len(boxes) + len(xs)))
    boxes += [Box(a, 300, b, 320) for a, b in xs]
    return [*groups, LineGroup(ids, Box(xs[0][0], 300, xs[-1][1], 320))], boxes


@pytest.mark.parametrize(("xs", "right_from"), [
    ([(100, 200), (208, 296), (304, 380)], 318),  # a heading above or below the columns: a word space at the gutter
    ([(0, 80), (90, 285), (297, 333)], 345),  # the last word of a long line in a ragged left column
    ([(318, 334), (344, 606)], 344),  # the number of a list item in the right column, whose text hangs
    ([(0, 160), (170, 280), (410, 430)], 318),  # a page number beside a heading
])
def test_other_gaps_near_a_gutter_are_no_gutter(xs, right_from):
    groups, boxes = _with_row(xs, right_from)
    assert split_at_known_gutters(groups, boxes, short_side=0.5) == groups


def test_a_page_with_a_short_last_line_reads_column_by_column():
    """Row 4: a line with wide word spaces and beside it, in the next column, the one short word of a last line."""
    words = [(f"{'lr'[x >= 310]}{r}", x, x + 88, 30 * r + 20) for r in range(10) if r != 4
             for x in (0, 96, 192, 310, 406, 502)]
    words += [("l4", 0, 80, 140), ("l4", 100, 180, 140), ("l4", 200, 280, 140), ("r4", 310, 350, 140)]
    found = [SimpleNamespace(polygon=np.array([[a, y], [b, y], [b, y + 20], [a, y + 20]], float), score=0.9)
             for _, a, b, y in words]
    pipe = object.__new__(OCRPipeline)
    pipe._lock, pipe._partner, pipe.table_model, pipe.layout = threading.Lock(), None, None, None
    pipe.detector = SimpleNamespace(detect=lambda gray, **k: found)
    pipe.recognizer = SimpleNamespace(recognize=lambda crops, **k: [
        SimpleNamespace(text=w[0], score=0.9, char_scores=[0.9, 0.9]) for w in words])
    pipe.calibration = lambda: None

    def rows(**cfg) -> list[str]:
        pipe.cfg = PipelineConfig(detect_orientation=False, page_script_prior=False, noise_script_score=None,
                                  skip_outside_page=False, lm_weight=None, word_counts="", **cfg)
        return list(dict.fromkeys(pipe._process_page(np.full((340, 610), 245, np.uint8), 0, None).text.split()))

    columns = [f"{side}{r}" for side in "lr" for r in range(10)]
    assert rows() == columns
    assert rows(gutter_short_side=None) != columns


def test_list_columns_join_when_only_their_boxes_overlap():
    boxes = [Box(0, 0, 450, 20), *[Box(b.x0, b.y0 + 40, b.x1, b.y1 + 40) for b in _book_list()]]
    names = [0, *range(1, 19, 3)]  # a wide first row in the title column makes the boxes overlap
    rest = [i for i in range(19) if i not in names]
    units = [Unit("list", 0.9, Box(0, 0, 450, 280), names), Unit("table", 0.9, Box(215, 35, 455, 280), rest)]
    out = merge_row_units(units, boxes, 20.0, 14.0)
    assert len(out) == 1 and out[0].lines == list(range(19))


def test_specks_at_line_ends_are_trimmed():
    boxes = [Box(30.0 * i, 0, 30.0 * i + 20, 20) for i in range(7)]
    texts = ["-", "one", ".", "two", "।", "'", ","]
    scores = [0.3, 0.9, 0.2, 0.9, 0.9, 0.4, 0.3]
    out, n = trim_edge_marks([LineGroup([0, 1, 2, 3, 4, 5]), LineGroup([6])], boxes, texts, scores, 0.7)
    assert n == 3 and [g.word_indices for g in out] == [[1, 2, 3, 4]]  # inner and confident marks stay
    assert out[0].box is not None and (out[0].box.x0, out[0].box.x1) == (30.0, 140.0)


def test_a_slanted_gutter_does_not_stop_the_gutter_search():
    """Every round only splits the next few rows beside those split before: hundreds of rounds over all lines."""
    boxes = [b for r in range(400) for b in (Box(0, 10.0 * r, 200 + r, 10.0 * r + 8),
                                             Box(208 + r, 10.0 * r, 900, 10.0 * r + 8))]
    groups = [LineGroup([k], boxes[k]) for k in range(8)]
    groups += [LineGroup([k, k + 1], boxes[k].union(boxes[k + 1])) for k in range(8, 800, 2)]
    start = time.process_time()
    assert [g.word_indices for g in split_at_known_gutters(groups, boxes)] == [[k] for k in range(800)]
    assert time.process_time() - start < 10.0
    assert len(split_at_known_gutters([LineGroup([0]), LineGroup([1])], boxes)) == 2  # no line has a box yet


def _drop(rows: list[list[tuple[str, float]]], min_score: float = 0.7, keep: list[bool] | None = None):
    """The texts left in each line, and how many words went."""
    words = [w for row in rows for w in row]
    boxes, groups = [], []
    for y, row in enumerate(rows):
        groups.append(LineGroup(list(range(len(boxes), len(boxes) + len(row)))))
        boxes += [Box(30.0 * i, 40.0 * y, 30.0 * i + 20, 40.0 * y + 20) for i in range(len(row))]
    out, n = drop_stray_marks(groups, boxes, [t for t, _ in words], [s for _, s in words], min_score,
                              keep or [False] * len(rows))
    return [[words[k][0] for k in g.word_indices] for g in out], n, out


def test_lines_made_only_of_strokes_are_dropped_whatever_they_score():
    rows = [[("।", 0.99)], [("—", 1.0), ("—", 0.9)], [("*", 0.9), ("*", 0.4)], [("२", 0.2)], [("अ", 0.2)]]
    left, n, _ = _drop(rows)
    assert n == 3 and left == [["*", "*"], ["२"], ["अ"]]  # a printed break, digits and letters stay
    left, n, _ = _drop(rows, keep=[True, False, False, False, False])
    assert n == 2 and left[0] == ["।"]  # a lone mark in a table stays


def test_lines_of_other_marks_go_only_when_they_score_low():
    rows = [[("}", 0.9)], [(");", 0.8)], [("$", 0.95), ("—", 0.9)], [("•", 0.99)], [("?", 0.4)],
            [("“", 0.3), ("!", 0.9)]]
    left, n, _ = _drop(rows)
    assert n == 2 and left == [["}"], [");"], ["$", "—"], ["•"], ["!"]]


def test_low_scoring_marks_and_latin_specks_inside_a_line_are_dropped():
    left, n, groups = _drop([[("i", 0.3), ("राम", 0.9), (".", 0.4), ("—", 0.9), ("...", 0.3), ("5", 0.3), ("वन", 0.9)]])
    assert n == 2 and left == [["राम", "—", "...", "5", "वन"]]
    assert groups[0].box is not None and groups[0].box.x0 == 30.0  # the box shrinks with the line
    # Latin letters stay beside Latin words, with a digit, on their own, and when they score well
    for row in ([("a", 0.3), ("राम", 0.9), ("Ram", 0.9)], [("a1", 0.3), ("राम", 0.9)], [("a", 0.3)],
                [("a", 0.3), ("2", 0.9)], [("a", 0.8), ("राम", 0.9)]):
        assert _drop([row])[:2] == ([[t for t, _ in row]], 0)


def test_stray_mark_score_is_off_by_default_and_checked():
    from strataocr.pipeline.profiles import PROFILES

    assert PipelineConfig().stray_mark_score is None
    assert all("stray_mark_score" not in p.options for p in PROFILES.values())
    _check_config(pipeline_config_with({"stray_mark_score": 0.7}))
    for wrong in (0.0, 1.5):
        with pytest.raises(ValueError, match="stray_mark_score"):
            _check_config(PipelineConfig(stray_mark_score=wrong))
