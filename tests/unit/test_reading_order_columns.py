"""Column handling in reading order (ADR-0030): gutter splits, topological order, region column splits."""

import numpy as np
import pytest

from strataocr.pipeline.ocr import PipelineConfig, pipeline_config_with
from strataocr.pipeline.reading_order import (
    COLUMN_SPLIT_TYPES,
    Box,
    assemble_blocks,
    group_lines,
    line_regions,
    split_at_gutters,
    topological_order,
    xy_cut,
)

H = 14  # word height


def _row(x0: float, x1: float, y: float, rng: np.random.Generator, gap=(2.0, 6.0)) -> list[Box]:
    """Justified words filling [x0, x1] at height y (varying word widths and spaces)."""
    out, x = [], x0
    while True:
        w = float(rng.uniform(20, 70))
        if x + w > x1:
            if out:  # stretch the last word to the column edge (justified)
                out[-1] = Box(out[-1].x0, y, x1, y + H)
            break
        out.append(Box(x, y, x + w, y + H))
        x += w + float(rng.uniform(*gap))
    return out


def _two_columns(gutter: float, rows: int = 12, seed: int = 0) -> tuple[list[Box], float]:
    rng = np.random.default_rng(seed)
    left_x1 = 400.0
    boxes = []
    for r in range(rows):
        y = 100 + r * H * 1.5
        boxes += _row(0, left_x1, y, rng) + _row(left_x1 + gutter, 2 * left_x1 + gutter, y, rng)
    return boxes, left_x1


def test_narrow_gutter_lines_are_split_per_column():
    boxes, x1 = _two_columns(gutter=1.3 * H)
    merged = group_lines(boxes)
    assert all(g.box.x0 < x1 < g.box.x1 for g in merged)  # group_lines alone reads across the gutter
    lines = split_at_gutters(merged, boxes)
    assert len(lines) == 2 * len(merged)
    assert all(g.box.x1 <= x1 + 0.1 or g.box.x0 >= x1 for g in lines)
    assert sorted(i for g in lines for i in g.word_indices) == list(range(len(boxes)))


def test_single_column_paragraph_is_not_split():
    rng = np.random.default_rng(1)
    boxes = [b for r in range(15) for b in _row(0, 700, 100 + r * H * 1.5, rng, gap=(2.0, 7.0))]
    lines = group_lines(boxes)
    assert len(split_at_gutters(lines, boxes)) == len(lines)


def test_narrow_side_is_not_a_column():
    """A table of contents: titles, then right-aligned page numbers after a gap. The numbers are too narrow to be
    a column, so the lines stay whole."""
    rng = np.random.default_rng(2)
    boxes = []
    for r in range(10):
        y = 100 + r * H * 1.5
        boxes += _row(0, float(rng.uniform(250, 380)), y, rng)
        boxes.append(Box(400, y, 425, y + H))
    lines = group_lines(boxes, gap_factor=10)
    assert len(split_at_gutters(lines, boxes)) == len(lines)


def test_a_gap_in_one_row_only_is_not_a_gutter():
    rng = np.random.default_rng(3)
    boxes = [b for r in range(10) for b in _row(0, 700, 100 + r * H * 1.5, rng)]
    y = 100 + 10 * H * 1.5
    boxes += [Box(0, y, 300, y + H), Box(320, y, 700, y + H)]  # one wide space
    lines = group_lines(boxes)
    assert len(split_at_gutters(lines, boxes)) == len(lines)


def test_topological_order_reads_columns_around_a_spanning_heading():
    # left column starts lower than the right one; a heading spans both between two sections
    l1, r1 = Box(0, 110, 400, 500), Box(420, 100, 820, 480)
    head = Box(250, 520, 570, 550)
    l2, r2 = Box(0, 570, 400, 900), Box(420, 565, 820, 880)
    boxes = [r2, head, l1, l2, r1]
    order = [boxes[i] for i in topological_order(boxes)]
    assert order == [l1, r1, head, l2, r2]


def _verse(top: float, rows: int = 4) -> tuple[list[Box], list[Box]]:
    """Two narrow columns, 0..380 and 575..780, one line every 30."""
    return ([Box(0, top + 30 * r, 380 - 40 * r, top + 30 * r + 20) for r in range(rows)],
            [Box(575, top + 30 * r, 780, top + 30 * r + 20) for r in range(rows)])


def test_a_short_heading_in_the_gutter_separates_the_sections():
    (l1, r1), (l2, r2) = _verse(100), _verse(300)
    for x0, x1 in ((379, 600), (430, 560)):  # touches the left column by a pixel, or no column at all
        head, sub = Box(x0, 240, x1, 270), Box(x0, 272, x1, 292)
        want = [*l1, *r1, head, sub, *l2, *r2]
        mixed = [want[i] for i in np.random.default_rng(5).permutation(len(want))]
        assert [mixed[i] for i in topological_order(mixed)] == want


def test_one_row_with_a_gap_makes_no_heading():
    left, right = Box(0, 200, 380, 220), Box(575, 200, 780, 220)
    alone = Box(430, 100, 560, 120)
    assert topological_order([left, right, alone]) == [0, 2, 1]  # left to right, as without the rule


def test_a_lone_line_of_a_middle_column_is_no_heading():
    # three columns; the caption in the middle one stands between two pictures (no text beside it)
    def rows(y: float) -> list[list[Box]]:
        return [[Box(x, y + 30 * r, x + 250, y + 30 * r + 20) for r in range(3)] for x in (0, 300, 600)]

    top, low = rows(100), rows(300)
    # some rows below lack their middle line, so that left and right are neighbours there
    middle_low = low[1][:1]
    caption = Box(310, 230, 540, 250)
    boxes = [*top[0], *low[0], *top[1], caption, *middle_low, *top[2], *low[2]]
    assert topological_order(boxes) == list(range(len(boxes)))
    # whole blocks and pictures: the middle paragraph has a picture at its left, not text
    boxes = [Box(0, 0, 220, 40), Box(0, 60, 220, 90), Box(20, 100, 200, 270), Box(0, 280, 220, 500),
             Box(300, 100, 480, 120), Box(300, 140, 520, 260), Box(300, 280, 480, 480),
             Box(600, 0, 820, 40), Box(600, 60, 820, 90), Box(600, 150, 820, 500)]
    assert topological_order(boxes) == list(range(len(boxes)))


def test_a_full_line_beside_short_ones_is_no_heading():
    # left column with two short lines; the right column pauses beside the full lines between them
    left = [Box(0, 100 + 30 * r, x1, 120 + 30 * r) for r, x1 in enumerate((400, 90, 400, 400, 90, 400))]
    right = [Box(430, 100 + 30 * r, 800, 120 + 30 * r) for r in (0, 1, 4, 5)]
    boxes = left + right
    assert topological_order(boxes) == list(range(len(boxes)))


def test_blocks_of_touching_columns_stay_columns():
    # paragraphs as whole blocks; a stray word of the right column widened the last block of the left one
    left = [Box(0, 100, 400, 390), Box(0, 400, 400, 690), Box(0, 700, 430, 990)]
    right = [Box(404, 90, 800, 480), Box(404, 490, 800, 800), Box(404, 810, 800, 980)]
    order = topological_order([*right, *left])
    assert order == [3, 4, 5, 0, 1, 2]


def test_columns_whose_boxes_touch_stay_columns():
    # a slightly slanted page: every left line reaches 5 into the right column
    left = [Box(0, 100 + 30 * r, 405, 120 + 30 * r) for r in range(5)]
    right = [Box(400, 100 + 30 * r, 800, 120 + 30 * r) for r in range(5)]
    boxes = [b for pair in zip(left, right, strict=True) for b in pair]
    assert [boxes[i] for i in topological_order(boxes)] == left + right


def test_xy_cut_topological_fallback_only_changes_uncuttable_sets():
    l1, r1, head, l2 = Box(0, 110, 400, 500), Box(420, 100, 820, 480), Box(250, 505, 570, 520), Box(0, 525, 400, 900)
    old = [i for leaf in xy_cut([l1, r1, head, l2], H) for i in leaf]
    new = [i for leaf in xy_cut([l1, r1, head, l2], H, topo=True) for i in leaf]
    assert old == [1, 0, 2, 3]  # no whitespace cut: top-to-bottom puts the right column first
    assert new == [0, 1, 2, 3]


def test_region_spanning_two_columns_becomes_one_block_per_column():
    boxes, x1 = _two_columns(gutter=1.3 * H)
    lines = split_at_gutters(group_lines(boxes), boxes)
    lboxes = [g.box for g in lines]
    region = [("paragraph", 0.9, Box(0, 90, 2 * x1 + 1.3 * H, 400))]
    units = assemble_blocks(lboxes, H, region, col_gap=0.5)
    assert [u.type for u in units] == ["paragraph", "paragraph"]
    assert units[0].box.x1 <= x1 + 0.1 and units[1].box.x0 >= x1
    old = assemble_blocks(lboxes, H, region, column_order=False)
    assert len(old) == 1  # the earlier behaviour: one block, rows alternating between the columns


def test_tables_keep_row_order():
    boxes, x1 = _two_columns(gutter=1.3 * H, rows=4)
    lines = split_at_gutters(group_lines(boxes), boxes)
    lboxes = [g.box for g in lines]
    units = assemble_blocks(lboxes, H, [("table", 0.9, Box(0, 90, 900, 200))], col_gap=0.5)
    assert len(units) == 1
    assert [lboxes[i].cy for i in units[0].lines] == sorted(lboxes[i].cy for i in units[0].lines)


def test_pipeline_options():
    cfg = PipelineConfig()
    assert cfg.gutter_split and cfg.region_column_order and cfg.column_gap == 0.5
    off = pipeline_config_with({"gutter_split": False, "region_column_order": False, "column_gap": 1.5})
    assert (off.gutter_split, off.region_column_order, off.column_gap) == (False, False, 1.5)
    with pytest.raises(ValueError):
        pipeline_config_with({"gutter_split": "no"})


def test_only_eligible_lines_are_split():
    """The pipeline passes lines of paragraph regions (or of none): lists, tables and forms keep whole rows."""
    boxes, x1 = _two_columns(gutter=1.3 * H)
    lines = group_lines(boxes)
    regions = [("list", 0.9, Box(0, 90, 900, 220)), ("paragraph", 0.9, Box(0, 220, 900, 400))]
    joined = line_regions([g.box for g in lines], regions)
    eligible = [ri is None or regions[ri][0] in COLUMN_SPLIT_TYPES for ri in joined]
    assert 0 < sum(eligible) < len(lines)
    out = split_at_gutters(lines, boxes, eligible=eligible)
    assert len(out) == len(lines) + sum(eligible)
    kept = [g for g in out if g.box.x0 < x1 < g.box.x1]  # whole rows left: exactly the list rows
    assert all(g.box.y1 <= 220 + H for g in kept) and len(kept) == len(lines) - sum(eligible)


def test_rivers_of_wide_spaces_are_not_gutters():
    """Letterpress with wide spacing: spaces line up by chance, but a gutter must be clearly wider than the
    line's own spaces."""
    rng = np.random.default_rng(4)
    boxes = []
    for r in range(12):
        y = 100 + r * H * 1.5
        boxes += _row(0, 380, y, rng, gap=(10.0, 14.0)) + _row(392, 800, y, rng, gap=(10.0, 14.0))
    lines = group_lines(boxes)
    assert len(split_at_gutters(lines, boxes)) == len(lines)


def test_ocr_commands_accept_a_layout_model():
    """A layout model other than the active one can be chosen per run (T-092: opt-in newspaper/journal model)."""
    from strataocr.cli.main import build_parser

    p = build_parser()
    for argv in (["ocr", "image", "a.png"], ["ocr", "pdf", "a.pdf"], ["batch", "in", "out"]):
        assert p.parse_args(argv).layout is None  # default: the active model
        assert p.parse_args([*argv, "--layout", "0.1.0+x"]).layout == "0.1.0+x"
