"""Marks on the scanner background and on a facing page's strip are not part of the page (ADR-0045, rule 10)."""

import numpy as np
import pytest

from strataocr.pipeline.page_edges import dark_surround, outside_page

H, W = 1400, 1000


def _lines(x0, x1, y0=150, y1=1300, step=40, word=90, gap=15):
    return [(x, y, min(x + word, x1), y + 22) for y in range(y0, y1, step) for x in range(x0, x1 - 20, word + gap)]


def test_marks_on_the_dark_scanner_bed_are_dropped():
    page = np.full((H, W), 20, np.uint8)
    page[60:1330, 40:960] = 210
    text = _lines(120, 880)
    bed = [(100, 5, 700, 45), (300, 1345, 500, 1390), (5, 600, 35, 640)]
    out = outside_page(page, np.array(text + bed))
    assert not out[: len(text)].any() and out[len(text) :].all()


def test_a_facing_page_strip_is_dropped():
    page = np.full((H, W), 220, np.uint8)
    text = _lines(150, 950)
    strip = [(0, y, 45 + (y // 40) % 3 * 15, y + 22) for y in range(160, 1300, 40)]
    out = outside_page(page, np.array(text + strip))
    assert not out[: len(text)].any() and out[len(text) :].all()
    mirrored = np.array([(W - b[2], b[1], W - b[0], b[3]) for b in text + strip])
    assert (outside_page(page, mirrored) == out).all()


def test_text_cut_off_by_the_scan_edge_stays():
    page = np.full((H, W), 220, np.uint8)
    assert not outside_page(page, np.array(_lines(0, 990))).any()


def test_margin_notes_line_numbers_and_columns_stay():
    page = np.full((H, W), 220, np.uint8)
    numbers = [(60, y, 85, y + 22) for y in range(150, 1300, 200)]  # not at the edge of the scan
    assert not outside_page(page, np.array(_lines(150, 950) + numbers)).any()
    few = [(0, 300, 60, 322), (0, 900, 60, 922)]  # two notes are no strip
    assert not outside_page(page, np.array(_lines(150, 950) + few)).any()
    assert not outside_page(page, np.array(_lines(0, 480) + _lines(520, 1000))).any()


def test_the_first_column_of_a_tightly_cropped_table_stays():
    page = np.full((H, W), 220, np.uint8)
    column = [(12, y, 40, y + 22) for y in range(150, 1300, 40)]
    assert not outside_page(page, np.array(_lines(150, 950) + column)).any()


@pytest.mark.parametrize("margin", [0, 1, 2])
@pytest.mark.parametrize("wobble", [0, 3])
def test_a_number_column_flush_with_the_edge_stays(margin, wobble):
    """A tight screenshot of a table: the prices end at the edge of the image, level with the rows beside them."""
    page = np.full((H, W), 220, np.uint8)
    rows = range(150, 1300, 40)
    prices = [(W - margin - 45 - i % 3 * 15, y + wobble * (i % 2), W - margin, y + 22) for i, y in enumerate(rows)]
    boxes = np.array(_lines(50, 850) + prices)
    assert not outside_page(page, boxes).any()
    mirrored = np.array([(W - x1, y0, W - x0, y1) for x0, y0, x1, y1 in boxes])
    assert not outside_page(page, mirrored).any()


def test_a_dark_page_is_not_background():
    page = np.full((H, W), 30, np.uint8)
    assert dark_surround(page) is None
    assert not outside_page(page, np.array(_lines(100, 900))).any()
    assert outside_page(page, np.zeros((0, 4))).shape == (0,)
