import cv2
import numpy as np
import pytest

from strataocr.core.errors import ValidationFailed
from strataocr.tables.structure import recognize_table, table_to_csv, table_to_html

COLS = [20, 120, 220, 320]
ROWS = [20, 60, 100, 140]


def _page(merge_first_row: bool = False, ruled: bool = True):
    img = np.full((200, 360), 255, np.uint8)
    words, texts = [], []
    if ruled:
        for y in ROWS:
            cv2.line(img, (COLS[0], y), (COLS[-1], y), 0, 1)
        for i, x in enumerate(COLS):
            if merge_first_row and i == 1:
                cv2.line(img, (x, ROWS[1]), (x, ROWS[-1]), 0, 1)  # separator missing inside row 0
            else:
                cv2.line(img, (x, ROWS[0]), (x, ROWS[-1]), 0, 1)
    for r in range(3):
        for c in range(3):
            if merge_first_row and r == 0 and c == 1:
                continue
            x0, y0 = COLS[c] + 10, ROWS[r] + 12
            cv2.rectangle(img, (x0, y0), (x0 + 40, y0 + 14), 0, -1)  # ink blob standing in for a word
            words.append((x0, y0, x0 + 40, y0 + 14))
            texts.append(f"<r{r}c{c}>")
    return img, words, texts


def test_ruled_grid():
    img, words, texts = _page()
    t = recognize_table(img, (30, 32, 310, 126), words, texts)
    assert (t.n_rows, t.n_cols, t.ruled, t.csv_valid) == (3, 3, True, True)
    assert t.grid()[1][2] == "<r1c2>"
    assert "&lt;r0c0&gt;" in table_to_html(t)  # text is escaped
    assert table_to_csv(t).splitlines()[0] == "<r0c0>,<r0c1>,<r0c2>"


def test_merged_cell_detected_and_csv_refused():
    img, words, texts = _page(merge_first_row=True)
    t = recognize_table(img, (30, 32, 310, 126), words, texts)
    first = [c for c in t.cells if c.row == 0 and c.col == 0][0]
    assert first.col_span == 2 and not t.csv_valid and "merged_cells_present" in t.warnings
    assert 'colspan="2"' in table_to_html(t)
    with pytest.raises(ValidationFailed):
        table_to_csv(t)


def test_unruled_table_from_alignment():
    img, words, texts = _page(ruled=False)
    t = recognize_table(img, (30, 32, 310, 126), words, texts)
    assert (t.n_rows, t.n_cols, t.ruled) == (3, 3, False)
    assert any("unruled" in w for w in t.warnings)
    assert t.grid()[2][0] == "<r2c0>"
