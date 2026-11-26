"""Table structure recognition (baseline v0.1, deterministic, no external engine).

Input: the page image (upright frame), a table region box and the recognized words inside it.
1. Ruled tables: binarize the region; extract horizontal / vertical ruling lines with long, thin morphological
   openings; row and column separators are the clustered line positions. A grid cell spans several grid columns
   (rows) when the separator between them is missing inside the cell's band -> merged cells.
2. Unruled tables (fewer than 2 separators in a direction): rows from word-center clustering, columns from
   gaps in the x-projection of all words.
3. Words are assigned to the cell containing their center. Cells keep their source word indices, so every
   value is traceable to page geometry.
A structure is ``csv_valid`` only if it has no spans and every word landed in a cell; otherwise CSV export is
refused rather than flattening the table incorrectly.
"""

from __future__ import annotations

import csv
import html
import io
from dataclasses import dataclass, field

import cv2
import numpy as np

from strataocr.core.errors import ValidationFailed

STRUCTURE_VERSION = "table-structure-v0.1"


@dataclass
class Cell:
    row: int
    col: int
    row_span: int
    col_span: int
    box: tuple[float, float, float, float]
    word_indices: list[int] = field(default_factory=list)
    text: str = ""


@dataclass
class TableStructure:
    box: tuple[float, float, float, float]
    n_rows: int
    n_cols: int
    cells: list[Cell]
    ruled: bool
    csv_valid: bool
    warnings: list[str] = field(default_factory=list)

    def grid(self) -> list[list[str]]:
        g = [["" for _ in range(self.n_cols)] for _ in range(self.n_rows)]
        for c in self.cells:
            g[c.row][c.col] = c.text
        return g


def _cluster(values: list[float], tol: float) -> list[float]:
    out: list[list[float]] = []
    for v in sorted(values):
        if out and v - out[-1][-1] <= tol:
            out[-1].append(v)
        else:
            out.append([v])
    return [float(np.mean(c)) for c in out]


def _ruling_lines(crop: np.ndarray) -> tuple[list[float], list[float], np.ndarray, np.ndarray]:
    h, w = crop.shape
    binv = cv2.adaptiveThreshold(crop, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 15, 10)
    hk = cv2.getStructuringElement(cv2.MORPH_RECT, (max(10, w // 6), 1))
    vk = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(10, h // 6)))
    hmask = cv2.morphologyEx(binv, cv2.MORPH_OPEN, hk)
    vmask = cv2.morphologyEx(binv, cv2.MORPH_OPEN, vk)
    rows = np.where((hmask > 0).sum(axis=1) > 0.5 * w)[0].tolist()
    cols = np.where((vmask > 0).sum(axis=0) > 0.5 * h)[0].tolist()
    return _cluster(rows, 3), _cluster(cols, 3), hmask, vmask


def _gap_separators(intervals: list[tuple[float, float]], lo: float, hi: float, min_gap: float) -> list[float]:
    """Separator positions at the middle of whitespace gaps between merged 1-D intervals (plus both ends)."""
    merged: list[list[float]] = []
    for a, b in sorted(intervals):
        if merged and a <= merged[-1][1] + min_gap:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    seps = [lo] + [(merged[k][1] + merged[k + 1][0]) / 2 for k in range(len(merged) - 1)] + [hi]
    return seps


def recognize_table(
    gray: np.ndarray,
    box: tuple[float, float, float, float],
    word_boxes: list[tuple[float, float, float, float]],
    word_texts: list[str],
) -> TableStructure:
    med_h = float(np.median([b[3] - b[1] for b in word_boxes])) if word_boxes else 10.0
    margin = max(3, int(round(med_h)))  # regions hug the text; the outer ruling lines sit just outside
    x0, y0, x1, y1 = (int(round(v)) for v in box)
    x0, y0 = max(0, x0 - margin), max(0, y0 - margin)
    x1, y1 = min(gray.shape[1], x1 + margin), min(gray.shape[0], y1 + margin)
    if x1 - x0 < 8 or y1 - y0 < 8:
        raise ValidationFailed("table region too small")
    crop = gray[y0:y1, x0:x1]
    rows, cols, _, vmask = _ruling_lines(crop)
    warnings: list[str] = []
    rel = [(bx0 - x0, by0 - y0, bx1 - x0, by1 - y0) for bx0, by0, bx1, by1 in word_boxes]
    ruled = len(rows) >= 2 and len(cols) >= 2
    if ruled and rel:  # close an open border if text lies outside the outermost ruling line
        cys = [(b[1] + b[3]) / 2 for b in rel]
        cxs = [(b[0] + b[2]) / 2 for b in rel]
        if min(cys) < rows[0]:
            rows.insert(0, 0.0)
        if max(cys) > rows[-1]:
            rows.append(float(y1 - y0))
        if min(cxs) < cols[0]:
            cols.insert(0, 0.0)
        if max(cxs) > cols[-1]:
            cols.append(float(x1 - x0))
    if len(rows) < 2:
        rows = _gap_separators([(b[1], b[3]) for b in rel], 0, y1 - y0, med_h * 0.2)
    if len(cols) < 2:
        cols = _gap_separators([(b[0], b[2]) for b in rel], 0, x1 - x0, med_h * 0.8)
    if not ruled:
        warnings.append("unruled_table_structure_inferred_from_text_alignment")
    n_rows, n_cols = len(rows) - 1, len(cols) - 1
    if n_rows < 1 or n_cols < 1:
        raise ValidationFailed("could not infer any table rows/columns")
    # Merged cells: walk the grid; extend a cell right while the vertical separator is absent in its row band.
    taken = np.zeros((n_rows, n_cols), bool)
    cells: list[Cell] = []
    for r in range(n_rows):
        for c in range(n_cols):
            if taken[r, c]:
                continue
            cs = 1
            if ruled:
                while c + cs < n_cols:
                    sep = int(round(cols[c + cs]))
                    band = vmask[
                        int(rows[r]) + 2 : max(int(rows[r]) + 3, int(rows[r + 1]) - 2), max(0, sep - 2) : sep + 3
                    ]
                    if band.size and (band > 0).any(axis=1).mean() > 0.5:
                        break
                    cs += 1
            taken[r, c : c + cs] = True
            cb = (cols[c] + x0, rows[r] + y0, cols[c + cs] + x0, rows[r + 1] + y0)
            cells.append(Cell(r, c, 1, cs, (float(cb[0]), float(cb[1]), float(cb[2]), float(cb[3]))))
    unassigned = 0
    for wi, (bx0, by0, bx1, by1) in enumerate(word_boxes):
        cx, cy = (bx0 + bx1) / 2, (by0 + by1) / 2
        hit = next(
            (cell for cell in cells if cell.box[0] <= cx < cell.box[2] and cell.box[1] <= cy < cell.box[3]), None
        )
        if hit is None:
            unassigned += 1
        else:
            hit.word_indices.append(wi)
    from strataocr.pipeline.reading_order import Box, group_lines

    for cell in cells:
        idx = cell.word_indices
        lines = group_lines([Box(*word_boxes[i]) for i in idx])
        lines.sort(key=lambda ln: ln.box.cy if ln.box else 0.0)
        cell.word_indices = [idx[k] for ln in lines for k in ln.word_indices]
        cell.text = " ".join(word_texts[i] for i in cell.word_indices)
    if unassigned:
        warnings.append(f"{unassigned}_words_outside_cells")
    spans = any(c.col_span > 1 or c.row_span > 1 for c in cells)
    if spans:
        warnings.append("merged_cells_present")
    return TableStructure(
        (float(x0), float(y0), float(x1), float(y1)),
        n_rows,
        n_cols,
        cells,
        ruled,
        csv_valid=not spans and unassigned == 0,
        warnings=warnings,
    )


def table_to_html(t: TableStructure) -> str:
    rows: dict[int, list[Cell]] = {}
    for c in t.cells:
        rows.setdefault(c.row, []).append(c)
    out = ["<table>"]
    for r in range(t.n_rows):
        out.append("  <tr>")
        for c in sorted(rows.get(r, []), key=lambda c: c.col):
            span = (f' colspan="{c.col_span}"' if c.col_span > 1 else "") + (
                f' rowspan="{c.row_span}"' if c.row_span > 1 else ""
            )
            out.append(f"    <td{span}>{html.escape(c.text)}</td>")
        out.append("  </tr>")
    out.append("</table>")
    return "\n".join(out)


def table_to_csv(t: TableStructure) -> str:
    if not t.csv_valid:
        raise ValidationFailed(
            "table structure is not a simple grid (merged cells or unassigned words); "
            "CSV would misrepresent it — use JSON or HTML export"
        )
    buf = io.StringIO()
    csv.writer(buf).writerows(t.grid())
    return buf.getvalue()
