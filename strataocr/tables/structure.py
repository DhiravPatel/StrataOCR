"""Table structure recognition (baseline v0.2, deterministic, no external engine).

Input: the page image (upright frame), a table region box and the recognized words inside it.
1. Ruled tables: binarize the region; extract horizontal / vertical ruling lines with long, thin morphological
   openings, kept only if they are thin intensity valleys (fold/shadow band edges are steps, not lines). Row and
   column separators are the clustered line positions. Separators interrupted by merged cells are recovered if
   they span at least one full cell edge of that grid. A grid cell spans several grid columns when the vertical
   separator is missing inside its row band, and several grid rows when the horizontal separator is missing across
   its column band -> merged cells (col and row spans). Separator presence is tested on a text-height-scale
   opening so short separator segments between two merged cells are not mistaken for gaps.
2. Unruled tables (fewer than 2 ruling lines in either direction, e.g. no rules or only a header underline): rows
   from whitespace gaps in the y-projection, columns from gaps in the x-projection of all words. No spans are
   inferred for unruled tables.
3. Words are assigned to the cell containing their center. Cells keep their source word indices, so every
   value is traceable to page geometry.
A structure is ``csv_valid`` only if it has no spans and every word landed in a cell; otherwise CSV export is
refused rather than flattening the table incorrectly.
"""

from __future__ import annotations

import csv
import html
import io
from collections.abc import Sequence
from dataclasses import dataclass, field

import cv2
import numpy as np

from strataocr.core.errors import ValidationFailed

STRUCTURE_VERSION = "table-structure-v0.2"
LINE_COVERAGE = 0.5  # fraction of the region a primary ruling line must cover
SEP_TOL = 4  # px searched either side of a separator's global position when testing it inside one cell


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


def _cluster(values: Sequence[float], tol: float) -> list[float]:
    out: list[list[float]] = []
    for v in sorted(values):
        if out and v - out[-1][-1] <= tol:
            out[-1].append(v)
        else:
            out.append([v])
    return [float(np.mean(c)) for c in out]


def _is_valley(crop: np.ndarray, pos: int, lo: int, hi: int, axis: int, k: int = 5, c: int = 10) -> bool:
    """Is there a thin dark line at ``pos`` (row if axis 0, column if axis 1) along [lo, hi)? Uses the median
    cross-profile so text touching the line in some rows does not matter. A ruling line is a valley (darker than
    the paper ``k`` px away on both sides); the soft edge of a fold/shadow band is a step and is rejected."""
    m = crop if axis == 0 else crop.T
    n = m.shape[0]
    a, b = max(0, pos - k), min(n, pos + k + 1)
    if pos - k < 0 or pos + k >= n:  # at the crop edge: only the inner side can be checked
        prof = np.median(m[a:b, lo:hi], axis=1).astype(np.int32)
        centre = int(prof[max(0, pos - a - 1) : pos - a + 2].min())
        side = int(prof[-1]) if pos - k < 0 else int(prof[0])
        return centre + c <= side
    prof = np.median(m[a:b, lo:hi], axis=1).astype(np.int32)
    centre = int(prof[k - 1 : k + 2].min())
    return centre + c <= int(prof[0]) and centre + c <= int(prof[-1])


def _recover(
    crop: np.ndarray, mask: np.ndarray, lines: list[float], cross: list[float], axis: int, min_len: int
) -> list[float]:
    """Add separators of orientation ``axis`` (0: rows, 1: cols) that fully span at least one interval between
    ``cross`` separators (or a crop edge): >= 90% coverage, reaching every bounding separator, and a thin valley in
    intensity. Text never reaches from one separator to the next because cells are padded."""
    m = mask if axis == 0 else mask.T
    size = m.shape[1]
    bounds = [(0.0, False), *((v, True) for v in cross), (float(size - 1), False)]
    extra: list[float] = []
    for (a, a_line), (b, b_line) in zip(bounds, bounds[1:], strict=False):
        lo, hi = (int(a) - 1 if a_line else int(a) + 3), (int(b) + 2 if b_line else int(b) - 3)
        lo = max(0, lo)
        if hi - lo < min_len:
            continue
        seg = m[:, lo:hi]
        ok = seg.mean(axis=1) >= 0.9
        if a_line:
            ok &= seg[:, :8].mean(axis=1) >= 0.5
        if b_line:
            ok &= seg[:, -8:].mean(axis=1) >= 0.5
        for v in _cluster(np.where(ok)[0].tolist(), 3):
            if _is_valley(crop, int(round(v)), lo, hi, axis):
                extra.append(v)
    return _cluster([*lines, *extra], 3) if extra else lines


def _ruling_lines(crop: np.ndarray, med_h: float) -> tuple[list[float], list[float], np.ndarray, np.ndarray]:
    """Row / column separator positions plus cell-scale line masks (horizontal, vertical).

    Primary lines cover >= LINE_COVERAGE of the region (long openings) and must be thin intensity valleys (so the
    edges of fold/shadow bands are not lines). Separators interrupted by merged cells are then recovered if they
    fully span at least one cell edge (``_recover``) on a cell-scale opening (about one text height, so a
    single-cell segment survives)."""
    h, w = crop.shape
    binv = cv2.adaptiveThreshold(crop, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 15, 10)
    hk = cv2.getStructuringElement(cv2.MORPH_RECT, (max(10, w // 6), 1))
    vk = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(10, h // 6)))
    hmask = cv2.morphologyEx(binv, cv2.MORPH_OPEN, hk)
    vmask = cv2.morphologyEx(binv, cv2.MORPH_OPEN, vk)
    rows = _cluster(np.where((hmask > 0).sum(axis=1) > LINE_COVERAGE * w)[0].tolist(), 3)
    cols = _cluster(np.where((vmask > 0).sum(axis=0) > LINE_COVERAGE * h)[0].tolist(), 3)
    rows = [y for y in rows if _is_valley(crop, int(round(y)), 0, w, 0)]
    cols = [x for x in cols if _is_valley(crop, int(round(x)), 0, h, 1)]
    k = max(5, int(round(med_h)))
    hloc = cv2.morphologyEx(binv, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (k, 1)))
    vloc = cv2.morphologyEx(binv, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, k)))
    hd = cv2.dilate(hloc, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 3))) > 0
    vd = cv2.dilate(vloc, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 1))) > 0
    if rows or cols:
        rows = _recover(crop, hd, rows, cols, 0, 8)
        cols = _recover(crop, vd, cols, rows, 1, 8)
        rows = _recover(crop, hd, rows, cols, 0, 8)
    return rows, cols, hloc, vloc


def _present(band: np.ndarray, axis: int) -> bool:
    """A separator is present if some single line of the band (a column of a vertical band, ``axis=0``; a row of a
    horizontal band, ``axis=1``) is inked over more than half of its length. Searching a +-SEP_TOL window absorbs
    residual skew; requiring one continuous line keeps scattered glyph strokes from counting."""
    return bool(band.size) and float((band > 0).mean(axis=axis).max()) > 0.5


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
    rows, cols, hloc, vloc = _ruling_lines(crop, med_h)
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
    if not ruled:  # partial rules (header underline, top/bottom rules) are not a grid: use text alignment
        rows = _gap_separators([(b[1], b[3]) for b in rel], 0, y1 - y0, med_h * 0.2)
        cols = _gap_separators([(b[0], b[2]) for b in rel], 0, x1 - x0, med_h * 0.8)
        warnings.append("unruled_table_structure_inferred_from_text_alignment")
    n_rows, n_cols = len(rows) - 1, len(cols) - 1
    if n_rows < 1 or n_cols < 1:
        raise ValidationFailed("could not infer any table rows/columns")
    # Merged cells: walk the grid in reading order; extend a cell right while the vertical separator is absent in
    # its row band, then down while the horizontal separator is absent across its column band.
    taken = np.zeros((n_rows, n_cols), bool)
    cells: list[Cell] = []
    if ruled:

        def vsep(k: int, r: int) -> bool:  # vertical separator k present inside row r?
            sep, ya, yb = int(round(cols[k])), int(rows[r]) + 2, int(rows[r + 1]) - 2
            return _present(vloc[ya : max(ya + 1, yb), max(0, sep - SEP_TOL) : sep + SEP_TOL + 1], axis=0)

        def hsep(k: int, c0: int, c1: int) -> bool:  # horizontal separator k present across columns [c0, c1)?
            sep, xa, xb = int(round(rows[k])), int(cols[c0]) + 2, int(cols[c1]) - 2
            return _present(hloc[max(0, sep - SEP_TOL) : sep + SEP_TOL + 1, xa : max(xa + 1, xb)], axis=1)

    for r in range(n_rows):
        for c in range(n_cols):
            if taken[r, c]:
                continue
            cs = rs = 1
            if ruled:
                while c + cs < n_cols and not taken[r, c + cs] and not vsep(c + cs, r):
                    cs += 1
                while r + rs < n_rows and not taken[r + rs, c : c + cs].any() and not hsep(r + rs, c, c + cs):
                    rs += 1
            taken[r : r + rs, c : c + cs] = True
            cb = (cols[c] + x0, rows[r] + y0, cols[c + cs] + x0, rows[r + rs] + y0)
            cells.append(Cell(r, c, rs, cs, (float(cb[0]), float(cb[1]), float(cb[2]), float(cb[3]))))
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
