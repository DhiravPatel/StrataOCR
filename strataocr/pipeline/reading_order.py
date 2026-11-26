"""Geometric reading order for left-to-right scripts: words -> lines -> blocks (recursive XY-cut).

1. Lines: words are grouped when they overlap vertically (>= 50% of the smaller height) and the
   horizontal gap to the line's right end is < ``gap_factor`` x median word height (prevents merging
   across columns).
2. Blocks: recursive XY-cut over line boxes. At each level the widest whitespace gap (vertical gaps
   must exceed ``col_gap`` x median height; horizontal gaps ``row_gap`` x median height) splits the set;
   vertical cuts order left->right, horizontal cuts top->bottom. Leaves are blocks.
Limitations: right-to-left scripts and vertical text are not handled; complex magazine layouts may
need the planned learned layout model.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Box:
    x0: float
    y0: float
    x1: float
    y1: float

    @property
    def h(self) -> float:
        return self.y1 - self.y0

    @property
    def cy(self) -> float:
        return (self.y0 + self.y1) / 2

    @classmethod
    def of(cls, poly) -> Box:
        p = np.asarray(poly, float)
        return cls(float(p[:, 0].min()), float(p[:, 1].min()), float(p[:, 0].max()), float(p[:, 1].max()))

    def union(self, o: Box) -> Box:
        return Box(min(self.x0, o.x0), min(self.y0, o.y0), max(self.x1, o.x1), max(self.y1, o.y1))


@dataclass
class LineGroup:
    word_indices: list[int] = field(default_factory=list)
    box: Box | None = None


def group_lines(boxes: list[Box], gap_factor: float = 2.5) -> list[LineGroup]:
    if not boxes:
        return []
    med_h = float(np.median([b.h for b in boxes])) or 1.0
    order = sorted(range(len(boxes)), key=lambda i: boxes[i].x0)
    lines: list[LineGroup] = []
    for i in order:
        b = boxes[i]
        best, best_ov = None, 0.0
        for ln in lines:
            lb = ln.box
            assert lb is not None
            last = boxes[ln.word_indices[-1]]
            ov = min(b.y1, last.y1) - max(b.y0, last.y0)
            ratio = ov / max(1e-6, min(b.h, last.h))
            gap = b.x0 - lb.x1
            if ratio >= 0.5 and -0.5 * med_h <= gap < gap_factor * med_h and ratio > best_ov:
                best, best_ov = ln, ratio
        if best is None:
            lines.append(LineGroup([i], b))
        else:
            best.word_indices.append(i)
            best.box = best.box.union(b) if best.box else b
    for ln in lines:
        ln.word_indices.sort(key=lambda k: boxes[k].x0)
    return lines


def _gaps(intervals: list[tuple[float, float]]) -> list[tuple[float, float, float]]:
    """Return whitespace gaps (start, end, size) between merged 1-D intervals."""
    merged: list[list[float]] = []
    for a, b in sorted(intervals):
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    return [(merged[k][1], merged[k + 1][0], merged[k + 1][0] - merged[k][1]) for k in range(len(merged) - 1)]


def xy_cut(
    line_boxes: list[Box], med_h: float, col_gap: float = 1.5, row_gap: float = 1.6, depth: int = 0
) -> list[list[int]]:
    """Return blocks as lists of line indices, in reading order."""
    idx = list(range(len(line_boxes)))
    return _xy(idx, line_boxes, med_h, col_gap, row_gap, depth)


def _xy(idx: list[int], boxes: list[Box], med_h: float, col_gap: float, row_gap: float, depth: int) -> list[list[int]]:
    if len(idx) <= 1 or depth > 40:
        return [sorted(idx, key=lambda i: (boxes[i].cy, boxes[i].x0))]
    xg = [g for g in _gaps([(boxes[i].x0, boxes[i].x1) for i in idx]) if g[2] >= col_gap * med_h]
    yg = [g for g in _gaps([(boxes[i].y0, boxes[i].y1) for i in idx]) if g[2] >= row_gap * med_h]
    best_x = max(xg, key=lambda g: g[2], default=None)
    best_y = max(yg, key=lambda g: g[2], default=None)
    if best_x is None and best_y is None:
        return [sorted(idx, key=lambda i: (boxes[i].cy, boxes[i].x0))]
    # Prefer horizontal cuts (full-width separations such as titles) unless a column gap is clearly larger.
    if best_y is not None and (best_x is None or best_y[2] * 1.5 >= best_x[2]):
        cut = (best_y[0] + best_y[1]) / 2
        first = [i for i in idx if boxes[i].cy < cut]
        second = [i for i in idx if boxes[i].cy >= cut]
    else:
        assert best_x is not None
        cut = (best_x[0] + best_x[1]) / 2
        first = [i for i in idx if (boxes[i].x0 + boxes[i].x1) / 2 < cut]
        second = [i for i in idx if (boxes[i].x0 + boxes[i].x1) / 2 >= cut]
    if not first or not second:
        return [sorted(idx, key=lambda i: (boxes[i].cy, boxes[i].x0))]
    return _xy(first, boxes, med_h, col_gap, row_gap, depth + 1) + _xy(
        second, boxes, med_h, col_gap, row_gap, depth + 1
    )


@dataclass
class Unit:
    """A block candidate: a layout region (possibly text-less, e.g. a figure) or a fallback text group."""

    type: str
    score: float | None
    box: Box
    lines: list[int]


def assemble_blocks(lboxes: list[Box], med_h: float, regions: list[tuple[str, float, Box]] | None,
                    min_overlap: float = 0.5) -> list[Unit]:
    """Group line boxes into blocks and order them.

    With layout regions: each line joins the region covering >= ``min_overlap`` of its area (largest overlap
    wins); lines outside every region form fallback "text" blocks via XY-cut; text-less regions are kept only
    for figures. All units are then ordered by XY-cut over their boxes; lines inside a unit go top-to-bottom,
    left-to-right.
    """
    if not regions:
        return [Unit("text", None, _union([lboxes[i] for i in ids]), ids) for ids in xy_cut(lboxes, med_h) if ids]
    assigned: dict[int, list[int]] = {}
    leftover: list[int] = []
    for li, lb in enumerate(lboxes):
        area = max(1e-6, (lb.x1 - lb.x0) * (lb.y1 - lb.y0))
        best, best_ov = None, min_overlap
        for ri, (_, _, rb) in enumerate(regions):
            iw = min(lb.x1, rb.x1) - max(lb.x0, rb.x0)
            ih = min(lb.y1, rb.y1) - max(lb.y0, rb.y0)
            ov = (iw * ih) / area if iw > 0 and ih > 0 else 0.0
            if ov >= best_ov:
                best, best_ov = ri, ov
        if best is None:
            leftover.append(li)
        else:
            assigned.setdefault(best, []).append(li)
    units: list[Unit] = []
    for ri, (cat, score, rb) in enumerate(regions):
        ids = sorted(assigned.get(ri, []), key=lambda i: (lboxes[i].cy, lboxes[i].x0))
        if ids or cat == "figure":
            box = _union([rb, *[lboxes[i] for i in ids]])
            units.append(Unit(cat, score, box, ids))
    if leftover:
        for ids in xy_cut([lboxes[i] for i in leftover], med_h):
            real = [leftover[i] for i in ids]
            if real:
                units.append(Unit("text", None, _union([lboxes[i] for i in real]), real))
    ordered = [i for leaf in xy_cut([u.box for u in units], med_h) for i in leaf]
    return [units[i] for i in ordered]


def _union(boxes: list[Box]) -> Box:
    out = boxes[0]
    for b in boxes[1:]:
        out = out.union(b)
    return out
