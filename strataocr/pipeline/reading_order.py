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


def split_at_gutters(
    groups: list[LineGroup],
    boxes: list[Box],
    *,
    min_gap: float = 0.6,
    min_rows: int = 5,
    gap_ratio: float = 2.0,
    min_side: float = 6.0,
    probe: float = 0.1,
    eligible: list[bool] | None = None,
) -> list[LineGroup]:
    """Split lines that run across a column gutter (ADR-0030).

    ``group_lines`` joins words whose gap is below 2.5 x the median word height, so a narrow gutter (letterpress
    books, journals and newspapers print gutters of about 1-1.5 x the word height) is read as one line spanning
    both columns. A gap inside a line is a gutter when all of these hold:

    * it is at least ``min_gap`` x the median height (inter-word spaces are about 0.15-0.45 x) and at least
      ``gap_ratio`` x the median of the line's other spaces (wide letterpress spacing makes "rivers" of aligned
      spaces in single-column text; a gutter is clearly wider than the spaces of its own line);
    * a narrow probe (``probe`` x height wide, tried at the middle of the gap and 0.3 x height left of the next
      word, since column edges jitter by a few pixels from row to row) stays free of words over a vertical run in
      which at least ``min_rows`` line pieces lie on each side of it, so the whitespace lines up down the page;
    * the text on both sides is column-wide: the median width of those pieces is at least ``min_side`` x the
      median height, which keeps table-of-contents page numbers, tables and short labels intact.

    ``eligible`` (one flag per group) limits splitting to some lines; the pipeline passes lines that lie in a
    paragraph region or in no region (``line_regions``), so lists, tables and forms keep whole rows. Only the page
    pipeline uses this; table readers keep their own grouping.
    """
    if not groups or not boxes:
        return groups
    med_h = float(np.median([b.h for b in boxes])) or 1.0
    gap_min, side_min, probe_w = min_gap * med_h, min_side * med_h, probe * med_h

    def is_gutter(px0: float, px1: float, ref: Box) -> bool:
        top, bottom = -np.inf, np.inf
        for b in boxes:  # nearest word above/below the reference line that crosses the probe
            if b.x0 < px1 and b.x1 > px0:
                if b.cy < ref.y0:
                    top = max(top, b.y1)
                elif b.cy > ref.y1:
                    bottom = min(bottom, b.y0)
        left: list[float] = []
        right: list[float] = []
        for g in groups:
            gb = g.box
            if gb is None or not (top <= gb.cy <= bottom):
                continue
            lw = [boxes[k] for k in g.word_indices if boxes[k].x1 <= px0]
            rw = [boxes[k] for k in g.word_indices if boxes[k].x0 >= px1]
            if lw:
                left.append(px0 - min(b.x0 for b in lw))
            if rw:
                right.append(max(b.x1 for b in rw) - px1)
        return (
            len(left) >= min_rows
            and len(right) >= min_rows
            and float(np.median(left)) >= side_min
            and float(np.median(right)) >= side_min
        )

    out: list[LineGroup] = []
    for gi, g in enumerate(groups):
        ids = g.word_indices
        if eligible is not None and not eligible[gi]:
            out.append(g)
            continue
        start = 0
        spaces = [boxes[ids[n]].x0 - boxes[ids[n - 1]].x1 for n in range(1, len(ids))]
        for n in range(1, len(ids)):
            a, b = boxes[ids[n - 1]], boxes[ids[n]]
            if b.x0 - a.x1 < gap_min or g.box is None:
                continue
            others = [sp for k, sp in enumerate(spaces) if k != n - 1 and sp > 0]
            if len(others) >= 2 and b.x0 - a.x1 < gap_ratio * float(np.median(others)):
                continue
            probes = ((a.x1 + b.x0) / 2, max((a.x1 + b.x0) / 2, b.x0 - 0.3 * med_h))
            if any(is_gutter(c - probe_w / 2, c + probe_w / 2, g.box) for c in dict.fromkeys(probes)):
                out.append(_line(ids[start:n], boxes))
                start = n
        out.append(g if start == 0 else _line(ids[start:], boxes))
    return out


def _line(ids: list[int], boxes: list[Box]) -> LineGroup:
    box = boxes[ids[0]]
    for k in ids[1:]:
        box = box.union(boxes[k])
    return LineGroup(list(ids), box)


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
    line_boxes: list[Box], med_h: float, col_gap: float = 1.5, row_gap: float = 1.6, depth: int = 0,
    topo: bool = False,
) -> list[list[int]]:
    """Return blocks as lists of line indices, in reading order.

    A set that no whitespace cut can split becomes one leaf. Its items go top-to-bottom, left-to-right, or with
    ``topo`` (ADR-0030) in topological reading order (``topological_order``), which keeps side-by-side columns
    apart when a full-width heading or a stray region blocks every cut."""
    idx = list(range(len(line_boxes)))
    return _xy(idx, line_boxes, med_h, col_gap, row_gap, depth, topo)


def _leaf(idx: list[int], boxes: list[Box], topo: bool) -> list[int]:
    if topo and len(idx) > 1:
        return [idx[k] for k in topological_order([boxes[i] for i in idx])]
    return sorted(idx, key=lambda i: (boxes[i].cy, boxes[i].x0))


def topological_order(boxes: list[Box], min_overlap: float = 0.2) -> list[int]:
    """Reading order of boxes from pairwise rules (after Breuel 2003), for sets XY-cut cannot split.

    ``a`` comes before ``b`` when (1) they overlap horizontally (by at least ``min_overlap`` of the narrower
    width) and ``a`` is higher, or (2) ``a`` lies left of ``b`` and no third box between them vertically
    overlaps both horizontally (a full-width heading between two column sections separates them). Ties
    (and any cycle) resolve top-to-bottom, left-to-right."""
    n = len(boxes)
    if n <= 1:
        return list(range(n))
    x0 = np.array([b.x0 for b in boxes])
    x1 = np.array([b.x1 for b in boxes])
    cy = np.array([b.cy for b in boxes])
    width = np.maximum(x1 - x0, 1e-6)
    ov = np.minimum(x1[:, None], x1[None, :]) - np.maximum(x0[:, None], x0[None, :])
    xov = ov >= min_overlap * np.minimum(width[:, None], width[None, :])
    before = xov & (cy[:, None] < cy[None, :])
    cx = (x0 + x1) / 2
    left = ~xov & (cx[:, None] < cx[None, :])
    lo = np.minimum(cy[:, None], cy[None, :])
    hi = np.maximum(cy[:, None], cy[None, :])
    for a in range(n):
        bs = np.flatnonzero(left[a])
        if bs.size == 0:
            continue
        # between[k, c]: box c lies vertically between a and bs[k] and overlaps both horizontally
        between = (cy[None, :] > lo[a, bs][:, None]) & (cy[None, :] < hi[a, bs][:, None]) & xov[a][None, :] & xov[bs]
        before[a, bs] |= ~between.any(axis=1)
    np.fill_diagonal(before, False)
    import heapq

    indeg = before.sum(axis=0).astype(int)
    key = [(boxes[i].y0, boxes[i].x0, i) for i in range(n)]
    heap = [key[i] for i in range(n) if indeg[i] == 0]
    heapq.heapify(heap)
    out: list[int] = []
    done = np.zeros(n, bool)
    while len(out) < n:
        if not heap:  # cycle: take the top-most remaining box
            i = min((k for k in range(n) if not done[k]), key=lambda k: key[k])
            indeg[i] = 0
            heapq.heappush(heap, key[i])
        _, _, i = heapq.heappop(heap)
        if done[i]:
            continue
        done[i] = True
        out.append(i)
        for j in np.flatnonzero(before[i]):
            if not done[j]:
                indeg[j] -= 1
                if indeg[j] == 0:
                    heapq.heappush(heap, key[j])
    return out


def _xy(idx: list[int], boxes: list[Box], med_h: float, col_gap: float, row_gap: float, depth: int,
        topo: bool = False) -> list[list[int]]:
    if len(idx) <= 1 or depth > 40:
        return [_leaf(idx, boxes, topo)]
    xg = [g for g in _gaps([(boxes[i].x0, boxes[i].x1) for i in idx]) if g[2] >= col_gap * med_h]
    yg = [g for g in _gaps([(boxes[i].y0, boxes[i].y1) for i in idx]) if g[2] >= row_gap * med_h]
    best_x = max(xg, key=lambda g: g[2], default=None)
    best_y = max(yg, key=lambda g: g[2], default=None)
    if best_x is None and best_y is None:
        return [_leaf(idx, boxes, topo)]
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
        return [_leaf(idx, boxes, topo)]
    return _xy(first, boxes, med_h, col_gap, row_gap, depth + 1, topo) + _xy(
        second, boxes, med_h, col_gap, row_gap, depth + 1, topo
    )


@dataclass
class Unit:
    """A block candidate: a layout region (possibly text-less, e.g. a figure) or a fallback text group."""

    type: str
    score: float | None
    box: Box
    lines: list[int]
    # Box used for ordering (ADR-0030): the union of the unit's lines when it has any. A layout region's box can
    # reach across a gutter into the next column, which would put the region after that column's blocks.
    order_box: Box | None = None


# Region types whose lines keep plain top-to-bottom order (rows matter: tables are read row by row).
ROW_ORDER_TYPES = frozenset({"table", "form_field"})
# Region types whose lines are read column by column, and split into one block per column when they form columns
# (ADR-0030). Lists keep row order: a table of contents or a book list ("title - author - price") has aligned gaps
# that look like gutters but is read row by row.
COLUMN_SPLIT_TYPES = frozenset({"paragraph"})

# Region types that may be merged when their boxes overlap (ADR-0031). "body": running text the model is unsure how to
# label (paragraph vs list vs form field over the same lines). "text": also headings, titles, captions and footnotes.
# Figures and tables are never merged: their lines are handled differently (figure text, table reader).
MERGE_TYPES = {
    "body": frozenset({"paragraph", "list", "form_field"}),
    "text": frozenset({"paragraph", "list", "form_field", "heading", "title", "caption", "footnote"}),
}


def _overlap_of_smaller(a: Box, b: Box) -> float:
    iw = min(a.x1, b.x1) - max(a.x0, b.x0)
    ih = min(a.y1, b.y1) - max(a.y0, b.y0)
    if iw <= 0 or ih <= 0:
        return 0.0
    return (iw * ih) / max(1e-6, min((a.x1 - a.x0) * (a.y1 - a.y0), (b.x1 - b.x0) * (b.y1 - b.y0)))


def merge_overlapping_regions(regions: list[tuple[str, float, Box]] | None, min_overlap: float,
                              types: frozenset[str] = MERGE_TYPES["body"]) -> list[tuple[str, float, Box]] | None:
    """Merge layout regions of ``types`` whose boxes overlap by >= ``min_overlap`` of the smaller box (ADR-0031).

    Regions are connected components of the per-pixel class map, so their masks never overlap, but their boxes do
    when the model alternates labels over neighbouring text bands (paragraph, list, paragraph...). Each line then
    joins one of the overlapping regions and reading order takes all lines of one region before the other's,
    interleaving the text. A merged region gets the union box, the label of its largest member box (ties: the
    earlier region) and the area-weighted mean score; it takes the place of its first member, so the result is
    deterministic. Merging repeats until no pair qualifies (a union box can reach new regions)."""
    if not regions:
        return regions
    items: list[tuple[str, float, Box] | None] = list(regions)
    # members[i]: (category, box area, score) of the original regions merged into items[i]
    members: list[list[tuple[str, float, float]]] = [[(c, (b.x1 - b.x0) * (b.y1 - b.y0), s)] for c, s, b in regions]
    changed = True
    while changed:
        changed = False
        for i in range(len(items)):
            a = items[i]
            if a is None or a[0] not in types:
                continue
            for j in range(i + 1, len(items)):
                b = items[j]
                if b is None or b[0] not in types or _overlap_of_smaller(a[2], b[2]) < min_overlap:
                    continue
                members[i] += members[j]
                members[j] = []
                a = _merged(members[i], [a[2], b[2]])
                items[i], items[j] = a, None
                changed = True
    return [it for it in items if it is not None]


def _merged(members: list[tuple[str, float, float]], boxes: list[Box]) -> tuple[str, float, Box]:
    """members: (category, box area, score) of the merged regions in order. Label of the largest box (ties: the
    earlier), area-weighted mean score, union box."""
    best = max(range(len(members)), key=lambda k: (members[k][1], -k))
    area = sum(m[1] for m in members) or 1.0
    return members[best][0], round(sum(m[1] * m[2] for m in members) / area, 4), _union(boxes)


def merge_regions_sharing_lines(lboxes: list[Box], regions: list[tuple[str, float, Box]] | None, min_share: float,
                                types: frozenset[str] = MERGE_TYPES["body"]) -> list[tuple[str, float, Box]] | None:
    """Merge regions of ``types`` that one text line falls into substantially: >= ``min_share`` of the line's
    area inside each (ADR-0031).

    The layout model sometimes splits centred or short lines down the middle (left half "list", right half
    "paragraph"). The two boxes hardly overlap, so ``merge_overlapping_regions`` keeps them, but each line joins one
    of them and the two then read as side-by-side columns. Call this with lines already split at column gutters:
    real columns share no line then. Components are merged as in ``merge_overlapping_regions``."""
    if not regions or not lboxes:
        return regions
    parent = list(range(len(regions)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for lb in lboxes:
        area = max(1e-6, (lb.x1 - lb.x0) * (lb.y1 - lb.y0))
        inside = []
        for ri, (cat, _, rb) in enumerate(regions):
            if cat not in types:
                continue
            iw = min(lb.x1, rb.x1) - max(lb.x0, rb.x0)
            ih = min(lb.y1, rb.y1) - max(lb.y0, rb.y0)
            if iw > 0 and ih > 0 and iw * ih / area >= min_share:
                inside.append(ri)
        for ri in inside[1:]:
            a, b = find(inside[0]), find(ri)
            if a != b:
                parent[max(a, b)] = min(a, b)
    comps: dict[int, list[int]] = {}
    for ri in range(len(regions)):
        comps.setdefault(find(ri), []).append(ri)
    out = []
    for ri in range(len(regions)):
        comp = comps.get(ri)
        if comp is None:
            continue  # merged into an earlier region
        if len(comp) == 1:
            out.append(regions[ri])
            continue
        members = [(regions[k][0], (regions[k][2].x1 - regions[k][2].x0) * (regions[k][2].y1 - regions[k][2].y0),
                    regions[k][1]) for k in comp]
        out.append(_merged(members, [regions[k][2] for k in comp]))
    return out


def assemble_blocks(lboxes: list[Box], med_h: float, regions: list[tuple[str, float, Box]] | None,
                    min_overlap: float = 0.5, column_order: bool = True, col_gap: float = 1.5,
                    topo: bool = True) -> list[Unit]:
    """Group line boxes into blocks and order them.

    With layout regions: each line joins the region covering >= ``min_overlap`` of its area (largest overlap
    wins); lines outside every region form fallback "text" blocks via XY-cut; text-less regions are kept only
    for figures. All units are then ordered by XY-cut over their boxes.

    Lines inside a unit: with ``column_order`` (ADR-0030) the lines of a paragraph region follow XY-cut inside the
    unit, so a region that spans two columns is read column by column and becomes one block per column. Otherwise
    (and always for other region types) they go top-to-bottom, left-to-right. ``topo`` (with ``column_order``)
    orders sets that no whitespace cut splits by ``topological_order`` instead of top-to-bottom.
    ``col_gap`` (x median word height) is the narrowest whitespace every XY-cut here treats as a column gutter.
    """
    if not regions:
        return [Unit("text", None, _union([lboxes[i] for i in ids]), ids)
                for ids in xy_cut(lboxes, med_h, col_gap=col_gap, topo=column_order and topo) if ids]
    assigned: dict[int, list[int]] = {}
    leftover: list[int] = []
    for li, best in enumerate(line_regions(lboxes, regions, min_overlap)):
        if best is None:
            leftover.append(li)
        else:
            assigned.setdefault(best, []).append(li)
    units: list[Unit] = []
    for ri, (cat, score, rb) in enumerate(regions):
        ids = sorted(assigned.get(ri, []), key=lambda i: (lboxes[i].cy, lboxes[i].x0))
        if not ids and cat != "figure":
            continue
        if column_order and len(ids) > 1 and cat in COLUMN_SPLIT_TYPES:
            cuts = xy_cut([lboxes[i] for i in ids], med_h, col_gap=col_gap, topo=topo)
            leaves = [[ids[k] for k in leaf] for leaf in cuts if leaf]
            if _has_columns([_union([lboxes[i] for i in lf]) for lf in leaves]):
                units.extend(Unit(cat, score, _union([lboxes[i] for i in lf]), lf) for lf in leaves)
                continue
            ids = [i for lf in leaves for i in lf]
        units.append(Unit(cat, score, _union([rb, *[lboxes[i] for i in ids]]), ids,
                          _union([lboxes[i] for i in ids]) if ids and column_order else None))
    if leftover:
        for ids in xy_cut([lboxes[i] for i in leftover], med_h, col_gap=col_gap, topo=column_order and topo):
            real = [leftover[i] for i in ids]
            if real:
                units.append(Unit("text", None, _union([lboxes[i] for i in real]), real))
    order_boxes = [u.order_box or u.box for u in units]
    ordered = [i for leaf in xy_cut(order_boxes, med_h, col_gap=col_gap, topo=column_order and topo) for i in leaf]
    return [units[i] for i in ordered]


def line_regions(lboxes: list[Box], regions: list[tuple[str, float, Box]] | None,
                 min_overlap: float = 0.5) -> list[int | None]:
    """Index of the region each line joins: the one covering >= ``min_overlap`` of its area (largest overlap wins;
    later regions win ties), or None."""
    out: list[int | None] = []
    for lb in lboxes:
        area = max(1e-6, (lb.x1 - lb.x0) * (lb.y1 - lb.y0))
        best, best_ov = None, min_overlap
        for ri, (_, _, rb) in enumerate(regions or []):
            iw = min(lb.x1, rb.x1) - max(lb.x0, rb.x0)
            ih = min(lb.y1, rb.y1) - max(lb.y0, rb.y0)
            ov = (iw * ih) / area if iw > 0 and ih > 0 else 0.0
            if ov >= best_ov:
                best, best_ov = ri, ov
        out.append(best)
    return out


def _has_columns(boxes: list[Box]) -> bool:
    """True when some two boxes sit side by side (no horizontal overlap but vertical overlap)."""
    for a in range(len(boxes)):
        for b in range(a + 1, len(boxes)):
            p, q = boxes[a], boxes[b]
            if (p.x1 <= q.x0 or q.x1 <= p.x0) and min(p.y1, q.y1) > max(p.y0, q.y0):
                return True
    return False


def _union(boxes: list[Box]) -> Box:
    out = boxes[0]
    for b in boxes[1:]:
        out = out.union(b)
    return out
