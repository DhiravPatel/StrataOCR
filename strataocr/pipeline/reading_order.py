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

import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from strataocr.core.unicode import char_script, script_histogram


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


def group_lines(boxes: list[Box], gap_factor: float = 2.5, tall: float | None = None) -> list[LineGroup]:
    """Words grouped into lines (rule 1 of the module). ``tall``: see ``_group_around_tall``; None = every word counts
    alike."""
    if not boxes:
        return []
    med_h = float(np.median([b.h for b in boxes])) or 1.0
    order = sorted(range(len(boxes)), key=lambda i: boxes[i].x0)
    if tall is not None:
        return _group_around_tall(boxes, order, gap_factor * med_h, 0.5 * med_h, tall * med_h)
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


def _group_around_tall(boxes: list[Box], order: list[int], max_gap: float, max_overlap: float,
                       tall: float) -> list[LineGroup]:
    """``group_lines`` for pages where some boxes reach into the rows above or below: a word with a pen stroke or a
    stain on it, a drop cap, a high vowel sign that touches the row above (ADR-0045, rule 15).

    Such a box (higher than ``tall`` pixels) overlaps two rows completely. It used to join whichever came first, the
    words after it were then compared with it alone and went on in the wrong row, and the row it really belongs to
    broke off. Here it joins the row whose centre is nearest, the words after it are compared with the last word of
    ordinary height, and it bridges the gap in every other row it covers."""
    lines: list[LineGroup] = []
    level: list[Box] = []  # per line: the last word of ordinary height (the last word when there is none)
    end: list[float] = []  # per line: right end of its words of ordinary height (of all when there is none)
    reach: list[float] = []  # per line: right end of its words and of the tall boxes that cover it
    for i in order:
        b = boxes[i]
        high = b.h > tall
        fits: list[tuple[float, float, int]] = []
        for n, ref in enumerate(level):
            ratio = (min(b.y1, ref.y1) - max(b.y0, ref.y0)) / max(1e-6, min(b.h, ref.h))
            if ratio >= 0.5 and b.x0 - end[n] >= -max_overlap and b.x0 - reach[n] < max_gap:
                fits.append((0.0, abs(b.cy - ref.cy), n) if high else (float(ref.h > tall), -ratio, n))
        if not fits:
            lines.append(LineGroup([i], b))
            level.append(b)
            end.append(b.x1)
            reach.append(b.x1)
            continue
        n = min(fits)[2]
        line = lines[n]
        line.word_indices.append(i)
        line.box = line.box.union(b) if line.box else b
        only_tall = level[n].h > tall
        if not high or only_tall:
            end[n] = b.x1 if only_tall and not high else max(end[n], b.x1)
            level[n] = b
        for _, _, k in fits if high else [(0, 0, n)]:
            reach[k] = max(reach[k], b.x1)
    return lines


def row_boxes(groups: list[LineGroup], boxes: list[Box], tall: float) -> list[Box]:
    """``boxes`` where a word higher than ``tall`` x the median is cut to the height of the other words of its line, and
    the boxes of ``groups`` to match (ADR-0045, rule 15). Otherwise one stroke makes a line two or three rows high, and
    it is read before or after the wrong neighbours. Lines of such words only stay as they are."""
    out = list(boxes)
    if not groups:
        return out
    limit = tall * float(np.median([boxes[k].h for g in groups for k in g.word_indices]))
    for g in groups:
        usual = [boxes[k] for k in g.word_indices if boxes[k].h <= limit]
        if usual and len(usual) < len(g.word_indices):
            y0, y1 = min(b.y0 for b in usual), max(b.y1 for b in usual)
            for k in g.word_indices:
                if boxes[k].h > limit:
                    out[k] = Box(boxes[k].x0, y0, boxes[k].x1, y1)
            g.box = _union([out[k] for k in g.word_indices])
    return out


def join_over_holes(groups: list[LineGroup], boxes: list[Box], ink: np.ndarray, max_white: float,
                    eligible: Sequence[bool] | None = None, min_gap: float = 2.0) -> list[LineGroup]:
    """Join two pieces of a row when the wide gap between them holds print that has no word box (ADR-0045, rule 16).

    Words under a pen stroke or a stain can stay undetected. The gap they leave is wider than any gutter, the row falls
    apart, and when that happens in several rows of a paragraph their right ends are read as a column of their own. A
    real gutter or an indent is white. ``ink``: the page's ink (> 0) in the frame of ``boxes``. Joined are neighbours in
    a row, at least ``min_gap`` x the median word height apart, when no white stretch between them (looked at over the
    middle half of the row) is wider than ``max_white`` x that height. ``eligible`` as in ``split_at_gutters``."""
    if len(groups) < 2:
        return groups
    med_h = float(np.median([b.h for b in boxes])) or 1.0
    order = sorted((n for n, g in enumerate(groups) if g.box is not None and (eligible is None or eligible[n])),
                   key=lambda n: min(boxes[k].x0 for k in groups[n].word_indices))
    into: dict[int, int] = {}  # line -> the line at its left that it goes on from
    taken: set[int] = set()
    for n in order:
        first = boxes[groups[n].word_indices[0]]
        near: tuple[float, int, Box] | None = None
        for m in order:
            last = boxes[groups[m].word_indices[-1]]
            shared = min(first.y1, last.y1) - max(first.y0, last.y0)
            if m != n and last.x1 <= first.x0 and shared >= 0.5 * min(first.h, last.h) and (
                    near is None or last.x1 > near[0]):
                near = (last.x1, m, last)
        if near is None or near[1] in taken or first.x0 - near[0] < min_gap * med_h:
            continue
        last = near[2]
        y0, y1 = max(first.y0, last.y0), min(first.y1, last.y1)
        band = ink[max(0, round(y0 + (y1 - y0) / 4)):max(0, round(y1 - (y1 - y0) / 4)),
                   max(0, round(last.x1)):max(0, round(first.x0))]
        if band.size == 0:
            continue
        marks = np.flatnonzero((band > 0).any(axis=0))
        white = np.diff(np.concatenate(([-1], marks, [band.shape[1]]))) - 1
        if white.max() <= max_white * med_h:
            into[n] = near[1]
            taken.add(near[1])
    if not into:
        return groups
    follows = {m: n for n, m in into.items()}
    out: list[LineGroup] = []
    for n, g in enumerate(groups):
        if n in into:
            continue
        ids, k = list(g.word_indices), n
        while k in follows:
            k = follows[k]
            ids += groups[k].word_indices
        out.append(g if k == n else _line(ids, boxes))
    return out


def drop_noise_lines(groups: list[LineGroup], scores: list[float], min_score: float) -> tuple[list[LineGroup], int]:
    """Lines whose mean word score is at least ``min_score``, and how many were dropped (ADR-0045). A page that would
    lose more than three quarters of its words keeps everything: there the page is hard to read, not noisy."""
    keep = [g for g in groups if float(np.mean([scores[k] for k in g.word_indices])) >= min_score]
    if 4 * sum(len(g.word_indices) for g in keep) < sum(len(g.word_indices) for g in groups):
        return groups, 0
    return keep, len(groups) - len(keep)


def drawn_rules(boxes: list[Box], texts: list[str], min_height: float, min_aspect: float = 2.0) -> set[int]:
    """Words that are a drawn upright line (the frame of a page or a picture, a column rule) read as a danda or a dash.

    Such a stroke stands beside many rows of text. It joins the line of one of them, whose box then covers all these
    rows, and the reading order falls apart. A word is one when it holds no letter, digit or bracket, is at least
    ``min_height`` x as tall as the median word with a letter or digit and ``min_aspect`` x as tall as wide, and has no
    word with a letter or digit of at least half its height beside it: the danda of a large heading has one."""
    letters = [any(c.isalnum() for c in t) for t in texts]
    if not any(letters):
        return set()  # no text to compare with
    med_h = float(np.median([b.h for b, has in zip(boxes, letters, strict=True) if has])) or 1.0

    def beside(a: Box, b: Box) -> bool:
        return (2 * b.h >= a.h and min(a.y1, b.y1) - max(a.y0, b.y0) >= 0.5 * b.h
                and max(a.x0, b.x0) - min(a.x1, b.x1) <= a.h)

    return {i for i, b in enumerate(boxes)
            if b.h >= min_height * med_h and b.h >= min_aspect * (b.x1 - b.x0) and not letters[i]
            and not any(unicodedata.category(c) in ("Ps", "Pe") for c in texts[i])
            and not any(letters[k] and beside(b, o) for k, o in enumerate(boxes))}


def trim_edge_marks(groups: list[LineGroup], boxes: list[Box], texts: list[str], scores: list[float],
                    min_score: float) -> tuple[list[LineGroup], int]:
    """Lines without the words at either end that hold no letter or digit and score below ``min_score``: specks and
    rules read as punctuation (ADR-0045). A line made only of such words goes. Also returns the words removed."""
    def speck(k: int) -> bool:
        return scores[k] < min_score and not any(c.isalnum() for c in texts[k])

    out: list[LineGroup] = []
    removed = 0
    for g in groups:
        ids = g.word_indices
        lo, hi = 0, len(ids)
        while lo < hi and speck(ids[lo]):
            lo += 1
        while hi > lo and speck(ids[hi - 1]):
            hi -= 1
        removed += len(ids) - (hi - lo)
        if hi - lo == len(ids):
            out.append(g)
        elif hi > lo:
            out.append(_line(ids[lo:hi], boxes))
    return out, removed


STROKES = frozenset("।॥|¦-‐‑–—―_")  # what page borders and rules are read as


def drop_stray_marks(groups: list[LineGroup], boxes: list[Box], texts: list[str], scores: list[float],
                     min_score: float, keep: Sequence[bool]) -> tuple[list[LineGroup], int]:
    """The lines without page borders, ornaments and dirt that were read as marks (ADR-0045), and how many words went.

    * A line made only of dandas, bars and dashes goes, whatever its score: a border reads as a sure danda, a rule as a
      sure dash. Lines of other marks ("* * *", "}", "$") only lose words by the next rule; one with a star stays whole.
    * In the other lines a word of one or two characters that scores below ``min_score`` goes when it holds no letter,
      sign or digit, or only Latin letters while the rest of the line has letters and none of them is Latin.

    ``keep``: lines that are left alone, such as those of tables, where a lone dash means "none"."""
    def stray(k: int, group: LineGroup) -> bool:
        if len(texts[k]) > 2 or scores[k] >= min_score:
            return False
        if not _readable(texts[k]):
            return True
        if not all(char_script(c) == "Latin" for c in texts[k] if _readable(c)) or any(c.isdigit() for c in texts[k]):
            return False
        rest = script_histogram(" ".join(texts[n] for n in group.word_indices if n != k))
        return bool(rest) and "Latin" not in rest

    out: list[LineGroup] = []
    removed = 0
    for g, kept in zip(groups, keep, strict=True):
        text = "".join(texts[k] for k in g.word_indices)
        ids = g.word_indices
        if not kept and STROKES.issuperset(text):
            ids = []
        elif not kept and (_readable(text) or "*" not in text):
            ids = [k for k in ids if not stray(k, g)]
        removed += len(g.word_indices) - len(ids)
        if len(ids) == len(g.word_indices):
            out.append(g)
        elif ids:
            out.append(_line(ids, boxes))
    return out, removed


def _readable(text: str) -> bool:
    """True when ``text`` holds a letter, a sign or a digit."""
    return any(unicodedata.category(c)[0] in "LMN" for c in text)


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


def split_at_known_gutters(groups: list[LineGroup], boxes: list[Box], *, min_witnesses: int = 3, reach: float = 25.0,
                           min_gap: float = 0.3, min_side: float = 6.0, short_side: float | None = None,
                           short_witnesses: int = 6, eligible: list[bool] | None = None) -> list[LineGroup]:
    """Split lines that still run across a gutter their neighbours stop at (ADR-0030 amendment 1).

    ``split_at_gutters`` asks that a gutter be clearly wider than the line's other spaces, which justified lines with
    wide word spaces fail. One such line reads as a full-width heading and breaks the column order around it. Here
    the evidence comes from the rows near it: a gap (>= ``min_gap`` x the median word height, ``min_side`` x of text
    on both sides) is a gutter when at least ``min_witnesses`` rows within ``reach`` x the median height already have
    two lines side by side with their gap at the same place. Split lines are witnesses for the next round.

    The last line of a paragraph can be shorter than that. ``short_side``: one of the two sides may be as short as this
    x the median height when at least ``short_witnesses`` rows show the gutter and the gap covers most (60 %) of
    theirs. An ordinary space in a heading above the columns, before the last word of a ragged line or after the number
    of a list item does not. None = off."""
    if not groups or not boxes:
        return groups
    med_h = float(np.median([b.h for b in boxes])) or 1.0
    flags = list(eligible) if eligible is not None else [True] * len(groups)
    out = list(groups)
    changed = True
    while changed:
        changed = False
        seen: list[tuple[float, float, float]] = []  # (gap start, gap end, height on the page)
        placed = [g.box for g in out if g.box is not None]
        x0s, y0s, x1s, y1s = np.array([(b.x0, b.y0, b.x1, b.y1) for b in placed], np.float64).reshape(-1, 4).T
        for box in placed:
            level = np.minimum(y1s, box.y1) - np.maximum(y0s, box.y0) >= 0.5 * np.minimum(y1s - y0s, box.y1 - box.y0)
            right = np.flatnonzero((x0s >= box.x1) & level)
            if len(right):
                near = placed[right[np.argmin(x0s[right])]]
                if near.x0 - box.x1 <= 3 * med_h and min(near.x1 - near.x0, box.x1 - box.x0) >= min_side * med_h:
                    seen.append((box.x1, near.x0, (box.cy + near.cy) / 2))
        if len(seen) < min_witnesses:
            break
        from_x, to_x, at_y = np.array(seen, np.float64).T
        nxt: list[LineGroup] = []
        nxt_flags: list[bool] = []
        for g, ok in zip(out, flags, strict=True):
            cut = None
            if ok and g.box is not None:
                ids = g.word_indices
                for n in range(1, len(ids)):
                    a, b = max(boxes[k].x1 for k in ids[:n]), boxes[ids[n]].x0
                    less, more = sorted((a - g.box.x0, g.box.x1 - b))
                    short = less < min_side * med_h
                    if b - a < min_gap * med_h or more < min_side * med_h or (
                            short and (short_side is None or less < short_side * med_h)):
                        continue
                    need, share = (short_witnesses, 0.6) if short else (min_witnesses, 0.5)
                    size = np.maximum if short else np.minimum
                    hits = np.count_nonzero(
                        (np.abs(at_y - g.box.cy) <= reach * med_h)
                        & (np.minimum(b, to_x) - np.maximum(a, from_x) >= share * size(b - a, to_x - from_x)))
                    if hits >= need:
                        cut = n
                        break
            if cut is None:
                nxt.append(g)
                nxt_flags.append(ok)
            else:
                nxt += [_line(g.word_indices[:cut], boxes), _line(g.word_indices[cut:], boxes)]
                nxt_flags += [ok, ok]
                changed = True
        out, flags = nxt, nxt_flags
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
    (and any cycle) resolve top-to-bottom, left-to-right.

    Two cases count as horizontal overlap although the boxes hardly share any width (ADR-0030 amendment 2): a short
    heading over the gutter of the columns below or above it (``_headings_as_wide_as_columns``), and a box that lies
    wholly above another, touches its width at all and does not continue a column at its left."""
    n = len(boxes)
    if n <= 1:
        return list(range(n))
    x0, x1 = _headings_as_wide_as_columns(boxes)
    y0 = np.array([b.y0 for b in boxes])
    y1 = np.array([b.y1 for b in boxes])
    cy = (y0 + y1) / 2
    height = np.maximum(y1 - y0, 1e-6)
    width = np.maximum(x1 - x0, 1e-6)
    ov = np.minimum(x1[:, None], x1[None, :]) - np.maximum(x0[:, None], x0[None, :])
    xov = ov >= min_overlap * np.minimum(width[:, None], width[None, :])
    lower = np.minimum(height[:, None], height[None, :])
    beside = np.minimum(y1[:, None], y1[None, :]) - np.maximum(y0[:, None], y0[None, :]) >= -0.5 * lower
    at_left = x1[:, None] <= x0[None, :] + 0.3 * height[None, :]
    at_left &= width[:, None] >= 0.3 * width[None, :]  # a column, not a page number beside a heading
    in_column = (beside & at_left).any(axis=0)
    above = (y1[:, None] <= y0[None, :] + 0.3 * lower) & (ov > 0) & ~in_column[:, None]
    xov |= above | above.T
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


def _headings_as_wide_as_columns(boxes: list[Box], min_rows: int = 2, reach: float = 20.0,
                                 ) -> tuple[np.ndarray, np.ndarray]:
    """Left and right edges of the boxes, where a heading over a column gutter gets the width of the columns.

    A short centred heading can lie in the gutter and hardly touch either column, so ``topological_order`` would see
    no relation between them. It counts as a heading when all of this holds:

    - it stands alone in its row (specks aside), and starts and ends inside the width of the columns;
    - on one side of it, within ``reach`` x the median height, it covers the middle of the gap between two neighbours
      in at least ``min_rows`` rows and in most of the rows there. One row is not enough: any two words in a row have a
      gap. A full line of the left column covers the gap only where the lines beside it are short;
    - nothing that has text or pictures on both sides stands in its place: that is a middle column, and this may be a
      line of it."""
    x0 = np.array([b.x0 for b in boxes])
    x1 = np.array([b.x1 for b in boxes])
    y0 = np.array([b.y0 for b in boxes])
    y1 = np.array([b.y1 for b in boxes])
    height = np.maximum(y1 - y0, 1e-6)
    med_h = float(np.median(height))
    shared = np.minimum(y1[:, None], y1[None, :]) - np.maximum(y0[:, None], y0[None, :])
    lower = np.minimum(height[:, None], height[None, :])
    text = x1 - x0 >= 1.5 * height  # not a speck or a lone digit
    beside = (shared >= 0.5 * lower) & (x0[None, :] >= x1[:, None]) & text[None, :] & text[:, None]
    lefts = np.flatnonzero(beside.any(axis=1))
    if lefts.size < min_rows:
        return x0, x1
    rights = np.array([int(np.argmin(np.where(beside[a], x0, np.inf))) for a in lefts])
    middle = (x1[lefts] + x0[rights]) / 2
    width = x1 - x0
    next_to = (shared > 0) & (width[:, None] >= 0.3 * width[None, :])  # by a column or a picture, not by a speck
    centre = ((next_to & (x1[:, None] <= x0[None, :])).any(axis=0)
              & (next_to & (x0[:, None] >= x1[None, :])).any(axis=0))
    top, bottom = np.minimum(y0[lefts], y0[rights]), np.maximum(y1[lefts], y1[rights])
    crowded = (shared >= 0.25 * lower) & (width[None, :] >= 0.3 * width[:, None])
    np.fill_diagonal(crowded, False)
    out0, out1 = x0.copy(), x1.copy()
    for i in np.flatnonzero(text & ~crowded.any(axis=1)):
        over = (middle > x0[i]) & (middle < x1[i])
        below = (top >= y1[i] - 0.3 * med_h) & (top <= y1[i] + reach * med_h)
        above = (bottom <= y0[i] + 0.3 * med_h) & (bottom >= y0[i] - reach * med_h)
        shares = np.minimum(x1[i], x1) - np.maximum(x0[i], x0) >= 0.5 * np.minimum(x1[i] - x0[i], x1 - x0)
        for side in (below, above):
            rows = side & over
            if int(rows.sum()) < max(min_rows, 0.5 * int(side.sum())):
                continue
            left, right = float(x0[lefts[rows]].min()), float(x1[rights[rows]].max())
            near = (y1 >= top[side].min()) & (y0 <= bottom[side].max())
            if x0[i] > left + med_h and x1[i] < right - med_h and not (centre & shares & near).any():
                out0[i], out1[i] = min(out0[i], left), max(out1[i], right)
    return out0, out1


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
# The lines of a dark column beside the page's other text (ADR-0050): one block of its own, joined with nothing.
SIDE_COLUMN = "side_column"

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


def with_columns(regions: Sequence[tuple[str, float | None, Box]] | None, groups: list[LineGroup],
                 column: Sequence[int | None]) -> Sequence[tuple[str, float | None, Box]] | None:
    """``regions`` and one more for the lines of each dark side column (ADR-0050), so that they are read as one block
    and not between the lines beside them. ``column``: for each word the column it stands in, or None."""
    boxes: dict[int, list[Box]] = {}
    for g in groups:
        n = column[g.word_indices[0]] if g.word_indices else None
        if n is not None and g.box is not None:
            boxes.setdefault(n, []).append(g.box)
    return [*(regions or ()), *((SIDE_COLUMN, None, _union(b)) for b in boxes.values())] if boxes else regions


def assemble_blocks(lboxes: list[Box], med_h: float, regions: Sequence[tuple[str, float | None, Box]] | None,
                    min_overlap: float = 0.5, column_order: bool = True, col_gap: float = 1.5,
                    topo: bool = True, row_merge_width: float | None = None) -> list[Unit]:
    """Group line boxes into blocks and order them.

    With layout regions: each line joins the region covering >= ``min_overlap`` of its area (largest overlap
    wins); lines outside every region form fallback "text" blocks via XY-cut; text-less regions are kept only
    for figures. All units are then ordered by XY-cut over their boxes.

    Lines inside a unit: with ``column_order`` (ADR-0030) the lines of a paragraph region follow XY-cut inside the
    unit, so a region that spans two columns is read column by column and becomes one block per column. Otherwise
    (and always for other region types) they go top-to-bottom, left-to-right. ``topo`` (with ``column_order``)
    orders sets that no whitespace cut splits by ``topological_order`` instead of top-to-bottom.
    ``col_gap`` (x median word height) is the narrowest whitespace every XY-cut here treats as a column gutter.
    ``row_merge_width`` (ADR-0045): join the columns of one table, list or index (``merge_row_units``); None = off.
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
    units = [units[i] for i in ordered]
    return units if row_merge_width is None else merge_row_units(units, lboxes, med_h, row_merge_width)


def line_regions(lboxes: list[Box], regions: Sequence[tuple[str, float | None, Box]] | None,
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


def row_order(ids: list[int], boxes: list[Box]) -> list[int]:
    """``ids`` row by row (ADR-0045): a line joins a row when it overlaps the nearest piece of that row vertically
    by at least half the smaller height and sits beside every piece of it. Sorting by vertical centre alone swaps
    cells of one row whose boxes differ by a pixel."""
    rows: list[list[int]] = []
    for i in sorted(ids, key=lambda k: (boxes[k].cy, boxes[k].x0)):
        b = boxes[i]
        best: list[int] | None = None
        for r in rows[-3:]:
            if any(min(b.x1, boxes[k].x1) - max(b.x0, boxes[k].x0) > 0.3 * b.h for k in r):
                continue
            near = boxes[min(r, key=lambda k: min(abs(boxes[k].x1 - b.x0), abs(boxes[k].x0 - b.x1)))]
            if min(b.y1, near.y1) - max(b.y0, near.y0) >= 0.5 * min(b.h, near.h):
                best = r
        if best is None:
            rows.append([i])
        else:
            best.append(i)
    rows.sort(key=lambda r: float(np.mean([boxes[k].cy for k in r])))
    return [i for r in rows for i in sorted(r, key=lambda k: boxes[k].x0)]


def merge_row_units(units: list[Unit], lboxes: list[Box], med_h: float, max_width: float,
                    min_aligned: float = 0.6) -> list[Unit]:
    """Join side-by-side units that are columns of one table, list or index, and read them row by row (ADR-0045).

    The layout model often labels each column of a book list ("title - author - price") as its own region, which
    then reads column by column. Two units are joined when all of this holds:

    - they share at least half of the shorter one's height and hardly overlap sideways (or both are tables, forms or
      lists and no line of one lies on a line of the other: a long heading row makes the boxes overlap);
    - at least one is a table, form or list, and none is a caption or a dark side column;
    - the narrower one's median line is under ``max_width`` x the median word height (columns of running text are
      wider). Unless both are tables, forms or lists (long titles beside a price column), the wider one's is too, or it
      has fewer lines than the narrower one, which is not a list: running text beside a word or a side list (the skills
      of a CV) stays apart;
    - at least ``min_aligned`` of the lines of the unit with fewer lines sit level with a line of the other.

    The joined unit keeps the place of its first member and the type and score of the member with the most lines."""
    row_types = ROW_ORDER_TYPES | {"list"}
    parent = list(range(len(units)))

    def find(i: int) -> int:
        while parent[i] != i:
            i = parent[i]
        return i

    bx = [_union([lboxes[i] for i in u.lines]) if u.lines else None for u in units]
    width = [float(np.median([lboxes[i].x1 - lboxes[i].x0 for i in u.lines])) if u.lines else 0.0 for u in units]

    def level(i: int, j: int) -> bool:
        p, q = lboxes[i], lboxes[j]
        return min(p.y1, q.y1) - max(p.y0, q.y0) >= 0.5 * min(p.h, q.h)

    def apart(a: int, b: int) -> bool:
        """No line of one unit lies on a line of the other."""
        return not any(level(i, j) and min(lboxes[i].x1, lboxes[j].x1) - max(lboxes[i].x0, lboxes[j].x0) > 0.3 * med_h
                       for i in units[a].lines for j in units[b].lines)

    for a in range(len(units)):
        for b in range(a + 1, len(units)):
            p, q = bx[a], bx[b]
            types = {units[a].type, units[b].type}
            if p is None or q is None or not types & row_types or types & {"caption", SIDE_COLUMN}:
                continue
            both = types <= row_types
            slim, wide = sorted((a, b), key=lambda i: width[i])
            # one word labelled "form_field" in the next column must not pull running text into its row
            text_beside = not both and width[wide] >= max_width * med_h and (
                units[slim].type == "list" or len(units[wide].lines) >= len(units[slim].lines))
            if width[slim] >= max_width * med_h or text_beside:
                continue
            if min(p.y1, q.y1) - max(p.y0, q.y0) < 0.5 * min(p.h, q.h):
                continue
            if (min(p.x1, q.x1) - max(p.x0, q.x0) > 0.3 * min(p.x1 - p.x0, q.x1 - q.x0)
                    and not (both and apart(a, b))):
                continue
            few, many = sorted((units[a].lines, units[b].lines), key=len)
            if sum(any(level(i, j) for j in many) for i in few) >= min_aligned * len(few):
                ra, rb = find(a), find(b)
                parent[max(ra, rb)] = min(ra, rb)
    out: list[Unit] = []
    for i, u in enumerate(units):
        members = [units[k] for k in range(len(units)) if find(k) == i]
        if not members:
            continue  # joined into an earlier unit
        if len(members) > 1:
            lead = max(members, key=lambda m: len(m.lines))
            ids = row_order([k for m in members for k in m.lines], lboxes)
            u = Unit(lead.type, lead.score, _union([m.box for m in members]), ids, _union([lboxes[k] for k in ids]))
        elif u.type in row_types:
            u.lines = row_order(u.lines, lboxes)
        out.append(u)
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
