"""Word boxes for detector training from real pages that have a transcription but no geometry (T-090 follow-up).

Our own pipeline places the words, so its boxes alone would only teach the detector what it already does. What the
transcription adds is **where words begin and end**: a word the detector cut into pieces is joined again, and a box
holding several transcribed words is cut at the white gaps between them. Every box is then fitted to the ink of its
word, as tightly as the synthetic labels are, and takes in signs below the letters that the detector cut off. Everything
the transcription does not confirm is returned as an ``ignore`` region, which the detector's loss leaves out
(``training.detection.make_targets``): words that match nothing, boxes over two text lines, and ink without a box that
has the size of text, a danda or a dot leader. So a word the detector misses is never taught as background, but it is
not taught as a word either: these labels cannot repair text it never finds.

The regions follow ``strata-pages-jsonl`` (original-page pixels, clockwise polygons; ADR-0006).
"""

from __future__ import annotations

import unicodedata
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import TYPE_CHECKING

import cv2
import numpy as np

from strataocr.core.unicode import normalize
from strataocr.data.manifest import Region
from strataocr.data.page_alignment import GAP_COST, MAX_GAP, MIN_EXACT_SHARE, distance, edge_marks
from strataocr.detection.geometry import order_clockwise

if TYPE_CHECKING:
    from strataocr.pipeline.schema import Page

LABEL_RULES = "page-boxes-v2"  # change it with the rules: a half-finished set is not continued with other ones
MAX_PIECES = 3  # boxes for one word
MAX_WORDS = 8  # words in one box: small print with wide spaces is often read as half a line at once
REGROUP_COST = 0.1  # a join or cut must explain the letters better than plain pairs do
MAX_DISTANCE = 0.5  # share of letters that may differ when one box stands for one word
REGROUP_DISTANCE = 0.34
EDGE_DISTANCE = 0.2  # before the first and after the last word read exactly right
MAX_JOIN_GAP = 0.4  # x word height: pieces of one word are closer than this, most spaces are wider
MAX_MARK_GAP = 1.0  # x word height: a mark further than this from a word does not belong to it
SMALL_PRINT = 30  # px, word height
MIN_CUT_GAP = 0.12  # x word height: a box is cut only at a gap the eye can see
CLEAR_GAP = 1.5  # the gaps between words are this much wider than the widest one inside a word
INK_MARGIN = 0.06  # x word height: white between a word's ink and its box, as in the synthetic labels
MAX_GROWTH = 0.35  # x word height: a box is not moved out further than this to take in its ink
SIGN_GAP = 0.15  # x word height: a sign below the letters stands closer to its word than this
SIGN_REACH = 0.8  # x word height: and does not end further away from it than this
SIGN_WIDTH = 0.15  # x word height: smaller ones are specks
SIGN_SHADE = 0.4  # from the shade of the word's ink (0) to that of the paper around it (1)
MARK_HEIGHT = (0.45, 1.5)  # x word height: dandas, "!" and ":" are about as tall as a letter, table rules longer
DOTTED = 0.7  # a long line with less ink than this is a dot leader, not a rule
TALL = 1.75  # x the page's word height: a box this tall that holds another word covers two lines
MIN_LABELLED = 0.6  # share of the transcribed words that must get a box; the others are ignored, not background


@dataclass
class PageBoxes:
    regions: list[Region]
    reason: str | None = None  # why the page gives no labels
    stats: Counter[str] = field(default_factory=Counter)


DANDAS = "।॥"
Group = tuple[int, int, int, int]  # ref[i1:i2] is printed in hyp[j1:j2]


def _groups_in_gap(ref: Sequence[str], hyp: Sequence[str]) -> list[Group]:
    """Cheapest monotone matching of two short word lists where one read word may show up to MAX_WORDS transcribed
    words, or one transcribed word up to MAX_PIECES read ones."""
    n, m = len(ref), len(hyp)
    moves = [(1, 1), *((1, k) for k in range(2, MAX_PIECES + 1)), *((k, 1) for k in range(2, MAX_WORDS + 1))]
    cost = np.full((n + 1, m + 1), np.inf)
    cost[0, 0] = 0
    step: dict[tuple[int, int], tuple[int, int]] = {}
    for i in range(n + 1):
        for j in range(m + 1):
            options = [(cost[i - 1, j] + GAP_COST, (1, 0))] if i else []
            options += [(cost[i, j - 1] + GAP_COST, (0, 1))] if j else []
            for a, b in moves:
                if i >= a and j >= b:
                    whole, read = "".join(ref[i - a:i]), "".join(hyp[j - b:j])
                    if a + b > 2 and min(len(whole), len(read)) < (1 - REGROUP_DISTANCE) * max(len(whole), len(read)):
                        continue  # the lengths alone differ too much
                    d = distance(whole, read)
                    options.append((cost[i - a, j - b] + d + (REGROUP_COST if a + b > 2 else 0.0), (a, b)))
            if options:
                cost[i, j], step[i, j] = min(options)
    out: list[Group] = []
    i, j = n, m
    while i or j:
        a, b = step[i, j]
        if a and b:
            out.append((i - a, i, j - b, j))
        i, j = i - a, j - b
    return out[::-1]


def _moved(ref: Sequence[str], hyp: Sequence[str], groups: Sequence[Group]) -> list[Group]:
    """Words read exactly right that the matching in order leaves over: columns, notes and verse typed in another
    order than we read them. For a box it does not matter which of two equal words it shows."""
    placed = {i for a, b, _, _ in groups for i in range(a, b)}
    shown = {j for _, _, a, b in groups for j in range(a, b)}
    free: dict[str, list[int]] = defaultdict(list)
    for i, word in enumerate(ref):
        if i not in placed and len(word) > 3:
            free[word].append(i)
    out = []
    for j, word in enumerate(hyp):
        if j not in shown and free.get(word):
            i = free[word].pop(0)
            out.append((i, i + 1, j, j + 1))
    return out


def align_groups(ref: Sequence[str], hyp: Sequence[str]) -> list[Group]:
    """Which read words show which transcribed words. Empty when too little of the page was read right."""
    out: list[Group] = []
    exact = 0
    ops = SequenceMatcher(None, ref, hyp, autojunk=False).get_opcodes()
    for k, (op, i1, i2, j1, j2) in enumerate(ops):
        if op == "equal":
            exact += i2 - i1
            if i2 - i1 > 1 or len(ref[i1]) > 3:  # a lone short match may be a coincidence
                out += [(i1 + q, i1 + q + 1, j1 + q, j1 + q + 1) for q in range(i2 - i1)]
        elif op == "replace" and max(i2 - i1, j2 - j1) <= MAX_GAP:
            edge = k in (0, len(ops) - 1)
            for a, b, c, d in _groups_in_gap(ref[i1:i2], [h.replace(" ", "") for h in hyp[j1:j2]]):
                read = "".join(hyp[j1 + c:j1 + d]).replace(" ", "")
                limit = EDGE_DISTANCE if edge else MAX_DISTANCE if b - a == d - c == 1 else REGROUP_DISTANCE
                whole = "".join(ref[i1 + a:i1 + b])
                # one word for one word, but far shorter or longer: the box holds a piece of it, or a second word
                same_size = min(len(whole), len(read)) >= (1 - REGROUP_DISTANCE) * max(len(whole), len(read))
                if same_size and distance(whole, read) <= limit:
                    out.append((i1 + a, i1 + b, j1 + c, j1 + d))
    moved = _moved(ref, hyp, out)
    return out + moved if ref and (exact + len(moved)) / len(ref) >= MIN_EXACT_SHARE else []


def _regroup_ok(refs: Sequence[str], reads: Sequence[str]) -> bool:
    """Whether several words on one side really belong to the one on the other: the marks at both ends agree, and no
    piece explains the letters better by being left out (the tail of a word broken at the line end, say)."""
    whole, read = "".join(refs), "".join(reads)
    if edge_marks(whole) != edge_marks(read):
        return False
    pieces, single = (reads, whole) if len(reads) > 1 else (refs, read)
    d = distance(whole, read)
    return all(distance("".join([*pieces[:k], *pieces[k + 1:]]), single) > d for k in range(len(pieces)))


def _ink(gray: np.ndarray, height: float) -> np.ndarray:
    """Dark strokes (1) on paper (0), without specks much smaller than the dot of an i."""
    block = max(15, int(height * 1.5) // 2 * 2 + 1)
    # in small print the filter would take the full stops with the grain
    smooth = cv2.medianBlur(gray, 3) if height >= SMALL_PRINT else gray
    ink = cv2.adaptiveThreshold(smooth, 1, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV,
                                block, 12)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    solid = stats[:, cv2.CC_STAT_AREA] >= max(4.0, (0.08 * height) ** 2)
    solid[0] = False
    return solid[labels].astype(np.uint8)


def _frame(poly: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Top-left corner, unit vectors along and down the word, width and height of a word box."""
    p = order_clockwise(poly)
    right, down = p[1] - p[0], p[3] - p[0]
    w, h = float(np.hypot(*right)), float(np.hypot(*down))
    return p[0], right / max(w, 1e-6), down / max(h, 1e-6), w, h


def _gap(a: np.ndarray, b: np.ndarray, height: float) -> float:
    """White between two word boxes along the line of the first (either side); infinite when they are not level."""
    o, right, down, *_ = _frame(a)
    if abs((b.mean(axis=0) - a.mean(axis=0)) @ down) > 0.6 * height:
        return float(np.inf)
    x, y = (a - o) @ right, (b - o) @ right
    return float(max(y.min() - x.max(), x.min() - y.max()))


def _joined(polys: Sequence[np.ndarray]) -> np.ndarray:
    """The box around pieces of one word, along the direction of the widest piece."""
    o, right, down, *_ = _frame(max(polys, key=lambda p: _frame(p)[3]))
    pts = np.concatenate(polys) - o
    x, y = pts @ right, pts @ down
    return np.array([o + a * right + b * down for a, b in ((x.min(), y.min()), (x.max(), y.min()),
                                                           (x.max(), y.max()), (x.min(), y.max()))])


def _letters(word: str) -> int:
    """Characters that take up width in print (not the marks above and below letters)."""
    return max(1, sum(unicodedata.category(c) != "Mn" for c in word))


def _split_ok(bounds: Sequence[float], words: Sequence[str], h: float) -> bool:
    """Whether the pieces are about as wide as their letters need."""
    widths = [b - a for a, b in zip(bounds[::2], bounds[1::2], strict=True)]
    need = [_letters(w) for w in words]
    unit = sum(widths) / sum(need)
    return all(abs(x - n * unit) <= max(0.6 * h, 0.35 * n * unit) for x, n in zip(widths, need, strict=True))


def _gaps(ink: np.ndarray, poly: np.ndarray) -> list[tuple[int, int]]:
    """White gaps (start, end) along a word box, between its first and its last ink."""
    o, right, down, w, h = _frame(poly)
    cols, rows = max(1, round(w)), max(1, round(h))
    m = np.array([[right[0], down[0], o[0]], [right[1], down[1], o[1]]], np.float64)
    flat = cv2.warpAffine(ink, m, (cols, rows), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)
    # the box's edge rows hold strokes of the lines above and below
    middle = flat[round(0.15 * rows):max(1, round(0.85 * rows))]
    empty = middle.sum(axis=0) <= 0.05 * len(middle)
    edges = np.flatnonzero(np.diff(np.concatenate([[0], empty.astype(np.int8), [0]])))
    return [(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2], strict=True) if a > 0 and b < cols]


def _cut(ink: np.ndarray, poly: np.ndarray, words: Sequence[str],
         min_gap: float = MIN_CUT_GAP) -> tuple[list[np.ndarray], list[float]] | None:
    """The box of each of ``words`` inside ``poly`` and the width of the white gaps between them (x box height).

    The words are cut at the widest gaps. None when these do not stand out, for typists also put a space where the
    print has none, and the box would be cut between two letters; or when a piece is too wide or narrow for its word."""
    o, right, down, w, h = _frame(poly)
    widest = sorted(_gaps(ink, poly), key=lambda g: g[0] - g[1])
    need = len(words) - 1
    if len(widest) < need:
        return None
    white = [y - x for x, y in widest] + [0]
    if white[need - 1] < max(min_gap * h, CLEAR_GAP * white[need]):
        return None
    cuts = sorted(widest[:need])
    b = [0.0, *(float(x) for g in cuts for x in g), w]
    if not _split_ok(b, words, h):
        return None
    return ([np.array([o + x * right, o + y * right, o + y * right + h * down, o + x * right + h * down])
             for x, y in zip(b[::2], b[1::2], strict=True)], [(y - x) / h for x, y in cuts])


def _word_and_dandas(text: str) -> list[str]:
    """``text`` with the dandas before and after it set apart: "॥क॥" gives "॥", "क", "॥". Other marks stay: they are
    printed close to their word, so what stands apart in the box is a stroke of the next word."""
    core = text.strip(DANDAS)
    if not core or core == text:
        return [text]
    at = text.index(core)
    return [t for t in (text[:at], core, text[at + len(core):]) if t]


def _sums(labels: np.ndarray, n: int, values: np.ndarray | None = None) -> np.ndarray:
    """Per component: the sum of ``values`` over its pixels, or their number."""
    return np.bincount(labels.ravel(), weights=None if values is None else values.ravel(), minlength=n)


class _InkFit:
    """Fits a box to the ink of its word. Connected strokes that lie mostly inside the box belong to it, and so do
    signs straight below them that are in no box (``boxes``: all read words): vowel signs and joined letters that the
    detector cut off."""

    def __init__(self, gray: np.ndarray, ink: np.ndarray, height: float, boxes: Sequence[np.ndarray]):
        self.height, self.ink, self.gray = height, ink, gray
        n, self.labels, self.stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
        area = self.stats[:, cv2.CC_STAT_AREA]
        self.shade = _sums(self.labels, n, gray) / np.maximum(area, 1)
        known = np.zeros(ink.shape, np.uint8)
        for p in boxes:
            cv2.fillPoly(known, [np.round(p).astype(np.int32)], 1)
        self.free = _sums(self.labels[known > 0], n) < 0.5 * area
        self.free[0] = False

    def _signs(self, mine: np.ndarray) -> np.ndarray:
        """Free strokes straight below the strokes ``mine`` of a word, about as dark as they are: print that shows
        through from the back of the leaf is lighter."""
        a = self.stats[mine]
        x0, y0 = a[:, 0].min(), a[:, 1].min()
        x1, y1 = (a[:, 0] + a[:, 2]).max(), (a[:, 1] + a[:, 3]).max()
        near, reach = SIGN_GAP * self.height, SIGN_REACH * self.height
        around = np.s_[y0:int(y1 + reach) + 1, x0:x1]
        ids = np.unique(self.labels[around])
        ids = ids[self.free[ids]]
        if not len(ids):
            return ids
        x, y, w, h = self.stats[ids, :4].T
        paper = self.gray[around][self.ink[around] == 0].mean()
        dark = np.average(self.shade[mine], weights=a[:, cv2.CC_STAT_AREA])
        # "!" and dandas of the next line are tall and thin, signs are not
        return ids[(x >= x0 - near) & (x + w <= x1 + near) & (w >= SIGN_WIDTH * self.height) & (h <= 2 * w)
                   & (y - y1 <= near) & (y + h - y1 <= reach)
                   & (self.shade[ids] <= dark + SIGN_SHADE * (paper - dark))]

    def __call__(self, poly: np.ndarray) -> np.ndarray:
        o, right, down, w, h = _frame(poly)
        page_h, page_w = self.labels.shape
        x0, y0 = np.clip(np.floor(poly.min(axis=0)).astype(int), 0, [page_w, page_h])
        x1, y1 = np.clip(np.ceil(poly.max(axis=0)).astype(int) + 1, 0, [page_w, page_h])
        inside = np.zeros((max(0, y1 - y0), max(0, x1 - x0)), np.uint8)
        if not inside.size:
            return poly
        cv2.fillPoly(inside, [np.round(poly - [x0, y0]).astype(np.int32)], 1)
        ids, counts = np.unique(self.labels[y0:y1, x0:x1][inside > 0], return_counts=True)
        area = self.stats[ids, cv2.CC_STAT_AREA]
        # strokes far taller than the word are rules and frames; a heading may be much larger than the page's text
        mine = ids[(ids > 0) & (counts >= 0.5 * area)
                   & (self.stats[ids, cv2.CC_STAT_HEIGHT] <= 2 * max(self.height, h))]
        if not len(mine):
            return poly
        grow = MAX_GROWTH * self.height
        ax, ay = max(0, int(x0 - grow)), max(0, int(y0 - grow))
        area_labels = self.labels[ay:int(y1 + grow) + 1, ax:int(x1 + grow) + 1]
        ys, xs = np.nonzero(np.isin(area_labels, mine))
        pts = np.stack([xs + ax + 0.5, ys + ay + 0.5], axis=1) - o
        x, y = pts @ right, pts @ down
        pad = INK_MARGIN * self.height
        # a side whose ink runs on too far belongs to something bigger (a rule, a letter of the next line): it stays
        left, end = x.min() - pad, x.max() + pad
        top, bottom = y.min() - pad, y.max() + pad
        left, end = left if left >= -grow else 0.0, end if end <= w + grow else w
        top, bottom = top if top >= -grow else 0.0, bottom if bottom <= h + grow else h
        for sx, sy, sw, sh in self.stats[self._signs(mine), :4]:
            bottom = max(bottom, (np.array([sx + sw / 2, sy + sh]) - o) @ down + pad)
        return np.array([o + a * right + b * down for a, b in ((left, top), (end, top), (end, bottom), (left, bottom))])


def _rectangles(mask: np.ndarray, cell: int) -> list[np.ndarray]:
    """Axis-aligned rectangles covering a cell mask exactly; equal runs of neighbouring rows are merged."""
    out: list[np.ndarray] = []
    open_runs: dict[tuple[int, int], int] = {}
    for y in range(mask.shape[0] + 1):
        runs: set[tuple[int, int]] = set()
        if y < mask.shape[0]:
            e = np.flatnonzero(np.diff(np.concatenate([[0], mask[y].astype(np.int8), [0]])))
            runs = {(int(a), int(b)) for a, b in zip(e[::2], e[1::2], strict=True)}
        for run in [r for r in open_runs if r not in runs]:
            y0 = open_runs.pop(run)
            out.append(np.array([[run[0], y0], [run[1], y0], [run[1], y], [run[0], y]], float) * cell)
        for run in runs:
            open_runs.setdefault(run, y)
    return out


def _unsure(gray: np.ndarray, ink: np.ndarray, sure: list[np.ndarray], doubtful: list[np.ndarray],
            height: float) -> list[np.ndarray]:
    """Rectangles over everything that may be a word without a trusted box: doubtful boxes, and ink the size of text
    outside the trusted boxes (its whole extent: the white between the strokes belongs to a word too). They never
    overlap a trusted box."""
    h, w = gray.shape
    known = np.zeros((h, w), np.uint8)
    for p in sure:
        cv2.fillPoly(known, [np.round(p).astype(np.int32)], 1)
    loose = cv2.morphologyEx(ink * (1 - known), cv2.MORPH_CLOSE, np.ones((1, max(3, round(0.5 * height))), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(loose, connectivity=8)
    tall, wide = stats[:, cv2.CC_STAT_HEIGHT], stats[:, cv2.CC_STAT_WIDTH]
    inked = _sums(labels[ink > 0], n)
    dash = (wide >= 0.4 * height) & ((wide <= 3 * height) | (inked < DOTTED * stats[:, cv2.CC_STAT_AREA]))
    big = (tall >= 0.35 * height) & (wide >= 0.2 * height) | dash
    big[0] = False
    area = big[labels].astype(np.uint8)
    side = max(3, round(0.5 * height))
    area = cv2.morphologyEx(area, cv2.MORPH_CLOSE, np.ones((side, side), np.uint8))  # drawings, letters over two lines
    pad = round(INK_MARGIN * height)
    for x, y, bw, bh, _ in stats[big & (tall <= TALL * height)]:
        area[max(0, y - pad):y + bh + pad, max(0, x - pad):x + bw + pad] = 1
    # thin strokes and dots above each other: a danda, "!" or ":" without a box is print too
    thin = cv2.morphologyEx(loose * (1 - big[labels].astype(np.uint8)), cv2.MORPH_CLOSE, np.ones((side, 1), np.uint8))
    for x, y, bw, bh, _ in cv2.connectedComponentsWithStats(thin, connectivity=8)[2][1:]:
        if MARK_HEIGHT[0] * height <= bh <= MARK_HEIGHT[1] * height:
            area[max(0, y - pad):y + bh + pad, max(0, x - pad):x + bw + pad] = 1
    for p in doubtful:
        cv2.fillPoly(area, [np.round(p).astype(np.int32)], 1)
    cell = max(2, round(height / 6))
    size = (w // cell, h // cell)
    if not all(size):
        return []

    def cells(m: np.ndarray) -> np.ndarray:
        part = m[:size[1] * cell, :size[0] * cell]
        return part.reshape(size[1], cell, size[0], cell).any(axis=(1, 3))

    return _rectangles(cells(area) & ~cells(known), cell)


def _marks_joined(texts: Sequence[str], marks: Sequence[bool], boxes: Sequence[np.ndarray],
                  gaps: Sequence[float]) -> list[tuple[str | None, np.ndarray]]:
    """The cut pieces of a box, with a mark ("?", "।") joined again to the word it is printed close to."""
    out: list[tuple[str | None, np.ndarray]] = [(texts[0], boxes[0])]
    for k, gap in enumerate(gaps, 1):
        if gap < MAX_JOIN_GAP and (marks[k] or marks[k - 1]):
            out[-1] = (None, _joined([out[-1][1], boxes[k]]))
        else:
            out.append((texts[k], boxes[k]))
    return out


def word_regions(gray: np.ndarray, lines: Sequence[Sequence[tuple[str, np.ndarray]]], ref: Sequence[str],
                 language: str | None = None) -> PageBoxes:
    """Trusted word boxes and ``ignore`` regions of one page.

    ``lines``: the read words, (text, polygon on the page), line by line in reading order. ``ref``: the transcribed
    words in reading order."""
    words = [(t, order_clockwise(np.asarray(p, float)), n) for n, ln in enumerate(lines) for t, p in ln]
    groups = align_groups(ref, [t for t, _, _ in words])
    if not groups:
        return PageBoxes([], "too_few_anchors")
    heights = [_frame(p)[4] for _, p, _ in words]
    height = float(np.median(heights))
    ink = _ink(gray, height)
    centres = [p.mean(axis=0) for _, p, _ in words]
    two_lines = {j for j, (_, p, _) in enumerate(words) if heights[j] > TALL * height and any(
        k != j and cv2.pointPolygonTest(p.astype(np.float32), (float(c[0]), float(c[1])), False) >= 0
        for k, c in enumerate(centres))}
    stats: Counter[str] = Counter()
    sure: list[tuple[str | None, np.ndarray]] = []
    used: set[int] = set()

    def take(kind: str, js: Sequence[int], boxes: list[tuple[str | None, np.ndarray]], n_ref: int) -> None:
        stats[kind] += n_ref
        used.update(js)
        sure.extend(boxes)

    for i1, i2, j1, j2 in groups:
        js, texts = range(j1, j2), list(ref[i1:i2])
        polys = [words[j][1] for j in js]
        if two_lines & set(js):
            stats["two_lines"] += i2 - i1
        elif i2 - i1 == j2 - j1 == 1:
            # a mark missing at the edge may lie outside the box, or have been read into it from a neighbour
            if edge_marks(texts[0]) == edge_marks(words[j1][0]):
                # a danda set apart in print is a box of its own; the pipeline joins it to the word later
                tokens = _word_and_dandas(texts[0])
                parts = _cut(ink, polys[0], tokens, MAX_JOIN_GAP) if len(tokens) > 1 else None
                take("kept", js, list(zip(tokens, parts[0], strict=True)) if parts else [(texts[0], polys[0])], 1)
            else:
                stats["edge_mark"] += 1
        elif j2 - j1 > 1 and not all(any(c.isalnum() for c in words[j][0]) for j in js):
            # only a mark stands apart ("word ?"): print and typists differ, so the detector's boxes stay as they are,
            # but a mark far from the word is dirt or belongs elsewhere
            near = [j for j in js if any(c.isalnum() for c in words[j][0])
                    or any(_gap(words[j][1], words[k][1], height) <= MAX_MARK_GAP * height for k in js if k != j)]
            take("mark_apart", near, [(None, words[j][1]) for j in near], i2 - i1)
        elif not _regroup_ok(texts, [words[j][0].replace(" ", "") for j in js]):
            stats["doubtful_regroup"] += i2 - i1
        elif j2 - j1 > 1:
            gaps = [_gap(a, b, height) for a, b in zip(polys, polys[1:], strict=False)]
            if words[j1][2] != words[j2 - 1][2] and np.inf in gaps:  # broken at the end of a line: two boxes
                pieces = [[polys[0]]]
                for gap, p in zip(gaps, polys[1:], strict=True):
                    if gap <= MAX_JOIN_GAP * height:
                        pieces[-1].append(p)  # cut once more on the same line
                    else:
                        pieces.append([p])
                take("broken_at_line_end", js, [(None, _joined(p)) for p in pieces], 1)
            elif max(gaps) <= MAX_JOIN_GAP * height:
                take("joined", js, [(texts[0], _joined(polys))], 1)
            else:
                stats["wide_gap"] += 1
        else:
            parts = _cut(ink, polys[0], texts)
            marks = [not any(c.isalnum() for c in t) for t in texts]
            if parts is not None:
                take("cut", js, _marks_joined(texts, marks, *parts), i2 - i1)
            elif len(texts) - sum(marks) <= 1:  # a word and the marks beside it, set close
                take("mark_apart", js, [(None, polys[0])], i2 - i1)
            else:
                stats["no_gap"] += i2 - i1
    labelled = sum(stats[k] for k in ("kept", "joined", "cut", "mark_apart", "broken_at_line_end"))
    stats["ref_words"] = len(ref)
    if labelled < MIN_LABELLED * len(ref):
        return PageBoxes([], "too_few_labelled", stats)
    h, w = gray.shape

    def region(poly: np.ndarray, **kw: object) -> Region:
        pts = np.clip(poly, 0, [w, h])
        return Region.model_validate({"polygon": [(round(float(x), 2), round(float(y), 2)) for x, y in pts],
                                      "level": "word", **kw})

    fit = _InkFit(gray, ink, height, [p for _, p, _ in words])
    # a box whose text is not certain must at least look like one word
    wide = [t is None and any(b - a >= MAX_JOIN_GAP * height for a, b in _gaps(ink, p)) for t, p in sure]
    stats["wide_gap_inside"] = sum(wide)
    unsure = [p for (_, p), w in zip(sure, wide, strict=True) if w]
    sure = [(t, fit(p)) for (t, p), w in zip(sure, wide, strict=True) if not w]
    doubtful = unsure + [p for j, (_, p, _) in enumerate(words) if j not in used]
    ignore = _unsure(gray, ink, [p for _, p in sure], doubtful, height)
    stats["boxes"], stats["ignore"] = len(sure), len(ignore)
    return PageBoxes([*(region(p, text=t, language=language) for t, p in sure),
                      *(region(p, ignore=True) for p in ignore)], None, stats)


def page_regions(page: Page, gray: np.ndarray, transcription: Sequence[str], language: str | None = None) -> PageBoxes:
    """``word_regions`` for a pipeline result: ``page`` read from ``gray``, ``transcription`` its lines of text."""
    if page.error is not None:
        return PageBoxes([], "page_error")
    if round(page.rotation_applied / 90) % 4:
        return PageBoxes([], "page_turned")
    lines = [[(w.text, np.asarray(w.polygon, float)) for w in ln.words]
             for b in page.blocks for ln in b.lines if not ln.rotation]
    return word_regions(gray, lines, normalize(" ".join(transcription)).split(), language)
