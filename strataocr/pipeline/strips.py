"""Strips: neighbouring words of a line, read as one image and cut back into words (ADR-0051).

A word box can cut off a letter, and its crop shows nothing of the words beside it. So the main recognizer also
reads a few neighbouring words as one image. Its log-probabilities over time are cut at the gaps between the words, and
each word's piece counts as the reading of one more recognizer (``extra_rows`` of ``Recognizer.recognize``).

Consecutive strips overlap, and a word takes its piece from the strip that shows a neighbour on both of its sides. A
recognizer time step covers a fixed number of pixels, so a place on the page is a time step. The cut goes where the
recognizer saw a space, if it saw one near the gap.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import cv2
import numpy as np
import torch

from strataocr.pipeline.reading_order import Box, group_lines

# As measured (ADR-0051), not tuned. Lengths in word heights are multiples of the line's median word height.
BATCH = 8  # strips read at once: they are up to 1024 pixels wide, and a batch has at least this many rows (ADR-0046)
WIDEST_GAP = 2.0  # word heights: a strip ends before a wider gap
OVERLAP = 2  # words a strip shares with the one before it
PAD = 0.15  # margin on every side, x the height of the strip's words
STEEPEST = 5.0  # degrees: lines with a steeper slope are cut level, their boxes are not to be trusted
NEAR = 2  # time steps around the gap in which the space is looked for
SURE = 0.5  # a space at least this likely is where the words are cut
NO_SPACE = -30.0  # log-probability of a space before the first and after the last letter of a word

WordRows = list[torch.Tensor | None]  # per word: (time, tokens) log-probabilities on the CPU, None for a word without


@dataclass(frozen=True)
class Strip:
    """Words side by side. Places are in pixels along the line (unit vector ``along``) and across it."""

    words: tuple[int, ...]  # numbers of the word boxes, left to right
    sides: tuple[int, ...]  # of each word: on how many sides it has a neighbour here, or none in the whole run
    spans: tuple[tuple[float, float], ...]  # start and end of each word along the line
    along: tuple[float, float]
    left: float
    right: float
    top: float
    bottom: float


def plan_strips(polygons: Sequence[np.ndarray], most: int, widest: float, skip: Iterable[int] = ()) -> list[Strip]:
    """The strips of a page: up to ``most`` words each and, with their margins, at most ``widest`` times as wide as
    high. ``skip``: words that end a strip and are in none. Words that stand alone are in no strip."""
    boxes, left_out = [Box.of(p) for p in polygons], set(skip)
    out: list[Strip] = []
    for line in group_lines(boxes):
        high = float(np.median([boxes[i].h for i in line.word_indices])) or 1.0
        run: list[int] = []
        for i in line.word_indices:
            if run and (i in left_out or boxes[i].x0 - boxes[run[-1]].x1 > WIDEST_GAP * high):
                out += _strips_of(run, polygons, high, most, widest)
                run = []
            if i not in left_out:
                run.append(i)
        out += _strips_of(run, polygons, high, most, widest)
    return out


def _strips_of(run: list[int], polygons: Sequence[np.ndarray], high: float, most: int, widest: float) -> list[Strip]:
    """``run``: words of one line without a wide gap between them."""
    if len(run) < 2:
        return []
    slope = np.radians(_slope([polygons[i] for i in run], high))
    along = np.array([np.cos(slope), np.sin(slope)])
    points = [np.asarray(polygons[i], float) for i in run]
    x, y = [p @ along for p in points], [p @ np.array([-along[1], along[0]]) for p in points]
    x0, x1, y0, y1 = (np.array([f(v) for v in vs]) for vs, f in ((x, np.min), (x, np.max), (y, np.min), (y, np.max)))

    def strip(start: int, end: int) -> Strip:
        pad = PAD * max(1.0, float(y1[start:end].max() - y0[start:end].min()))
        return Strip(
            words=tuple(run[start:end]),
            sides=tuple((k > start or k == 0) + (k + 1 < end or k + 1 == len(run)) for k in range(start, end)),
            spans=tuple((float(x0[k]), float(x1[k])) for k in range(start, end)),
            along=(float(along[0]), float(along[1])),
            left=float(x0[start:end].min()) - pad, right=float(x1[start:end].max()) + pad,
            top=float(y0[start:end].min()) - pad, bottom=float(y1[start:end].max()) + pad)

    def fits(s: Strip) -> bool:
        return s.right - s.left <= widest * (s.bottom - s.top)

    out, start = [], 0
    while start + 1 < len(run):
        end = start + 2
        while end < min(start + most, len(run)) and fits(strip(start, end + 1)):
            end += 1
        if fits(strip(start, end)):
            out.append(strip(start, end))
        if end == len(run):
            break
        start = max(start + 1, end - OVERLAP)
    return out


def _slope(polygons: Sequence[np.ndarray], high: float) -> float:
    """Slope in degrees of the line these words stand on, by the angles of their boxes. The box of a short word can lean
    either way, so a line without any long word counts as level."""
    sides = np.array([_level_side(p) for p in polygons])
    angles, lengths = sides[np.argsort(sides[:, 0])].T
    if lengths.max() <= 2 * high:
        return 0.0
    middle = float(angles[np.searchsorted(np.cumsum(lengths), lengths.sum() / 2)])
    return middle if abs(middle) <= STEEPEST else 0.0


def _level_side(polygon: np.ndarray) -> tuple[float, float]:
    """Angle in degrees and length of the box side closest to the page's horizontal."""
    _, (w, h), turn = cv2.minAreaRect(np.asarray(polygon, np.float32))
    a, b = (turn + 90) % 180 - 90, turn % 180 - 90  # of the sides w and h, from -90 to 90
    return (a, w) if abs(a) <= abs(b) else (b, h)


def crop_strip(gray: np.ndarray, strip: Strip) -> np.ndarray:
    along = np.array(strip.along)
    across = np.array([-along[1], along[0]])
    w, h = max(4, round(strip.right - strip.left)), max(4, round(strip.bottom - strip.top))
    corners = [(strip.left, strip.top), (strip.right, strip.top), (strip.right, strip.bottom),
               (strip.left, strip.bottom)]
    page = np.array([x * along + y * across for x, y in corners], np.float32)
    m = cv2.getPerspectiveTransform(page, np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32))
    return cv2.warpPerspective(gray, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def word_rows(strips: Sequence[Strip], rows: Iterable[tuple[int, torch.Tensor]], count: int, blank: int,
              space: int) -> WordRows:
    """The piece of the best strip for each of ``count`` words, None for a word in no strip. ``rows``: numbers of the
    strips, in any order, with their (time, tokens) log-probabilities on the CPU."""
    best: dict[int, tuple[tuple[int, int], torch.Tensor]] = {}
    for n, row in rows:
        cuts = _cuts(strips[n], row[:, space])
        for word, sides, start, end in zip(strips[n].words, strips[n].sides, cuts, cuts[1:], strict=False):
            rank = (sides, -n)  # of equally good strips the first one
            if end - start >= 2 and (word not in best or rank > best[word][0]):
                best[word] = rank, _alone(row[start:end], blank, space)
    return [best[i][1] if i in best else None for i in range(count)]


def _cuts(strip: Strip, space: torch.Tensor) -> list[int]:
    """The time steps at which the words of a strip start, and its end. ``space``: log-probability of a space."""
    steps = len(space)

    def step(x: float) -> float:
        return (x - strip.left) / (strip.right - strip.left) * steps

    chance, cuts = space.exp().numpy(), [0]
    for (_, end), (start, _) in zip(strip.spans, strip.spans[1:], strict=False):
        a, b = step(end), step(start)
        lo, hi = max(0, int(min(a, b) - NEAR)), min(steps, int(max(a, b) + NEAR + 1))
        cut = lo + int(np.argmax(chance[lo:hi])) if hi > lo else 0
        if hi <= lo or chance[cut] <= SURE:
            cut = round((a + b) / 2)
        cuts.append(min(max(cut, cuts[-1] + 1), steps - 1))
    return [*cuts, steps]


def _alone(piece: torch.Tensor, blank: int, space: int) -> torch.Tensor:
    """A word's piece as if the word had been read alone: the spaces around it are blanks. A space between its letters
    stays, for a box that holds two words."""
    best = piece.argmax(dim=1)
    letters = torch.nonzero((best != blank) & (best != space)).flatten()
    around = torch.ones(len(piece), dtype=torch.bool)
    if len(letters):
        around[int(letters[0]):int(letters[-1]) + 1] = False
    out = piece.clone()
    out[around, blank] = torch.logaddexp(out[around, blank], out[around, space])
    out[around, space] = NO_SPACE
    return out
