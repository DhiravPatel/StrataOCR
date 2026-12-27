"""Vertical text: words printed sideways on an upright page (ADR-0035, spec v2 REQ-OCR-010).

A word box much taller than wide is either a thin upright glyph ("I", a danda, a digit) or a word turned by 90 degrees.
Such boxes are read three ways: as they stand, and turned each way. A turned reading wins only if it scores higher and
has enough letters or digits. Neighbouring vertical words form one line with one shared direction.

``turn`` is the clockwise rotation that makes the text horizontal: 90 for text running up the page, 270 for text
running down.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from strataocr.pipeline.reading_order import Box

TURNS = (90, 270)
MIN_CHARS = 3  # a turned reading needs this many letters or digits: thin glyphs and rules turn into "-" or "l"


@dataclass
class VerticalLine:
    indices: list[int]  # word boxes in reading order
    turn: int


@dataclass
class VerticalResult:
    lines: list[VerticalLine] = field(default_factory=list)
    readings: dict[int, tuple[np.ndarray, object]] = field(default_factory=dict)  # box index -> (crop, reading)


def _chars(text: str) -> int:
    return sum(ch.isalnum() for ch in text)


def _stacked(a: Box, b: Box, min_overlap: float = 0.6, max_gap: float = 1.0) -> bool:
    """``a`` and ``b`` lie on one vertical text line: the same x range, and a word space apart."""
    wa, wb = a.x1 - a.x0, b.x1 - b.x0
    overlap = min(a.x1, b.x1) - max(a.x0, b.x0)
    gap = max(a.y0, b.y0) - min(a.y1, b.y1)
    return overlap >= min_overlap * max(wa, wb) and gap <= max_gap * max(wa, wb)


def _chains(indices: list[int], boxes: list[Box]) -> list[list[int]]:
    left, out = sorted(indices, key=lambda i: (boxes[i].y0, boxes[i].x0)), []
    while left:
        chain, grew = [left.pop(0)], True
        while grew:
            # a wide gap: a short word of the phrase, too short to be a seed, may lie between two seeds
            near = [i for i in left if any(_stacked(boxes[i], boxes[j], max_gap=3.0) for j in chain)]
            grew = bool(near)
            chain += near
            left = [i for i in left if i not in near]
        out.append(chain)
    return out


def tall_boxes(boxes: list[Box], min_aspect: float) -> list[int]:
    """The boxes that may hold a word printed sideways."""
    return [i for i, b in enumerate(boxes) if b.h >= min_aspect * max(1e-6, b.x1 - b.x0)]


def find_vertical(boxes: list[Box], upright: list, min_aspect: float,
                  read: Callable[[list[tuple[int, int]]], list[tuple[np.ndarray, object]]]) -> VerticalResult:
    """``upright``: the normal reading of every box (``.text``, ``.score``). ``read`` takes (box index, turn) pairs and
    returns (crop, reading) for each."""
    tall = tall_boxes(boxes, min_aspect)
    result = VerticalResult()
    if not tall:
        return result
    keys = [(i, t) for i in tall for t in TURNS]
    turned = dict(zip(keys, read(keys), strict=True))

    def wins(i: int, t: int, min_chars: int) -> bool:
        r = turned[(i, t)][1]
        return _chars(r.text) >= min_chars and (r.score > upright[i].score or not upright[i].text.strip())  # type: ignore[attr-defined]

    seeds = [i for i in tall if any(wins(i, t, MIN_CHARS) for t in TURNS)]
    for chain in _chains(seeds, boxes):
        def weight(t: int, chain: list[int] = chain) -> float:
            return sum(turned[(i, t)][1].score * boxes[i].h for i in chain)  # type: ignore[attr-defined]

        turn = max(TURNS, key=weight)  # ties: 90, text running up
        members = [i for i in chain if wins(i, turn, MIN_CHARS)]
        if not members:
            continue
        # Short words of the same phrase ("of") are not tall enough to be tried on their own.
        taken = {i for ln in result.lines for i in ln.indices}
        while True:
            near = [i for i in range(len(boxes)) if i not in members and i not in taken
                    and any(_stacked(boxes[i], boxes[j]) for j in members)]
            fresh = [(i, turn) for i in near if (i, turn) not in turned]
            if fresh:
                turned.update(zip(fresh, read(fresh), strict=True))
            add = [i for i in near if wins(i, turn, 1)]
            if not add:
                break
            members += add
        members.sort(key=lambda i: (boxes[i].y0 + boxes[i].y1) * (-1 if turn == 90 else 1))
        result.lines.append(VerticalLine(members, turn))
        result.readings.update({i: turned[(i, turn)] for i in members})
    return result
