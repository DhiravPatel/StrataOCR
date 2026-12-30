"""Punctuation printed beside a word but outside every word box (ADR-0045).

The detector leaves many small marks out: a comma, a full stop, a quote, a colon or a dash that stands a little apart
from its word. The recognizer then never sees them. This looks for ink beside the words of a line that is as small as a
mark and in no word box. The recognizers read the word again with that ink in its crop, and only say which marks were
added to the word (``added_marks``): its letters stay as they were read. Rules only, no model.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np
import torch

from strataocr.detection.geometry import order_clockwise
from strataocr.pipeline.reading_order import Box
from strataocr.recognition.language_model import reading_log_probs
from strataocr.recognition.tokenizer import Tokenizer

# All lengths are multiples of the page's median word height.
REACH = 1.3  # how far from the word a mark may stand
MAX_WIDTH, MAX_HEIGHT = 1.4, 1.1  # of one piece of ink
MIN_AREA = 0.006  # ink (x height squared) below which it is a speck
OUTSIDE = 0.35  # share of its width a piece must have outside the word box: less was in the crop already
APART = 0.8  # widest white between two pieces of ink that are read together
ABOVE, BELOW = 0.3, 0.4  # how far it may stand out of the line
AFTER, BEFORE = ".,;:!?'\"’”‘“-–—।॥|)…*]", "'\"‘“’”(-–—।॥|:[*.,"  # the marks tried on either side of a word
MOST = 4  # marks added on one side: "..." and a quote
QUOTES = "'\"‘’“”"


@dataclass(frozen=True)
class LooseMark:
    word: int  # index in the line
    right: bool  # after the word, or before it
    box: Box  # around the ink


def ink_parts(ink: np.ndarray) -> np.ndarray:
    """(x0, y0, x1, y1, area) of every connected piece of ink on the page (``danda_strokes.ink_mask``)."""
    _, _, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    x, y, w, h, area = stats[1:].astype(np.float64).T
    return np.stack([x, y, x + w, y + h, area], axis=1)


def free_parts(parts: np.ndarray, boxes: Sequence[Box], med_h: float) -> np.ndarray:
    """The ``parts`` as small as a mark that no word box covers."""
    w, h = parts[:, 2] - parts[:, 0], parts[:, 3] - parts[:, 1]
    parts = parts[(w <= MAX_WIDTH * med_h) & (h <= MAX_HEIGHT * med_h) & (parts[:, 4] >= MIN_AREA * med_h * med_h)]
    free = np.ones(len(parts), dtype=bool)
    for b in boxes:
        width = np.maximum(parts[:, 2] - parts[:, 0], 1.0)
        outside = 1 - np.clip(np.minimum(parts[:, 2], b.x1) - np.maximum(parts[:, 0], b.x0), 0, None) / width
        cy = (parts[:, 1] + parts[:, 3]) / 2
        free &= (outside >= OUTSIDE) | (cy < b.y0) | (cy > b.y1)
    return parts[free]


def find_loose_marks(parts: np.ndarray, boxes: Sequence[Box], med_h: float) -> list[LooseMark]:
    """The ink beside the words of one line. ``parts``: ``free_parts`` of the page; ``boxes``: the line's words, left to
    right. Ink between two words goes to the nearer one."""
    if not len(parts) or med_h <= 0 or not boxes:
        return []
    top, bottom = min(b.y0 for b in boxes) - ABOVE * med_h, max(b.y1 for b in boxes) + BELOW * med_h
    left, end = min(b.x0 for b in boxes) - REACH * med_h, max(b.x1 for b in boxes) + REACH * med_h
    near = parts[(parts[:, 1] >= top) & (parts[:, 3] <= bottom) & (parts[:, 2] >= left) & (parts[:, 0] <= end)]
    sides: dict[tuple[int, bool], list[tuple[float, Box]]] = {}
    for x0, y0, x1, y1, _ in near.tolist():
        gaps = []
        for n, b in enumerate(boxes):
            if y0 < b.y0 - ABOVE * med_h or y1 > b.y1 + BELOW * med_h:
                continue
            right = (x0 + x1) / 2 > (b.x0 + b.x1) / 2
            gaps.append((x0 - b.x1 if right else b.x0 - x1, n, right))
        if gaps:
            gap, n, right = min(gaps)
            if gap <= REACH * med_h:
                sides.setdefault((n, right), []).append((gap, Box(x0, y0, x1, y1)))
    out = []
    for (n, right), pieces in sorted(sides.items()):
        pieces.sort(key=lambda p: p[0])
        gap, box = pieces[0]
        reach = gap + box.x1 - box.x0
        for gap, piece in pieces[1:]:
            if gap - reach > APART * med_h:  # something else
                break
            box = box.union(piece)
            reach = max(reach, gap + piece.x1 - piece.x0)
        out.append(LooseMark(n, right, box))
    return out


def only_once(marks: dict[int, tuple[Box, Box]]) -> list[int]:
    """The keys of the ``marks`` (box of the ink, box of its word) to keep: ink between two lines can be found beside a
    word of each, and belongs to the nearer one."""
    def far(n: int) -> float:
        a, b = marks[n]
        return float(np.hypot(max(a.x0 - b.x1, b.x0 - a.x1, 0), max(a.y0 - b.y1, b.y0 - a.y1, 0)))

    kept: list[int] = []
    for n in sorted(marks, key=far):
        a = marks[n][0]
        if not any(min(a.x1, b.x1) > max(a.x0, b.x0) and min(a.y1, b.y1) > max(a.y0, b.y0)
                   for b in (marks[k][0] for k in kept)):
            kept.append(n)
    return sorted(kept)


def with_mark(polygon: np.ndarray, mark: Box) -> np.ndarray:
    """The word's box made longer, and where needed higher, to hold ``mark``; its slope stays."""
    _, (w, h), turn = cv2.minAreaRect(np.asarray(polygon, np.float32))
    angle = np.radians(min((turn - 90, turn, turn + 90, turn - 180, turn + 180), key=abs))
    along = np.array([np.cos(angle), np.sin(angle)])
    across = np.array([-along[1], along[0]])
    corners = np.array([[mark.x0, mark.y0], [mark.x1, mark.y0], [mark.x1, mark.y1], [mark.x0, mark.y1]])
    pts = np.concatenate([np.asarray(polygon, float), corners])
    (u0, u1), (v0, v1) = ((float((pts @ a).min()), float((pts @ a).max())) for a in (along, across))
    return order_clockwise(np.array([u * along + v * across for u, v in ((u0, v0), (u1, v0), (u1, v1), (u0, v1))]))


def added_marks(rows: Sequence[torch.Tensor], text: str, right: bool, tok: Tokenizer, min_gain: float) -> str:
    """The marks the recognizers see beside ``text``: "" or up to ``MOST`` of them, in reading order. ``rows``: (time,
    tokens) log-probabilities of the crop with the mark, one per recognizer, on the CPU.

    Marks are added one at a time, before or after those added already, each time the one that makes the reading most
    likely, as long as it makes it likelier by ``min_gain`` (log of the ratio, mean over the recognizers)."""
    if tok.unknown_chars(text):
        return ""
    ids = tuple(tok.encode(text))
    marks = [tok.tokens.index(c) for c in (AFTER if right else BEFORE) if c in tok.tokens]
    out: tuple[int, ...] = ()
    while len(out) < MOST:
        longer = sorted({(*out[:n], k, *out[n:]) for n in range(len(out) + 1) for k in marks})
        before, *after = reading_log_probs(rows, [(*ids, *x) if right else (*x, *ids) for x in (out, *longer)],
                                           tok.blank_index)
        best = max(range(len(after)), key=after.__getitem__)
        if not np.isfinite(before) or after[best] - before < min_gain:
            break
        out = longer[best]
    return tok.decode(list(out))


def repeats_quote(before: str, marks: str) -> bool:
    """True for the opening quote at the start of a line that old books print again before every line of a long
    quotation: the text ``before``, from an earlier line on, starts with a quote too and does not close it. Running text
    has it once."""
    return (bool(marks) and all(c in QUOTES for c in marks) and before[:1] in tuple(QUOTES)
            and not any(w.rstrip(".,;:!?-–—।॥)")[-1:] in tuple(QUOTES) for w in before.lstrip(QUOTES).split()))
