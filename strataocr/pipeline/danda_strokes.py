"""Dandas the detector left out (ADR-0045): a lone vertical stroke printed after the last letter of a word.

Old books print the danda apart from the word. The detector often leaves such a thin stroke out of every word box, so
the recognizer never sees it. This looks at the ink just right of a word in a Devanagari, Bengali or Gurmukhi line.
Rules only, no model. A stroke counts as a danda when it is about as tall as the text, thin and solid, ends inside the
line, stands clear of the word and has nothing else between it and the next word. Table rules, margins and page borders
run past the line, or go on above or below it when their print is broken, so they do not count. Neither does an
exclamation mark: its dot lies straight below the stem, or its stem thins out above the dot.
"""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np

from strataocr.pipeline.cleanup import DANDA_SCRIPTS, ends_in_letter
from strataocr.pipeline.reading_order import Box

DANDA, DOUBLE_DANDA = "।", "॥"
# All lengths are multiples of the page's median word height unless noted. Values are those of the first prototype on
# the REAL validation split, not a grid search; WAIST and RULE_GAP were set on the same split.
REACH = 1.3  # how far right of the word the stroke may stand
MARGIN = 0.15  # space above and below the word box (x its height) that a danda must not run into
MIN_HEIGHT, MAX_HEIGHT = 0.45, 1.25
MAX_WIDTH = 0.32  # x the stroke's height
MIN_FILL = 0.5  # ink share of the stroke's box
MIN_CLEAR = 0.1  # white between the word's ink and the stroke
SPECK = 0.02  # ink area (x height squared) that is ignored right of the stroke
PAIR_GAP = 0.5  # widest white between the two strokes of a double danda
PAIR_LEVEL = 0.75  # height share (of the taller one) that the two strokes have in common
WAIST = 0.55  # narrowest row in the lower half (x the usual row width) of a danda; "!" thins out above its dot
RULE_GAP = 0.4  # a stroke with more ink straight above or below it within this distance is a piece of a broken rule


def ink_mask(gray: np.ndarray, med_h: float) -> np.ndarray:
    """Ink = 255: darker than the mean of a neighbourhood two word heights wide, so stains and shadows stay paper."""
    block = max(3, 2 * int(med_h) + 1)
    return cv2.adaptiveThreshold(cv2.GaussianBlur(gray, (3, 3), 0), 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                 cv2.THRESH_BINARY_INV, block, 15)


def _bar(part: tuple[int, ...], med_h: float) -> bool:
    _, _, w, h, area = part
    return MIN_HEIGHT * med_h <= h <= MAX_HEIGHT * med_h and w <= MAX_WIDTH * h and area >= MIN_FILL * w * h


def _pair(a: tuple[int, ...], b: tuple[int, ...], med_h: float) -> bool:
    """Two bars side by side as in a double danda: close together, level and equally tall."""
    return (0 < b[0] - (a[0] + a[2]) <= PAIR_GAP * med_h
            and min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]) >= PAIR_LEVEL * max(a[3], b[3]))


def _stroke(ink: np.ndarray, word: Box, right: float, med_h: float) -> tuple[str, Box] | None:
    """The danda or double danda between ``word`` and ``right`` with its box in page pixels, or None."""
    h, w = ink.shape[:2]
    x0, x1 = max(0, int(word.x0 + 0.6 * (word.x1 - word.x0))), min(w, int(right))
    y0, y1 = max(0, int(word.y0 - MARGIN * word.h)), min(h, int(word.y1 + MARGIN * word.h))
    if x1 <= x0 or y1 <= y0:
        return None
    n, _, stats, _ = cv2.connectedComponentsWithStats(ink[y0:y1, x0:x1], connectivity=8)
    parts = sorted(tuple(int(v) for v in stats[i]) for i in range(1, n) if stats[i][4] > SPECK * med_h * med_h)

    def outside(p: tuple[int, ...]) -> bool:
        return x0 + p[0] + p[2] / 2 > word.x1  # inside the word box the recognizer saw it

    # nothing else may start right of the stroke
    if not parts or not _bar(parts[-1], med_h) or not outside(parts[-1]):
        return None
    bars = [parts.pop()]
    if parts and _bar(parts[-1], med_h) and outside(parts[-1]) and _pair(parts[-1], bars[0], med_h):
        bars.insert(0, parts.pop())
    if parts and bars[0][0] - max(p[0] + p[2] for p in parts) <= MIN_CLEAR * med_h:
        return None  # part of a letter
    gap = int(np.ceil(RULE_GAP * med_h))
    for x, y, sw, sh, _ in bars:
        if y == 0 or y + sh == y1 - y0 or x + sw == x1 - x0:
            return None  # runs past the line, or into the next word
        column = slice(x0 + x, x0 + x + sw)
        if ink[max(0, y0 + y - gap):y0 + y, column].any() or ink[y0 + y + sh:y0 + y + sh + gap, column].any():
            return None
        rows = np.count_nonzero(ink[y0 + y:y0 + y + sh, column], axis=1)
        if rows[sh // 2:int(0.9 * sh)].min(initial=sw) < WAIST * float(np.percentile(rows, 90)):
            return None  # an exclamation mark whose dot runs into its stem
    box = Box(float(x0 + min(b[0] for b in bars)), float(y0 + min(b[1] for b in bars)),
              float(x0 + max(b[0] + b[2] for b in bars)), float(y0 + max(b[1] + b[3] for b in bars)))
    return (DANDA if len(bars) == 1 else DOUBLE_DANDA), box


def find_dandas(ink: np.ndarray, boxes: Sequence[Box], texts: Sequence[str], line_script: str | None,
                med_h: float) -> list[tuple[int, str, Box]]:
    """Words of one line (upright frame, left to right) that a danda follows: (index in the line, danda or double
    danda, box of the stroke). Only after a word ending in a letter or vowel sign, in a line of a danda script."""
    if line_script not in DANDA_SCRIPTS or med_h <= 0:
        return []
    out = []
    for n, (box, text) in enumerate(zip(boxes, texts, strict=True)):
        if not ends_in_letter(text):
            continue
        right = min([box.x1 + REACH * med_h, *(b.x0 for b in boxes[n + 1:n + 2])])
        found = _stroke(ink, box, right, med_h)
        if found is not None:
            out.append((n, *found))
    return out
