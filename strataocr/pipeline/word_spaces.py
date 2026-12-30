"""Spaces the detector missed or invented between the words of a line (ADR-0045, rule 14).

The detector sometimes puts two words into one box ("ofthe") or cuts one word in two. Neither the white on the page nor
the word counts can settle that alone: old type has gaps inside words, and many words can be cut into two others. So
both are added up. ``evidence`` is how much likelier the letters are as one word than as two (a log ratio,
``WordLanguageModel.join_gain``) less ``GAP_WEIGHT`` for every word height of white between them.

Lines in ``CUT_SCRIPTS`` only get words joined: their letters stand so far apart that white inside a word says little.
The others only get words split: there hardly any word is cut in two. Rules only, no model.
"""

from __future__ import annotations

import unicodedata
from collections.abc import Callable, Sequence

import numpy as np

from strataocr.core.unicode import is_normalized
from strataocr.pipeline.cleanup import CUT_SCRIPTS
from strataocr.pipeline.reading_order import Box

# Chosen on 200 REAL held-out training pages (validation split of round 3); flat around them (weight 10-30, splits 2-6,
# joins 0-1.5). Lengths are multiples of the line's median word height.
GAP_WEIGHT = 20.0
MAX_GAP = 0.5  # wider white counts as this much
JOIN_MARGIN = 1.0  # two words become one when the evidence for one word is above this
MIN_GAP = 0.12  # white inside a box that is looked at
PAPER = 0.02  # share of the rows of a column that may hold ink in white space
REACH = 1.3  # letters between the white and where the letters say the space is, or
REACH_SHARE = 0.12  # this share of a long word

JoinGain = Callable[[str, str], float | None]


def _white(ink: np.ndarray, box: Box) -> tuple[float, float, list[tuple[float, float]]]:
    """(left end of the ink, right end, white runs between them) of a word box, in page pixels."""
    x0, x1 = max(0, int(round(box.x0))), min(ink.shape[1], int(round(box.x1)))
    rows = ink[max(0, int(round(box.y0))):max(0, int(round(box.y1))), x0:max(x0, x1)]
    if not rows.size:
        return box.x0, box.x1, []
    dark = np.flatnonzero(np.count_nonzero(rows, axis=0) > PAPER * rows.shape[0])
    if not dark.size:
        return box.x0, box.x1, []
    runs = [(float(x0 + a + 1), float(x0 + b)) for a, b in zip(dark, dark[1:], strict=False) if b - a > 1]
    return float(x0 + dark[0]), float(x0 + dark[-1] + 1), runs


def _width(char: str) -> float:
    """Rough width of a printed character, in letters."""
    kind = unicodedata.category(char)
    if kind in ("Mn", "Cf"):
        return 0.0
    if kind == "Mc" or char in "iljtfrI":
        return 0.55
    if kind[0] != "L":
        return 0.45
    return 1.5 if char in "mwMW" else 1.0


def _places(text: str) -> list[int]:
    """Where ``text`` can be cut: not before a sign or joiner, nor after a joiner or virama."""
    return [i for i in range(1, len(text))
            if unicodedata.category(text[i])[0] != "M" and unicodedata.category(text[i]) != "Cf"
            and unicodedata.category(text[i - 1]) != "Cf" and unicodedata.combining(text[i - 1]) != 9]


def _cut(text: str, share: float, join_gain: JoinGain) -> tuple[float, int] | None:
    """(evidence of the letters for one word, place) of the likeliest space near ``share`` of the width of ``text``, or
    None when that is beside a mark or digit."""
    ends = np.cumsum([0.0, *(_width(c) for c in text)])
    total = float(ends[-1])
    best: tuple[float, float, int, bool] | None = None
    for i in _places(text):
        away = abs(float(ends[i]) - share * total)
        if away > max(REACH, REACH_SHARE * total):
            continue
        gain = join_gain(text[:i], text[i:])
        found = (gain or 0.0, away, i, gain is not None)
        if best is None or found[:2] < best[:2]:
            best = found
    return (best[0], best[2]) if best is not None and best[3] else None


def missed_spaces(ink: np.ndarray, boxes: Sequence[Box], texts: Sequence[str], line_script: str | None,
                  join_gain: JoinGain, min_gain: float) -> dict[int, list[tuple[int, float, float]]]:
    """Words of a line (upright frame) that are several words in one box: {index: [(place in the text, left end of the
    white, right end)]}. ``ink``: ``danda_strokes.ink_mask``; ``min_gain``: evidence needed for a space."""
    if line_script is None or line_script in CUT_SCRIPTS or not boxes:
        return {}
    tall = float(np.median([b.h for b in boxes])) or 1.0
    out: dict[int, list[tuple[int, float, float]]] = {}
    for n, (box, text) in enumerate(zip(boxes, texts, strict=True)):
        if len(text) < 2:
            continue
        left, right, runs = _white(ink, box)
        cuts: dict[int, tuple[int, float, float]] = {}
        for a, b in runs:
            gap = (b - a) / tall
            found = _cut(text, ((a + b) / 2 - left) / (right - left), join_gain) if gap >= MIN_GAP else None
            if found is not None and found[0] - GAP_WEIGHT * min(gap, MAX_GAP) < -min_gain:
                known = cuts.get(found[1])
                if known is None or b - a > known[2] - known[1]:
                    cuts[found[1]] = (found[1], a, b)
        places = sorted(cuts.values())
        # the places come in the order of the white runs, or the reading does not fit the ink
        if places and all(p[2] <= q[1] for p, q in zip(places, places[1:], strict=False)):
            out[n] = places
    return out


def false_spaces(ink: np.ndarray, boxes: Sequence[Box], texts: Sequence[str], line_script: str | None,
                 join_gain: JoinGain) -> list[int]:
    """Indexes of words of a line in ``CUT_SCRIPTS`` to be joined to the word before them."""
    if line_script not in CUT_SCRIPTS or len(boxes) < 2:
        return []
    tall = float(np.median([b.h for b in boxes])) or 1.0
    ends = [_white(ink, b)[:2] for b in boxes]
    out: list[int] = []
    before = texts[0]
    for n in range(1, len(texts)):
        gain = join_gain(before, texts[n])
        gap = max(0.0, ends[n][0] - ends[n - 1][1]) / tall
        if gain is not None and gain - GAP_WEIGHT * gap > JOIN_MARGIN and is_normalized(before + texts[n]):
            out.append(n)
            before += texts[n]
        else:
            before = texts[n]
    return out
