"""Cut detector components that join words of two or more text lines (ADR-0045, rule 8).

Touching descenders, pen strokes and scan dirt can connect the shrunk regions of words on neighbouring lines. The box
around such a component covers several lines and is read as garbage or nothing. Components much taller than the page's
words are cut again: at higher probabilities, and by opening thin vertical necks.
"""

from __future__ import annotations

import cv2
import numpy as np

LEVELS = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95)
MIN_COMPONENTS = 8  # fewer words than this do not give a reliable word height


def _short_side(mask: np.ndarray) -> float:
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return float(min(cv2.minAreaRect(max(contours, key=len))[1]))


def _stacked(parts: list[tuple[int, int, int, int]]) -> bool:
    """True when some part lies wholly above another and they share at least a third of the narrower one's width."""
    for i, (ax, ay, aw, ah) in enumerate(parts):
        for bx, by, bw, bh in parts[i + 1:]:
            shared = min(ax + aw, bx + bw) - max(ax, bx)
            if (ay + ah <= by or by + bh <= ay) and 3 * shared >= min(aw, bw):
                return True
    return False


def split_tall_components(prob: np.ndarray, threshold: float = 0.3, tall: float = 2.0,
                          neck: float = 0.7) -> tuple[np.ndarray, int]:
    """``prob`` with the pixels between lines pushed down to ``threshold``, and how many components were cut.

    A component is a candidate when its short side is over ``tall`` x the page's word height (median over components
    wider than high, weighted by width). The lowest level at which every part is word-high wins, else the one that
    leaves the least area in tall parts. The cut is kept only when it puts at least two parts one above the other, so
    a large heading is never whittled down to size. ``neck`` x the word height is the widest bridge that is opened."""
    binary = (prob > threshold).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if count <= MIN_COMPONENTS:
        return prob, 0
    short: dict[int, float] = {}
    heights: list[float] = []
    for k in range(1, count):
        x, y, w, h, _ = (int(v) for v in stats[k])
        short[k] = _short_side((labels[y : y + h, x : x + w] == k).astype(np.uint8))
        if w >= 1.2 * h:
            heights += [short[k]] * w
    if not heights:
        return prob, 0
    word = float(np.median(heights))
    bridge = max(3, round(neck * word))
    kernel = np.ones((1, bridge), np.uint8)
    out = prob
    cuts = 0
    for k, side in short.items():
        if side <= tall * word:
            continue
        x, y, w, h, area = (int(v) for v in stats[k])
        inside = labels[y : y + h, x : x + w] == k
        local = prob[y : y + h, x : x + w]
        best: tuple[int, np.ndarray, list[tuple[int, int, int, int]]] | None = None
        for level in (v for v in LEVELS if v >= threshold):
            for opened in (False, True):
                piece = (inside & (local > level)).astype(np.uint8)
                if opened:
                    padded = cv2.copyMakeBorder(piece, 0, 0, bridge, bridge, cv2.BORDER_CONSTANT)
                    piece = cv2.morphologyEx(padded, cv2.MORPH_OPEN, kernel)[:, bridge:-bridge]
                n, parts, pstats, _ = cv2.connectedComponentsWithStats(piece, connectivity=4)
                keep: list[int] = []
                left = 0
                for q in range(1, n):
                    px, py, pw, ph, pa = (int(v) for v in pstats[q])
                    if ph < 0.4 * word or pa < 0.4 * word * bridge:
                        continue
                    keep.append(q)
                    if _short_side((parts[py : py + ph, px : px + pw] == q).astype(np.uint8)) > tall * word:
                        left += pa
                if keep and (best is None or left < 0.9 * best[0]):
                    best = (left, np.isin(parts, keep), [(int(a), int(b), int(c), int(d)) for a, b, c, d, _ in
                                                         (pstats[q] for q in keep)])
                if best is not None and best[0] == 0:
                    break
            if best is not None and best[0] == 0:
                break
        if best is None or best[0] > 0.6 * area or not _stacked(best[2]):
            continue
        if out is prob:
            out = prob.copy()
        view = out[y : y + h, x : x + w]
        view[inside & ~best[1]] = np.minimum(view[inside & ~best[1]], threshold)
        cuts += 1
    return out, cuts
