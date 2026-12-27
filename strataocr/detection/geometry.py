"""Geometry convention (ADR-0006) and shrink/unshrink rules shared by targets and postprocessing.

Convention: coordinates are pixels of the ORIGINAL page image, origin top-left, x right, y down.
Polygons are lists of (x, y) in clockwise order starting from the top-left-most vertex.

Shrink rule for a word rectangle with sides (w, h):
    D = min(w*h*(1 - r^2) / (2*(w + h)), f * min(w, h))
and the shrunk rectangle has sides (w - 2D, h - 2D). ``unshrink`` inverts this exactly by fixed-point
iteration, so postprocessing recovers the original extent without a heuristic unclip ratio.
"""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np


def order_clockwise(pts: np.ndarray) -> np.ndarray:
    """Order polygon vertices clockwise (image coordinates) starting with the top-left-most vertex."""
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    x, y = pts.T
    cx, cy = np.add.reduce(pts) / len(pts)
    order = np.argsort(np.arctan2(y - cy, x - cx))  # y down => increasing angle is clockwise
    start = int(np.argmin((x + y)[order]))
    return pts[np.concatenate((order[start:], order[:start]))]  # np.roll takes longer than all of the rest


def polygon_area(pts: np.ndarray) -> float:
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    x, y = pts[:, 0], pts[:, 1]
    return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def shrink_distance(w: float, h: float, ratio: float, max_frac: float) -> float:
    if w <= 0 or h <= 0:
        return 0.0
    return min(w * h * (1 - ratio**2) / (2 * (w + h)), max_frac * min(w, h))


def unshrink(ws: float, hs: float, ratio: float, max_frac: float, iters: int = 60) -> tuple[float, float]:
    """Given shrunk sides (ws, hs), recover the original (w, h) such that shrink(w, h) == (ws, hs)."""
    d = 0.0
    for _ in range(iters):
        last, d = d, shrink_distance(ws + 2 * d, hs + 2 * d, ratio, max_frac)
        if d == last:  # every further step would give the same
            break
    return ws + 2 * d, hs + 2 * d


def rect_of(poly: np.ndarray) -> tuple[tuple[float, float], tuple[float, float], float]:
    (cx, cy), (w, h), ang = cv2.minAreaRect(np.asarray(poly, dtype=np.float32).reshape(-1, 2))
    return (float(cx), float(cy)), (float(w), float(h)), float(ang)


def rect_points(rect) -> np.ndarray:
    return order_clockwise(cv2.boxPoints(rect))


def _ccw_hull(pts: np.ndarray) -> np.ndarray:
    """Convex hull, counter-clockwise in a y-up sense (positive signed area), float64, collinear points dropped."""
    p = np.unique(np.asarray(pts, dtype=np.float64).reshape(-1, 2), axis=0)  # sorted by x, then y
    if len(p) < 3:
        return p

    def cross(o, a, b) -> float:
        return float((a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]))

    lower: list = []
    for q in p:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], q) <= 0:
            lower.pop()
        lower.append(q)
    upper: list = []
    for q in p[::-1]:
        while len(upper) >= 2 and cross(upper[-2], upper[-1], q) <= 0:
            upper.pop()
        upper.append(q)
    return np.array(lower[:-1] + upper[:-1], dtype=np.float64)


def _clip_convex(subject: np.ndarray, clip: np.ndarray) -> np.ndarray:
    """Sutherland-Hodgman: ``subject`` clipped by the convex, positively oriented ``clip`` polygon."""
    out = subject
    for i in range(len(clip)):
        if len(out) == 0:
            break
        a, b = clip[i], clip[(i + 1) % len(clip)]
        ex, ey = b[0] - a[0], b[1] - a[1]
        side = ex * (out[:, 1] - a[1]) - ey * (out[:, 0] - a[0])  # >= 0: inside (left of a->b)
        nxt = []
        for j in range(len(out)):
            p, q = out[j], out[(j + 1) % len(out)]
            sp, sq = side[j], side[(j + 1) % len(out)]
            if sp >= 0:
                nxt.append(p)
            if (sp >= 0) != (sq >= 0):
                t = sp / (sp - sq)
                nxt.append(p + t * (q - p))
        out = np.array(nxt, dtype=np.float64).reshape(-1, 2)
    return out


def covered_share(poly: np.ndarray, regions: Sequence[np.ndarray]) -> float:
    """Share of a convex polygon's area that lies in ``regions`` (convex, not overlapping each other)."""
    hull = _ccw_hull(poly)
    if len(hull) < 3 or not regions:
        return 0.0
    parts = (_clip_convex(hull, r) for r in map(_ccw_hull, regions) if len(r) >= 3)
    return min(1.0, sum(polygon_area(p) for p in parts if len(p) >= 3) / polygon_area(hull))


def polygon_iou(a: np.ndarray, b: np.ndarray) -> float:
    """IoU of two convex polygons (word quads are convex), computed exactly in float64.

    Symmetric by construction. Replaces ``cv2.intersectConvexConvex``, which mis-reports polygons with
    near-duplicate vertices (property test: a unit square with a 6e-8 vertex gave IoU 1/3 one way, 0 the other).
    """
    pa, pb = _ccw_hull(a), _ccw_hull(b)
    if len(pa) < 3 or len(pb) < 3:
        return 0.0
    if (pa[:, 0].max() <= pb[:, 0].min() or pb[:, 0].max() <= pa[:, 0].min()
            or pa[:, 1].max() <= pb[:, 1].min() or pb[:, 1].max() <= pa[:, 1].min()):
        return 0.0  # disjoint bounding boxes: the common case in metric matching
    area_a, area_b = polygon_area(pa), polygon_area(pb)
    inter_poly = _clip_convex(pa, pb)
    inter = polygon_area(inter_poly) if len(inter_poly) >= 3 else 0.0
    inter = min(inter, area_a, area_b)
    union = area_a + area_b - inter
    return min(1.0, inter / union) if union > 0 else 0.0
