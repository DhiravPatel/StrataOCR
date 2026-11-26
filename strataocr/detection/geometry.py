"""Geometry convention (ADR-0006) and shrink/unshrink rules shared by targets and postprocessing.

Convention: coordinates are pixels of the ORIGINAL page image, origin top-left, x right, y down.
Polygons are lists of (x, y) in clockwise order starting from the top-left-most vertex.

Shrink rule for a word rectangle with sides (w, h):
    D = min(w*h*(1 - r^2) / (2*(w + h)), f * min(w, h))
and the shrunk rectangle has sides (w - 2D, h - 2D). ``unshrink`` inverts this exactly by fixed-point
iteration, so postprocessing recovers the original extent without a heuristic unclip ratio.
"""

from __future__ import annotations

import cv2
import numpy as np


def order_clockwise(pts: np.ndarray) -> np.ndarray:
    """Order polygon vertices clockwise (image coordinates) starting with the top-left-most vertex."""
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    c = pts.mean(axis=0)
    ang = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])  # y down => increasing angle is clockwise
    pts = pts[np.argsort(ang)]
    start = int(np.argmin(pts[:, 0] + pts[:, 1]))
    return np.roll(pts, -start, axis=0)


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
        d = shrink_distance(ws + 2 * d, hs + 2 * d, ratio, max_frac)
    return ws + 2 * d, hs + 2 * d


def rect_of(poly: np.ndarray) -> tuple[tuple[float, float], tuple[float, float], float]:
    return cv2.minAreaRect(np.asarray(poly, dtype=np.float32).reshape(-1, 2))


def rect_points(rect) -> np.ndarray:
    return order_clockwise(cv2.boxPoints(rect))


def polygon_iou(a: np.ndarray, b: np.ndarray) -> float:
    """IoU of two convex polygons (word quads are convex)."""
    pa = np.asarray(order_clockwise(a), dtype=np.float32)
    pb = np.asarray(order_clockwise(b), dtype=np.float32)
    inter, _ = cv2.intersectConvexConvex(pa, pb)
    if inter <= 0:
        return 0.0
    area_a, area_b = polygon_area(pa), polygon_area(pb)
    # OpenCV can over-report the intersection of near-degenerate polygons; it can never exceed either area.
    inter = min(float(inter), area_a, area_b)
    union = area_a + area_b - inter
    return min(1.0, inter / union) if union > 0 else 0.0
