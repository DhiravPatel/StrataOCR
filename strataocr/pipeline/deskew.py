"""Page skew estimation and correction from detected word boxes (spec v2 REQ-OCR-008, ADR-0006).

**Why not word-box angles.** The first estimator took the median ``minAreaRect`` angle of the detected word boxes.
On real book pages rotated by 7.5 degrees, 81-92 % of the detector's boxes still came out axis-aligned (the detector
was trained on upright synthetic words, and at its output stride a short tilted word is a blob whose minimum-area
rectangle is upright). The median was exactly 0 on most pages, so the pipeline never deskewed them (real validation
split, session 24: deskew error p50 7.5 degrees for a 7.5 degree rotation).

**Estimator.** The word boxes are still where the words are, and a skewed page is a rigid rotation: text lines run at
the skew angle and columns (line starts, table cells) at that angle plus 90 degrees. For each candidate angle the word
*centres* are projected onto both rotated axes and binned at half the median word height; the score is the sum of
squared bin counts of both projections, which peaks when lines (and columns) collapse into few bins. A coarse
0.5 degree grid over ``[-max_degrees, max_degrees]`` is refined at 0.05 degrees around the best value. Using both axes
makes the estimate independent of the 0/90/180/270 orientation, so the pipeline deskews before choosing orientation.
Non-text marks (page borders, gutters, figures) do not take part, because only detected words do.

**Sign.** The value is the OpenCV rotation angle (counter-clockwise positive, image y down) that makes the text
horizontal; a page turned counter-clockwise by ``a`` degrees yields about ``-a``.
"""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np

MIN_WORDS = 5
COARSE_STEP = 0.5
FINE_STEP = 0.05


def _profile_score(centres: np.ndarray, angle_deg: float, bin_width: float) -> float:
    r = np.deg2rad(angle_deg)
    c, s = np.cos(r), np.sin(r)
    x, y = centres[:, 0], centres[:, 1]
    total = 0.0
    for v in (y * c - x * s, x * c + y * s):
        counts = np.bincount(((v - v.min()) / bin_width).astype(np.int64))
        total += float(np.dot(counts, counts))
    return total


def estimate_skew(polygons: Sequence[np.ndarray], max_degrees: float = 20.0) -> float | None:
    """Skew angle in degrees (see module docstring for the sign), or None with fewer than ``MIN_WORDS`` boxes.

    ``polygons`` are word quadrilaterals (4, 2) in page pixels; only their centres and extents are used."""
    if len(polygons) < MIN_WORDS:
        return None
    pts = np.stack([np.asarray(p, dtype=np.float64).reshape(-1, 2) for p in polygons])
    centres = pts.mean(axis=1)
    extent = np.ptp(pts, axis=1).min(axis=1)
    bin_width = max(float(np.median(extent)) * 0.5, 1.0)
    coarse = np.arange(-max_degrees, max_degrees + 1e-9, COARSE_STEP)
    scores = [_profile_score(centres, a, bin_width) for a in coarse]
    # Ties go to the angle nearest zero (an exactly upright page should not be rotated).
    best = max(range(len(coarse)), key=lambda i: (scores[i], -abs(coarse[i])))
    a0 = float(coarse[best])
    fine = np.arange(a0 - COARSE_STEP, a0 + COARSE_STEP + 1e-9, FINE_STEP)
    fscores = [_profile_score(centres, a, bin_width) for a in fine]
    fbest = max(range(len(fine)), key=lambda i: (fscores[i], -abs(fine[i])))
    return round(float(fine[fbest]), 2)


def rotate_expanded(image: np.ndarray, angle: float) -> tuple[np.ndarray, np.ndarray]:
    """Rotate by ``angle`` degrees (OpenCV sign) onto a canvas large enough to keep every pixel.

    Returns (rotated image, 2x3 affine matrix mapping rotated-image points back to ``image``). The new area is filled
    with the median border value of the page (paper colour), never replicated edge pixels that a detector could read
    as strokes."""
    h, w = image.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    cos, sin = abs(m[0, 0]), abs(m[0, 1])
    nw, nh = int(np.ceil(h * sin + w * cos)), int(np.ceil(h * cos + w * sin))
    m[0, 2] += nw / 2 - w / 2
    m[1, 2] += nh / 2 - h / 2
    border = np.concatenate([image[0], image[-1], image[:, 0], image[:, -1]]).reshape(-1, *image.shape[2:])
    med = np.median(border, axis=0)
    fill = tuple(float(v) for v in np.atleast_1d(med))
    out = cv2.warpAffine(image, m, (nw, nh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                         borderValue=fill if len(fill) > 1 else fill[0])
    return out, cv2.invertAffineTransform(m)
