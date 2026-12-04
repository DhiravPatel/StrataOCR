"""Skew estimation from word boxes and expanded-canvas rotation (pipeline/deskew.py, REQ-OCR-008)."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from strataocr.pipeline.deskew import estimate_skew, rotate_expanded


def _page_words(rng: np.random.Generator, rows: int = 18, height: float = 22.0) -> list[np.ndarray]:
    """Axis-aligned word boxes of a justified book page (1200 x 1700), lines 40 px apart."""
    words = []
    for r in range(rows):
        x = 100.0 + rng.uniform(0, 30) * (r % 3 == 0)
        y = 150.0 + 40.0 * r
        while x < 1050:
            w = rng.uniform(40, 160)
            words.append(np.array([[x, y], [x + w, y], [x + w, y + height], [x, y + height]]))
            x += w + rng.uniform(12, 24)
    return words


def _rotate_axis_aligned(words: list[np.ndarray], deg: float, centre=(600.0, 850.0)) -> list[np.ndarray]:
    """Rotate the word *centres* counter-clockwise by ``deg`` (as PIL ``Image.rotate``), keeping each box
    axis-aligned: the detector's real behaviour on tilted words (see the module docstring)."""
    m = cv2.getRotationMatrix2D(centre, deg, 1.0)
    out = []
    for p in words:
        c = p.mean(axis=0)
        nc = m[:, :2] @ c + m[:, 2]
        out.append(p - c + nc)
    return out


@pytest.mark.parametrize("deg", [-15.0, -7.5, -2.0, 0.0, 3.0, 7.5, 15.0])
def test_estimate_recovers_rotation_from_axis_aligned_boxes(deg):
    words = _rotate_axis_aligned(_page_words(np.random.default_rng(3)), deg)
    est = estimate_skew(words)
    assert est is not None
    assert abs(est + deg) <= 0.3  # a page turned counter-clockwise by deg is straightened by -deg


def test_estimate_is_orientation_independent():
    """A sideways page (text lines vertical) gives the same skew as the upright page: the deskew can run before the
    0/90/180/270 choice."""
    words = _rotate_axis_aligned(_page_words(np.random.default_rng(5)), 6.0)
    sideways = [np.stack([1700 - p[:, 1], p[:, 0]], axis=1) for p in words]  # 90 degrees clockwise
    a, b = estimate_skew(words), estimate_skew(sideways)
    assert a is not None and b is not None
    assert abs(a - b) <= 0.3


def test_too_few_words_gives_none_and_upright_gives_zero():
    words = _page_words(np.random.default_rng(1))
    assert estimate_skew(words[:4]) is None
    assert estimate_skew(words) == 0.0


def test_rotate_expanded_keeps_every_pixel_and_inverts():
    img = np.full((300, 500), 250, np.uint8)
    cv2.rectangle(img, (0, 0), (40, 30), 0, -1)  # ink touching the top-left corner
    out, inv = rotate_expanded(img, 12.0)
    assert out.shape[0] > 300 and out.shape[1] > 500
    assert int((out < 128).sum()) == pytest.approx(int((img < 128).sum()), rel=0.05)  # the corner was not cut off
    assert int(np.median(out[0])) == 250  # new area is paper colour, not replicated ink
    ys, xs = np.nonzero(out < 128)
    back = cv2.transform(np.stack([xs, ys], 1).reshape(-1, 1, 2).astype(np.float64), inv).reshape(-1, 2)
    assert back[:, 0].max() <= 42 and back[:, 1].max() <= 32 and back.min() >= -2
