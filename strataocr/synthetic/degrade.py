"""Deterministic image degradations for synthetic data.

All functions take float32 grayscale images in [0, 1] (1 = white paper) and a numpy Generator.
Geometric transforms return the 3x3 homography they applied so page-level polygon labels can be
transformed exactly (``apply_homography``).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import cv2
import numpy as np

Degradation = Callable[[np.ndarray, np.random.Generator], np.ndarray]


def _border_value(img: np.ndarray) -> float:
    return float(np.median(np.concatenate([img[0], img[-1], img[:, 0], img[:, -1]])))


def apply_homography(points: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(pts, matrix).reshape(-1, 2)


def rotate(img: np.ndarray, rng: np.random.Generator, max_deg: float = 3.0) -> tuple[np.ndarray, np.ndarray]:
    h, w = img.shape
    angle = rng.uniform(-max_deg, max_deg)
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    cos, sin = abs(m[0, 0]), abs(m[0, 1])
    nw, nh = int(h * sin + w * cos), int(h * cos + w * sin)
    m[0, 2] += nw / 2 - w / 2
    m[1, 2] += nh / 2 - h / 2
    out = cv2.warpAffine(img, m, (nw, nh), flags=cv2.INTER_LINEAR, borderValue=_border_value(img))
    return out, np.vstack([m, [0, 0, 1]])


def perspective(img: np.ndarray, rng: np.random.Generator, strength: float = 0.04) -> tuple[np.ndarray, np.ndarray]:
    h, w = img.shape
    d = strength * min(h, w) if min(h, w) > 200 else strength * h
    src = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float32)
    dst = src + rng.uniform(-d, d, size=(4, 2)).astype(np.float32)
    dst -= dst.min(axis=0)
    nw, nh = int(np.ceil(dst[:, 0].max())) + 1, int(np.ceil(dst[:, 1].max())) + 1
    m = cv2.getPerspectiveTransform(src, dst)
    out = cv2.warpPerspective(img, m, (nw, nh), flags=cv2.INTER_LINEAR, borderValue=_border_value(img))
    return out, m


def shear(img: np.ndarray, rng: np.random.Generator, max_shear: float = 0.3) -> tuple[np.ndarray, np.ndarray]:
    h, w = img.shape
    s = rng.uniform(-max_shear, max_shear)
    shift = abs(s) * h
    m = np.array([[1, s, shift if s < 0 else 0], [0, 1, 0]], dtype=np.float64)
    out = cv2.warpAffine(img, m, (int(w + shift), h), flags=cv2.INTER_LINEAR, borderValue=_border_value(img))
    return out, np.vstack([m, [0, 0, 1]])


def gaussian_blur(img, rng):
    sigma = rng.uniform(0.3, 1.4)
    return cv2.GaussianBlur(img, (0, 0), sigma)


def motion_blur(img, rng):
    k = int(rng.integers(3, 7))
    kernel = np.zeros((k, k), np.float32)
    if rng.random() < 0.5:
        kernel[k // 2, :] = 1.0
    else:
        kernel[:, k // 2] = 1.0
    return cv2.filter2D(img, -1, kernel / k)


def gaussian_noise(img, rng):
    return img + rng.normal(0, rng.uniform(0.01, 0.07), img.shape).astype(np.float32)


def salt_pepper(img, rng):
    out = img.copy()
    p = rng.uniform(0.001, 0.01)
    r = rng.random(img.shape)
    out[r < p / 2] = 0.0
    out[r > 1 - p / 2] = 1.0
    return out


def jpeg(img, rng):
    q = int(rng.integers(15, 70))
    ok, buf = cv2.imencode(".jpg", np.clip(img * 255, 0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, q])
    if not ok:  # pragma: no cover
        return img
    dec = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
    if dec is None:  # pragma: no cover - a just-encoded JPEG always decodes
        return img
    return dec.astype(np.float32) / 255.0


def low_contrast(img, rng):
    factor = rng.uniform(0.35, 0.7)
    mid = float(img.mean())
    return mid + (img - mid) * factor


def downscale(img, rng):
    h, w = img.shape
    f = rng.uniform(0.4, 0.8)
    small = cv2.resize(img, (max(1, int(w * f)), max(1, int(h * f))), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def _gradient(shape, rng) -> np.ndarray:
    h, w = shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    theta = rng.uniform(0, 2 * np.pi)
    g = xx * np.cos(theta) + yy * np.sin(theta)
    g -= g.min()
    return g / max(float(g.max()), 1e-6)


def shadow(img, rng):
    g = _gradient(img.shape, rng)
    strength = rng.uniform(0.15, 0.45)
    return img * (1 - strength * g)


def uneven_illumination(img, rng):
    h, w = img.shape
    small = rng.uniform(0.7, 1.15, size=(3, 3)).astype(np.float32)
    field = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
    return img * field


def stains(img, rng):
    h, w = img.shape
    layer = np.zeros_like(img)
    for _ in range(int(rng.integers(1, 4))):
        center = (int(rng.integers(0, w)), int(rng.integers(0, h)))
        axes = (int(rng.integers(max(2, w // 20), max(3, w // 4))), int(rng.integers(max(2, h // 6), max(3, h // 1.5))))
        cv2.ellipse(layer, center, axes, float(rng.uniform(0, 180)), 0, 360, float(rng.uniform(0.1, 0.3)), -1)
    layer = cv2.GaussianBlur(layer, (0, 0), max(1.0, min(h, w) / 15))
    return img * (1 - layer)


def fold(img, rng):
    h, w = img.shape
    out = img.copy()
    if rng.random() < 0.5:
        x = int(rng.integers(0, w))
        band = max(1, w // 80)
        out[:, max(0, x - band) : x + band] *= rng.uniform(0.75, 0.92)
    else:
        y = int(rng.integers(0, h))
        band = max(1, h // 30)
        out[max(0, y - band) : y + band, :] *= rng.uniform(0.75, 0.92)
    return out


def bleed_through(img, rng):
    ghost = np.fliplr(img)
    dy, dx = int(rng.integers(-3, 4)), int(rng.integers(-10, 11))
    ghost = np.roll(np.roll(ghost, dy, axis=0), dx, axis=1)
    alpha = rng.uniform(0.08, 0.22)
    return np.minimum(img, 1 - alpha * (1 - ghost))


PHOTOMETRIC: dict[str, Degradation] = {
    "gaussian_blur": gaussian_blur,
    "motion_blur": motion_blur,
    "gaussian_noise": gaussian_noise,
    "salt_pepper": salt_pepper,
    "jpeg": jpeg,
    "low_contrast": low_contrast,
    "downscale": downscale,
    "shadow": shadow,
    "uneven_illumination": uneven_illumination,
    "stains": stains,
    "fold": fold,
    "bleed_through": bleed_through,
}
GEOMETRIC = {"rotate": rotate, "perspective": perspective, "shear": shear}


@dataclass
class DegradationConfig:
    probability: float = 0.7  # probability that a sample gets any degradation
    max_ops: int = 3
    weights: dict[str, float] = field(default_factory=lambda: {k: 1.0 for k in [*PHOTOMETRIC, *GEOMETRIC]})


def degrade(
    img: np.ndarray, rng: np.random.Generator, cfg: DegradationConfig, allow_geometric: bool = True
) -> tuple[np.ndarray, list[str], np.ndarray]:
    """Apply a random subset of degradations. Returns (image, applied op names, homography)."""
    matrix = np.eye(3)
    applied: list[str] = []
    if rng.random() >= cfg.probability:
        return np.clip(img, 0, 1), applied, matrix
    names = [n for n, w in cfg.weights.items() if w > 0 and (allow_geometric or n not in GEOMETRIC)]
    if not names:
        return np.clip(img, 0, 1), applied, matrix
    w = np.array([cfg.weights[n] for n in names], dtype=np.float64)
    k = int(rng.integers(1, min(cfg.max_ops, len(names)) + 1))
    chosen = list(rng.choice(names, size=k, replace=False, p=w / w.sum()))
    # Geometric first so photometric artifacts are not resampled.
    chosen.sort(key=lambda n: 0 if n in GEOMETRIC else 1)
    for name in chosen:
        if name in GEOMETRIC:
            img, m = GEOMETRIC[name](img, rng)
            matrix = m @ matrix
        else:
            img = PHOTOMETRIC[name](img, rng)
        img = np.clip(img.astype(np.float32), 0, 1)
        applied.append(str(name))
    return img, applied, matrix
