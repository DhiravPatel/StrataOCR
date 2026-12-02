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


# --- Print realism (T-062): letterpress-era book scans, applied only when a config opts in -------------------------
# These act on the ink layer (before compositing) or on the composited page, with their own RNG stream, so configs
# that do not opt in draw exactly the same random numbers as before.


def ink_spread(ink: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Heavy ink: strokes thicken and small counters fill in."""
    k = 2 if rng.random() < 0.8 else 3
    grown = cv2.dilate(ink, np.ones((k, k), np.uint8))
    return np.maximum(ink, grown * float(rng.uniform(0.75, 1.0)))


def ink_starve(ink: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Light or worn type: blotchy gaps break thin strokes."""
    noise = cv2.GaussianBlur(rng.random(ink.shape).astype(np.float32), (0, 0), float(rng.uniform(0.7, 1.8)))
    noise = (noise - noise.mean()) / (noise.std() + 1e-6)
    keep = (noise > rng.uniform(-1.7, -0.9)).astype(np.float32)
    return ink * np.maximum(keep, float(rng.uniform(0.0, 0.35)))


def paper_texture(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Aged paper: low-frequency tone plus fine fibre noise, darkening the background more than the ink."""
    h, w = img.shape
    low = cv2.resize(rng.random((max(2, h // 64), max(2, w // 64))).astype(np.float32), (w, h),
                     interpolation=cv2.INTER_CUBIC)
    fibre = cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), 0.8)
    tex = 1.0 - float(rng.uniform(0.03, 0.12)) * low - float(rng.uniform(0.01, 0.04)) * fibre
    return img * np.clip(tex, 0.6, 1.05)


def bitonal_scan(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Black-and-white scanning: a global threshold snaps strokes; thin ones break or merge."""
    blurred = cv2.GaussianBlur(img, (0, 0), float(rng.uniform(0.3, 0.9)))
    thr = float(rng.uniform(0.45, 0.7))
    lo, hi = float(rng.uniform(0.0, 0.15)), float(rng.uniform(0.9, 1.0))
    return np.where(blurred < thr, lo, hi).astype(np.float32)


def print_realism(ink: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, list[str]]:
    """Ink-layer effects (one of spread/starve, sometimes both). Returns (ink, applied)."""
    applied: list[str] = []
    r = rng.random()
    if r < 0.45:
        ink, applied = ink_spread(ink, rng), ["ink_spread"]
    elif r < 0.9:
        ink, applied = ink_starve(ink, rng), ["ink_starve"]
    else:
        ink, applied = ink_starve(ink_spread(ink, rng), rng), ["ink_spread", "ink_starve"]
    return np.clip(ink, 0, 1), applied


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
