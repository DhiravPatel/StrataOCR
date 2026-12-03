"""Script-aware text rendering with exact labels.

Text is split into runs by grapheme; each run is drawn with a font that covers it (per-script
primary font, Latin companion for digits/punctuation/Latin). Shaping uses HarfBuzz via libraqm.
If any grapheme is not covered by an approved font, rendering fails rather than emitting tofu.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image, ImageDraw

from strataocr.core.errors import ValidationFailed
from strataocr.core.unicode import dominant_script, graphemes
from strataocr.synthetic.fonts import FontSpec


@dataclass(frozen=True)
class Run:
    text: str
    font: FontSpec


def segment_runs(text: str, primary: dict[str, FontSpec], fallback: FontSpec,
                 last_resort: tuple[FontSpec, ...] = ()) -> list[Run]:
    """Split text into runs by font. A grapheme no candidate covers is drawn with the first ``last_resort`` font that
    covers it (deterministic, no RNG); without one it raises, so missing glyphs never become silent tofu."""
    runs: list[Run] = []
    cur: FontSpec | None = None
    buf = ""
    for g in graphemes(text):
        script = dominant_script(g)
        if script is not None:
            font = primary.get(script)
            if font is None:
                raise ValidationFailed(f"no font selected for script {script}")
        elif cur is not None and cur.covers(g):
            font = cur
        else:
            candidates = [fallback, *primary.values()]
            font = next((f for f in candidates if f.covers(g)), fallback)
        if not font.covers(g):
            font = next((f for f in last_resort if f.covers(g)), font)
        if not font.covers(g):
            raise ValidationFailed(f"font {font.id} does not cover grapheme {g!r}")
        if font is cur:
            buf += g
        else:
            if buf and cur is not None:
                runs.append(Run(buf, cur))
            cur, buf = font, g
    if buf and cur is not None:
        runs.append(Run(buf, cur))
    return runs


# Viramas of the ten priority scripts' Brahmic members, and the joiners: a cluster ending in one of these is joined to
# the next when letter-spacing, so conjuncts and subjoined forms (Gurmukhi ਪ੍ਰ, Kannada ನ್ನ, which UAX #29 splits)
# are never drawn apart with a visible halant.
_VIRAMAS = frozenset("\u094d\u09cd\u0a4d\u0acd\u0b4d\u0bcd\u0c4d\u0ccd\u0d4d\u200c\u200d")


def spacing_units(text: str) -> list[str]:
    """The units movable type sets apart: grapheme clusters, a cluster ending in a virama/joiner kept with the next."""
    units: list[str] = []
    for g in graphemes(text):
        if units and units[-1][-1] in _VIRAMAS:
            units[-1] += g
        else:
            units.append(g)
    return units


def _tracked(runs: list[Run]) -> list[tuple[str, FontSpec]]:
    return [(u, r.font) for r in runs for u in spacing_units(r.text)]


def text_width(runs: list[Run], size: int, tracking: float = 0.0) -> float:
    if tracking:
        units = _tracked(runs)
        return sum(f.pil_font(size).getlength(u) for u, f in units) + tracking * size * max(0, len(units) - 1)
    return sum(r.font.pil_font(size).getlength(r.text) for r in runs)


def draw_runs(draw: ImageDraw.ImageDraw, runs: list[Run], x: float, baseline: float, size: int, fill,
              tracking: float = 0.0) -> float:
    """Draw runs left-to-right on ``draw`` with a shared baseline. Returns the end x. ``tracking`` (fraction of the
    font size) sets each spacing unit apart, as letter-spaced movable type; 0 = normal shaped runs."""
    if tracking:
        units = _tracked(runs)
        for k, (u, f) in enumerate(units):
            font = f.pil_font(size)
            draw.text((x, baseline), u, font=font, fill=fill, anchor="ls")
            x += font.getlength(u) + (tracking * size if k < len(units) - 1 else 0.0)
        return x
    for run in runs:
        font = run.font.pil_font(size)
        draw.text((x, baseline), run.text, font=font, fill=fill, anchor="ls")
        x += font.getlength(run.text)
    return x


def render_mask_with_baseline(runs: list[Run], size: int, tracking: float = 0.0) -> tuple[np.ndarray, int]:
    """Render runs to a tight float32 ink mask in [0, 1]; also return the baseline row inside the mask."""
    width = int(text_width(runs, size, tracking) + 2 * size)
    height = int(size * 3)
    canvas = Image.new("L", (max(width, 8), height), 0)
    draw = ImageDraw.Draw(canvas)
    baseline = size * 2
    draw_runs(draw, runs, size, baseline, size, 255, tracking)
    mask = np.asarray(canvas, dtype=np.float32) / 255.0
    ys, xs = np.nonzero(mask > 0.02)
    if len(xs) == 0:
        raise ValidationFailed("rendered text produced no ink")
    return mask[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1], int(baseline - ys.min())


def shear_mask(mask: np.ndarray, slant: float) -> np.ndarray:
    """Slant an ink mask to the right like an oblique face: x' = x + slant * (bottom row - y).

    Rows do not move, so a baseline row inside the mask stays valid. The result is widened by ``slant`` x the height
    and cropped tightly to the ink horizontally. ``slant`` is the tangent of the slant angle (0 returns the mask).
    """
    if slant < 0:
        raise ValueError("slant must be >= 0")
    if slant == 0:
        return mask
    h, w = mask.shape
    extra = int(np.ceil(slant * (h - 1)))
    m = np.array([[1, -slant, slant * (h - 1)], [0, 1, 0]], dtype=np.float64)
    out = cv2.warpAffine(mask, m, (w + extra, h), flags=cv2.INTER_LINEAR, borderValue=0.0)
    cols = np.nonzero((out > 0.02).any(axis=0))[0]
    return out[:, cols.min() : cols.max() + 1] if len(cols) else out


def render_line_mask(runs: list[Run], size: int) -> np.ndarray:
    """Render runs to a float32 ink-coverage mask in [0, 1], cropped tightly to the ink."""
    return render_mask_with_baseline(runs, size)[0]


def compose(mask: np.ndarray, rng: np.random.Generator, pad_frac: tuple[float, float] = (0.05, 0.3)) -> np.ndarray:
    """Place an ink mask on a background with random padding, ink/background intensities."""
    h, w = mask.shape
    pad = lambda: int(round(h * rng.uniform(*pad_frac))) + 1  # noqa: E731
    top, bottom, left, right = pad(), pad(), pad(), pad()
    canvas = np.zeros((h + top + bottom, w + left + right), dtype=np.float32)
    canvas[top : top + h, left : left + w] = mask
    bg = rng.uniform(0.75, 1.0)
    fg = rng.uniform(0.0, min(0.45, bg - 0.3))
    return bg + (fg - bg) * canvas


def to_uint8(img: np.ndarray) -> np.ndarray:
    return np.clip(np.round(img * 255.0), 0, 255).astype(np.uint8)
