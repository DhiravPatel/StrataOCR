"""Script-aware text rendering with exact labels.

Text is split into runs by grapheme; each run is drawn with a font that covers it (per-script
primary font, Latin companion for digits/punctuation/Latin). Shaping uses HarfBuzz via libraqm.
If any grapheme is not covered by an approved font, rendering fails rather than emitting tofu.
"""

from __future__ import annotations

from dataclasses import dataclass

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


def text_width(runs: list[Run], size: int) -> float:
    return sum(r.font.pil_font(size).getlength(r.text) for r in runs)


def draw_runs(draw: ImageDraw.ImageDraw, runs: list[Run], x: float, baseline: float, size: int, fill) -> float:
    """Draw runs left-to-right on ``draw`` with a shared baseline. Returns the end x."""
    for run in runs:
        font = run.font.pil_font(size)
        draw.text((x, baseline), run.text, font=font, fill=fill, anchor="ls")
        x += font.getlength(run.text)
    return x


def render_mask_with_baseline(runs: list[Run], size: int) -> tuple[np.ndarray, int]:
    """Render runs to a tight float32 ink mask in [0, 1]; also return the baseline row inside the mask."""
    width = int(text_width(runs, size) + 2 * size)
    height = int(size * 3)
    canvas = Image.new("L", (max(width, 8), height), 0)
    draw = ImageDraw.Draw(canvas)
    baseline = size * 2
    draw_runs(draw, runs, size, baseline, size, 255)
    mask = np.asarray(canvas, dtype=np.float32) / 255.0
    ys, xs = np.nonzero(mask > 0.02)
    if len(xs) == 0:
        raise ValidationFailed("rendered text produced no ink")
    return mask[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1], int(baseline - ys.min())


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
