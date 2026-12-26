"""Worn letterpress print and book-scan tones for synthetic pages (``PagesConfig.worn_print``).

Measured on real training words from public-domain books, the older effects (``degrade.print_realism`` and
``degrade.degrade``) miss what real pages look like: those are mostly scanned sharply with the paper clipped to white,
and their damage is in the *shape* of the strokes. The outline wobbles, thin strokes break, over-inked ones close small
counters, and the inking changes from letter to letter within one word.

``worn_page`` replaces both older steps on the pages it is drawn for:

1. ``wear_ink`` moves the outline of the print in and out by a smooth random amount (page-wide inking, letter-sized
   patches, fine wobble). All amounts are in units of the page's stroke half-width, so they fit every type size.
   Small separate marks (dots, anusvara, nukta, pulli) shrink and spread much less than letters.
2. ``scan`` puts the print on paper (tone, fibre, show-through of the back, specks) and scans it: grey, clipped to
   white, or hard black and white, some of it at a low resolution scaled up again.

Everything is drawn from the one Generator passed in, in a fixed order.
"""

from __future__ import annotations

import cv2
import numpy as np

SCANS = ("grey", "clipped", "bilevel")
SCAN_P = (0.32, 0.46, 0.22)
LOW_RES_P = 0.3
SHOW_THROUGH_P = 0.25
FINE = 1.8  # stroke half-width in pixels below which the ink is worn at twice the size
RULE_LENGTH = 0.25  # a piece of ink longer than this share of the page width is a ruling line or a frame
MARK_SIZE = 7.0  # a separate piece of ink no larger than this many half-widths is a mark (a dot, a sign), not a letter
MARK_LOSS = 0.25  # largest share of a mark's own half-width that wear may take off its outline
MARK_SPREAD = 0.3  # largest spread of the ink around a mark, in half-widths
MARK_DENSITY = 0.85  # least ink density of a mark, so that a pale patch or a pit does not erase it


def _noise(shape: tuple[int, int], cell: float, rng: np.random.Generator) -> np.ndarray:
    """Smooth unit-variance noise whose features are about ``cell`` pixels wide."""
    h, w = shape
    grid = rng.normal(0, 1, (max(2, int(np.ceil(h / cell)) + 1), max(2, int(np.ceil(w / cell)) + 1)))
    out = cv2.resize(grid.astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    return out / max(float(out.std()), 1e-6)


def half_width(ink: np.ndarray) -> float:
    """Mean half-width in pixels of the letter strokes in an ink layer (0 = no ink): their area over the length of
    their outline, which is the total gradient. Ruling lines are left out: on a form or a table they would hide the
    letters."""
    mask = (ink > 0.5).astype(np.uint8)
    if not mask.any():
        return 0.0
    _, labels, stats, _ = cv2.connectedComponentsWithStats(cv2.dilate(mask, np.ones((3, 3), np.uint8)), connectivity=8)
    letters = np.maximum(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT]) < RULE_LENGTH * ink.shape[1]
    letters[0] = False
    layer = np.where(letters[labels], ink, 0.0) if letters.any() else ink
    layer = np.pad(layer, 1).astype(np.float64)
    outline = np.hypot(np.diff(layer, axis=0)[:, :-1], np.diff(layer, axis=1)[:-1]).sum()
    return max(0.5, float(layer.sum() / outline))


def _marks(mask: np.ndarray, inside: np.ndarray, hw: float) -> tuple[np.ndarray, np.ndarray]:
    """Per pixel: how far wear may move the outline inwards (unlimited for letters, little for small marks), and
    whether the pixel belongs to a small mark."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    radius = np.zeros(n, np.float32)
    ink = mask > 0
    np.maximum.at(radius, labels[ink].astype(np.int64), inside[ink])
    limit = np.full(n, 1e3, np.float32)
    small = np.maximum(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT]) <= MARK_SIZE * hw
    small[0] = False
    limit[small] = MARK_LOSS * radius[small]
    return limit[labels], small[labels]


def wear_ink(ink: np.ndarray, rng: np.random.Generator, hw: float) -> np.ndarray:
    """Uneven letterpress inking of an ink layer (1 = ink) with stroke half-width ``hw``."""
    mask = (ink > 0.5).astype(np.uint8)
    inside = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    outside = cv2.distanceTransform(1 - mask, cv2.DIST_L2, 5)
    level = cv2.GaussianBlur(inside - outside, (0, 0), 0.6)  # signed distance to the outline, > 0 in the ink
    bias = float(np.clip(rng.normal(0.05, 0.24), -0.35, 0.55))
    patch = float(rng.uniform(0.08, 0.38))
    wobble = float(rng.uniform(0.15, 0.45))
    grow = bias + patch * _noise(ink.shape, hw * float(rng.uniform(7, 16)), rng)
    grow += wobble * _noise(ink.shape, max(1.2, hw * float(rng.uniform(0.7, 1.9))), rng)
    grow = np.clip(grow, -1.3, 1.0) * hw
    max_loss, marks = _marks(mask, inside, hw)
    reach = 2 * round(2 * hw) + 1  # around a mark the ink spreads little, so that it stays apart from its letter
    near = cv2.dilate(marks.astype(np.uint8), np.ones((reach, reach), np.uint8)) > 0
    grow = np.where(near, np.minimum(grow, MARK_SPREAD * hw), grow)
    worn = np.clip(level + np.maximum(grow, -max_loss) + 0.5, 0, 1)
    # Ink that did not take everywhere: paler patches, and on some pages pale pits inside the strokes.
    density = 1.0 - float(rng.uniform(0.0, 0.12)) * np.abs(_noise(ink.shape, hw * 8, rng))
    if rng.random() < 0.45:
        pits = _noise(ink.shape, max(1.5, hw * 0.9), rng) > float(rng.uniform(1.4, 2.3))
        density = density - float(rng.uniform(0.4, 0.95)) * pits
    return (worn * np.clip(density, np.where(marks, MARK_DENSITY, 0.15), 1.0)).astype(np.float32)


def _specks(img: np.ndarray, rng: np.random.Generator, hw: float) -> np.ndarray:
    """Dirt on the paper and pinholes in the ink, much smaller than a dot of the script."""
    out = img.copy()
    h, w = img.shape
    for value, per_mpx in ((0.1, rng.uniform(10, 180)), (0.95, rng.uniform(20, 250))):
        n = int(per_mpx * h * w / 1e6)
        xs, ys = rng.integers(0, w, n), rng.integers(0, h, n)
        axes = rng.uniform(0.2, 0.55, (n, 2)) * hw
        for x, y, (a, b) in zip(xs.tolist(), ys.tolist(), axes.tolist(), strict=True):
            cv2.ellipse(out, (x, y), (round(a), round(b)), 0, 0, 360, value, -1)
    return out


def scan(ink: np.ndarray, rng: np.random.Generator, hw: float) -> tuple[np.ndarray, list[str]]:
    """Paper and scanner: an ink layer to a grey page in [0, 1]. Returns (page, applied)."""
    h, w = ink.shape
    mode = str(rng.choice(SCANS, p=SCAN_P))
    applied = [f"scan_{mode}"]
    paper, black = float(rng.uniform(0.74, 0.97)), float(rng.uniform(0.03, 0.32))
    fibre, tone = float(rng.uniform(0.004, 0.03)), float(rng.uniform(0.0, 0.05))
    page = paper + fibre * _noise((h, w), 1.6, rng) + tone * _noise((h, w), w / 5, rng)
    if rng.random() < SHOW_THROUGH_P:
        shift = int(rng.integers(-12, 13) * hw)
        back = np.roll(cv2.GaussianBlur(ink[:, ::-1], (0, 0), hw * float(rng.uniform(0.8, 1.6))), shift, axis=0)
        page = page - float(rng.uniform(0.05, 0.22)) * back
        applied.append("show_through")
    img = (page + (black - page) * ink).astype(np.float32)
    img = _specks(img, rng, hw)
    img = cv2.GaussianBlur(img, (0, 0), hw * float(rng.uniform(0.2, 0.5)))
    scale = 1.0
    if rng.random() < LOW_RES_P:
        scale = min(1.0, max(float(rng.uniform(0.4, 0.8)), 0.8 / hw))  # strokes stay at least 1.6 pixels wide
    if scale < 1.0:
        img = cv2.resize(img, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
        applied.append("low_res")
    sensor = float(rng.uniform(0.004, 0.025))
    img = img + np.asarray(rng.normal(0, sensor, img.shape), np.float32)
    span = paper - black
    if mode == "bilevel":
        img = (img > black + span * float(rng.uniform(0.42, 0.66))).astype(np.float32)
        img = cv2.GaussianBlur(img, (0, 0), float(rng.uniform(0.3, 0.55)))
    elif mode == "clipped":
        lo = black + span * float(rng.uniform(-0.1, 0.38))
        hi = paper - span * float(rng.uniform(0.06, 0.25))
        img = np.clip((img - lo) / (hi - lo), 0, 1)
    if rng.random() < 0.6:
        quality = int(rng.integers(35, 90))
        ok, buf = cv2.imencode(".jpg", np.clip(img * 255 + 0.5, 0, 255).astype(np.uint8),
                               [cv2.IMWRITE_JPEG_QUALITY, quality])
        decoded = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE) if ok else None
        if decoded is not None:
            img = decoded.astype(np.float32) / 255.0
    if scale < 1.0:
        img = cv2.resize(img, (w, h), interpolation=cv2.INTER_CUBIC if rng.random() < 0.7 else cv2.INTER_LINEAR)
    return np.clip(img, 0, 1).astype(np.float32), applied


def worn_page(ink: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, list[str]]:
    """A page's ink layer printed worn and scanned. Returns (grey page in [0, 1], applied effect names)."""
    ink = np.clip(ink, 0, 1).astype(np.float32)
    hw = half_width(ink)
    if hw == 0.0:  # an empty page has no strokes to wear
        hw = 1.0
        worn = ink
    else:
        up = 2 if hw < FINE else 1  # strokes a few pixels wide are worn at twice the size, or they would just vanish
        h, w = ink.shape
        big = cv2.resize(ink, (w * up, h * up), interpolation=cv2.INTER_LINEAR) if up > 1 else ink
        worn = wear_ink(big, rng, hw * up)
        if up > 1:
            worn = cv2.resize(worn, (w, h), interpolation=cv2.INTER_AREA)
    page, applied = scan(worn, rng, hw)
    return page, ["worn_ink", *applied]
