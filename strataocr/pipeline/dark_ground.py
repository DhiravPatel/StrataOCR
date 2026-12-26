"""Light text on a dark ground: dark headers, table heads, buttons, sidebars and posters (ADR-0050).

The detector and the recognizers know dark print on light paper. This step finds solid dark areas with light text on
them and inverts them, once, before the page is read; the rest of the page stays as it is. So every word is read once,
with one detector pass, and no two readings have to be merged. Rules only, no model.

An area counts when its ground is even and it holds at least one row of light, text-like marks that lie wholly inside
it. Scanner beds, gutters, black borders, photographs, woodcuts and the inside of large black letters have no such row.
Dark text on a dark or coloured ground has none either: it stays as printed."""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np

from strataocr.pipeline.reading_order import Box

WORK = 1000  # longest side of the image the marks are looked for in; the sizes below are in its pixels
FINE, COARSE = 7, 25  # windows of the two background maps, made at half that size: thin bands need the first, thick
# letters the second
DARKEST, SHARE = 110, 0.65  # dark ground: below this gray level, or below this share of the page's paper level
CONTRAST = 40  # gray levels between the ground and a mark on it
EVEN = 0.6  # share of the area's pixels within 12 gray levels of the ground around them
FILL = 0.12  # an area that fills less of its box is a frame: the black edge of a scan
TILE = 100  # the usual level of an area is taken in squares of this size
ROW = 3.0  # a row of marks is at least this many times as long as it is high (gaps not counted)
LOW = 5  # letters are at least this high; smaller marks are dots, or dust and noise
DUST = 8  # more of them than this for each larger mark: the noise of a scanner bed
STROKE = 18  # thickest stroke of a light letter
FIELD = 0.7  # a light patch that fills this share of its box is no letter but a field with dark text on it
INSIDE = 0.98  # share of the row's box that is dark ground


def _shrunk(gray: np.ndarray, side: int) -> np.ndarray:
    s = min(1.0, side / max(gray.shape))
    size = max(8, round(gray.shape[1] * s)), max(8, round(gray.shape[0] * s))
    return cv2.resize(gray, size, interpolation=cv2.INTER_AREA)


def light_text_as_dark(gray: np.ndarray, min_area: float) -> tuple[np.ndarray, list[Box]]:
    """The page with its dark areas that hold light text inverted, and the boxes of these areas. A page without any
    comes back as it is. ``min_area``: smallest area, as a share of the page."""
    mask, areas = dark_areas(gray, min_area)
    return (gray if mask is None else invert(gray, mask)), areas


def dark_areas(gray: np.ndarray, min_area: float) -> tuple[np.ndarray | None, list[Box]]:
    """Mask at working size of the dark areas with light text (None without any), and their boxes on the page."""
    half = _shrunk(gray, WORK // 2)
    ground = cv2.medianBlur(half, FINE)
    limit = max(DARKEST, SHARE * float(np.percentile(ground[::4, ::4], 90)))
    if np.count_nonzero(ground < limit) < min_area * half.size:
        return None, []
    ground = np.minimum(ground, cv2.medianBlur(half, COARSE))  # the fine map is light inside thick light letters
    _, labels, stats, _ = cv2.connectedComponentsWithStats((ground < limit).astype(np.uint8), connectivity=4)
    large = [k for k in range(1, len(stats)) if stats[k, cv2.CC_STAT_AREA] >= min_area * half.size]
    if not large:
        return None, []
    small = _shrunk(gray, WORK)
    size = small.shape[::-1]
    around = cv2.resize(ground, size, interpolation=cv2.INTER_LINEAR)
    sx, sy = gray.shape[1] / size[0], gray.shape[0] / size[1]
    mask, areas = np.zeros(small.shape, np.uint8), []
    for k in large:
        area = cv2.resize((labels == k).astype(np.uint8), size, interpolation=cv2.INTER_NEAREST)
        x, y, w, h = cv2.boundingRect(area)
        part = np.s_[y : y + h, x : x + w]
        inside, levels = area[part] > 0, small[part].astype(np.int16)
        if inside.mean() < FILL or (np.abs(levels - around[part]) <= 12)[inside].mean() < EVEN:
            continue
        # most of an area is ground, so its text lies on the rarer side of the median: on gray paper on the dark side
        above = levels - _middle(levels, inside)
        light = above > CONTRAST
        if light[inside].sum() > (above < -CONTRAST)[inside].sum() and _light_text(light, area[part]):
            mask |= area
            areas.append(Box(x * sx, y * sy, (x + w) * sx, (y + h) * sy))
    if not areas:
        return None, []
    step, dark = np.ones((3, 3), np.uint8), (small < limit).astype(np.uint8)
    for _ in range(2 * FINE):  # the median rounds the corners off: back to the edge of the dark area
        mask = np.maximum(mask, np.minimum(cv2.dilate(mask, step), dark))
    fields = _fields(mask, small >= limit)
    mask = _without_strokes(mask)
    paper = 1 - mask  # the maps reach a little over the edge where dark text stands close to it: give that back
    for _ in range(FINE):
        paper = np.maximum(paper, np.minimum(cv2.dilate(paper, step), 1 - dark))
    for x, y, w, h in fields:
        paper[y : y + h, x : x + w] = 1
    return 1 - paper, areas


def _middle(levels: np.ndarray, inside: np.ndarray) -> np.ndarray:
    """The median of the area's own pixels, tile by tile: a poster may have panels of different darkness."""
    out = np.zeros_like(levels)
    for y in range(0, levels.shape[0], TILE):
        for x in range(0, levels.shape[1], TILE):
            tile = np.s_[y : y + TILE, x : x + TILE]
            if inside[tile].any():
                out[tile] = np.median(levels[tile][inside[tile]])
    return out


def _without_strokes(mask: np.ndarray) -> np.ndarray:
    """``mask`` with its holes as thin as a letter's stroke closed: the background maps are light in the middle of thick
    light letters."""
    _, labels = cv2.connectedComponents(1 - mask, connectivity=4)
    thick = 2 * cv2.distanceTransform(1 - mask, cv2.DIST_L2, 3) > STROKE
    return np.where(np.isin(labels, np.unique(labels[thick])), 0, 1).astype(np.uint8)


def _fields(mask: np.ndarray, light: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Boxes (x, y, width, height) of light fields with dark text inside the dark areas: a search box in a header."""
    _, outside = cv2.connectedComponents(1 - mask, connectivity=4)
    rim = np.concatenate([outside[0], outside[-1], outside[:, 0], outside[:, -1]])
    patches = light & ~np.isin(outside, np.unique(rim[rim > 0]))
    stats = cv2.connectedComponentsWithStats(patches.astype(np.uint8), connectivity=4)[2]
    return [(x, y, w, h) for x, y, w, h, size in stats[1:].tolist()
            if h >= STROKE and w >= 2 * h and size >= FIELD * w * h]


def _light_text(light: np.ndarray, area: np.ndarray) -> bool:
    """Whether an area holds a row of light marks made of strokes, upright or lying on its side."""
    area = np.pad(_without_strokes(area), 1)  # the edge of the page is an edge of the area too
    light = np.pad(light, 1).astype(np.uint8) & area
    inner = cv2.erode(area, np.ones((3, 3), np.uint8)) > 0
    count, labels, stats, centres = cv2.connectedComponentsWithStats(light, connectivity=8)
    thick = np.zeros(count)
    lit = labels > 0
    np.maximum.at(thick, labels[lit].astype(np.intp), 2 * cv2.distanceTransform(light, cv2.DIST_L2, 3)[lit])
    thick[labels[~inner]] = np.inf  # joined to the light around the area
    x, y, w, h = stats[1:, :4].T
    if np.count_nonzero(h < LOW) > DUST * np.count_nonzero(h >= LOW):
        return False
    return (_row(area, thick[1:], x, y, w, h, centres[1:, 1])
            or _row(area.T, thick[1:], y, x, h, w, centres[1:, 0]))


def _row(area: np.ndarray, thick: np.ndarray, x: np.ndarray, y: np.ndarray, w: np.ndarray, h: np.ndarray,
         mid: np.ndarray) -> bool:
    """Whether some marks (boxes ``x``, ``y``, ``w``, ``h``) stand in a row that is dark ground from end to end."""
    text = np.flatnonzero((h >= LOW) & (thick <= 0.5 * h))  # letters or joined words, no patches of paper
    x, y, w, h, mid = x[text], y[text], w[text], h[text], mid[text]
    for k in range(len(text)):
        row = (np.abs(mid - mid[k]) < 0.35 * h[k]) & (h > 0.4 * h[k]) & (h < 2.5 * h[k])
        if w[row].sum() >= ROW * np.median(h[row]):
            box = area[y[row].min() : (y + h)[row].max(), x[row].min() : (x + w)[row].max()]
            if box.mean() >= INSIDE:
                return True
    return False


def invert(gray: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """``gray`` with its levels turned round where ``mask`` is set."""
    size, step = gray.shape[::-1], np.ones((3, 3), np.uint8)
    inside = cv2.resize(cv2.erode(mask, step), size, interpolation=cv2.INTER_NEAREST)
    around = cv2.resize(cv2.dilate(mask, step), size, interpolation=cv2.INTER_NEAREST)
    # a working-size pixel at the edge covers some of the area and some of the paper beside it: both become light
    return np.where(inside > 0, 255 - gray, np.where(around > 0, np.maximum(gray, 255 - gray), gray))


def side_columns(areas: Sequence[Box], width: int, height: int, turn: int) -> list[Box]:
    """The areas that stand beside the page's other text: upright, and narrower than half of the page. ``width`` and
    ``height`` are the page's; it is read turned by ``turn`` degrees."""
    if turn % 180:
        return [a for a in areas if a.x1 - a.x0 > a.h and a.h < 0.5 * height]
    return [a for a in areas if a.h > a.x1 - a.x0 and a.x1 - a.x0 < 0.5 * width]


def area_of(polygon: Sequence[Sequence[float]], areas: Sequence[Box]) -> int | None:
    """Index of the area that the centre of ``polygon`` lies in."""
    x, y = np.asarray(polygon, float).mean(axis=0)
    return next((n for n, a in enumerate(areas) if a.x0 <= x <= a.x1 and a.y0 <= y <= a.y1), None)
