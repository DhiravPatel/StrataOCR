"""Words that are not on the page: scanner background and the strip of a facing page (ADR-0045, rule 10).

Photographed books show the dark table or scanner bed around the paper, and often a sliver of the facing page beyond the
fold. The detector finds "words" in both, and they are read into the page's text. A dark header bar or sidebar that
belongs to the page looks the same as scanner background and is left out too, unless light text was found on it and it
was inverted before (``dark_ground_area``, ADR-0050)."""

from __future__ import annotations

import cv2
import numpy as np

WORK = 500  # longest side of the image the background is looked for in
STRIP = 0.18  # a facing-page strip is at most this share of the page width
EDGE = 0.004  # "cut off by the side": within this share of the page width
MARGIN = 2.0  # x the text height: the empty margin between the strip and the text of the page
LEVEL = 0.25  # x the text height: two words are in one row of a table when their centres differ by less


def dark_surround(gray: np.ndarray, darkest: int = 70) -> np.ndarray | None:
    """Mask (at working size) of the dark area joined to the image edges, or None when there is none.

    None too when it covers more than half of the image or most of its middle: then the page itself is dark."""
    s = min(1.0, WORK / max(gray.shape))
    small = cv2.resize(gray, (max(8, round(gray.shape[1] * s)), max(8, round(gray.shape[0] * s))),
                       interpolation=cv2.INTER_AREA)
    k = max(3, round(0.012 * max(small.shape)) | 1)
    ink = (cv2.medianBlur(small, k) < darkest).astype(np.uint8)
    dark = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((k, k), np.uint8), borderType=cv2.BORDER_REPLICATE)
    count, labels = cv2.connectedComponents(dark, connectivity=4)
    if count < 2:
        return None
    rim = np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]])
    mask = np.isin(labels, np.unique(rim[rim > 0]))
    h, w = mask.shape
    if not mask.any() or mask.mean() > 0.5 or mask[h // 4 : -(h // 4), w // 4 : -(w // 4)].mean() > 0.1:
        return None
    return mask


def outside_page(gray: np.ndarray, boxes: np.ndarray, rows: np.ndarray | None = None) -> np.ndarray:
    """For each upright word box (x0, y0, x1, y1): True when it lies on the background or on a facing page's strip.
    ``rows``: the vertical centres of the words on the straightened page, when ``gray`` is skewed."""
    boxes = np.asarray(boxes, float).reshape(-1, 4)
    out = np.zeros(len(boxes), bool)
    if not len(boxes):
        return out
    row = (boxes[:, 1] + boxes[:, 3]) / 2 if rows is None else rows
    H, W = gray.shape[:2]
    left, right = 0.0, float(W)
    mask = dark_surround(gray)
    if mask is not None:
        sy, sx = mask.shape[0] / H, mask.shape[1] / W
        for i, (x0, y0, x1, y1) in enumerate(boxes):
            band = slice(int(max(0, y0) * sy), int(np.ceil(y1 * sy)) + 1)
            part = mask[band, int(max(0, x0) * sx) : int(np.ceil(x1 * sx)) + 1]
            out[i] = part.size > 0 and part.mean() >= 0.6
        side = mask[mask.shape[0] // 5 : -(mask.shape[0] // 5)].mean(axis=0) > 0.8  # columns that are background
        if side[0]:
            left = float(np.argmin(side)) / sx
        if side[-1]:
            right = float(len(side) - np.argmin(side[::-1])) / sx
    keep = np.flatnonzero(~out)
    for flip in (False, True):
        b = boxes[keep]
        near, far = (b[:, 0] - left, b[:, 2] - left) if not flip else (right - b[:, 2], right - b[:, 0])
        out[keep[_strip(near, far, b[:, 1], b[:, 3], row[keep], right - left, H)]] = True
    return out


def _strip(near: np.ndarray, far: np.ndarray, y0: np.ndarray, y1: np.ndarray, row: np.ndarray, width: float,
           height: float) -> np.ndarray:
    """Indexes of the words in a narrow column of cut-off lines; ``near`` and ``far`` count from that side, ``row`` is
    the vertical centre on the straightened page."""
    none = np.zeros(0, int)
    touch = np.flatnonzero((near <= EDGE * width) & (far <= STRIP * width))
    if len(touch) < 5:
        return none
    mid = (y0 + y1) / 2
    tall = float(np.median((y1 - y0)[touch]))
    if np.ptp(mid[touch]) < 0.3 * height:
        return none
    span = (mid > mid[touch].min() - tall) & (mid < mid[touch].max() + tall)
    # the fold and the page's own margin: an empty upright band next to the strip, over the rows the strip covers
    edges = np.sort(far[span & (far <= STRIP * width)])
    for cut in edges[::-1]:
        inside = span & (far <= cut)
        rest = span & ~inside
        if not rest.any() or near[rest].min() - cut < MARGIN * tall:
            continue
        # cut-off lines: most rows of the strip start at the side, and the page has text of its own beside them
        rows = len(np.unique(np.round(mid[inside] / (1.2 * tall))))
        if len(touch) < 0.5 * rows or rest.sum() < 2 * inside.sum():
            continue
        # a column of a tightly cropped table is level with the page's rows; a facing page's lines rarely are
        off = np.abs(row[inside][:, None] - row[rest])
        beside = np.where(off < tall, near[rest], np.inf).argmin(axis=1)  # the page's first word in the same row
        if (off[np.arange(len(off)), beside] <= LEVEL * tall).mean() < 0.8:
            return np.flatnonzero(inside)
    return none
