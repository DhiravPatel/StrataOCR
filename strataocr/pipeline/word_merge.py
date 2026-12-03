"""Merge detector boxes that are fragments of one word (ADR-0006 amendment 2; off by default, see there).

The word detector thresholds a probability map. On letterpress book scans one word can become several boxes
(Telugu/Malayalam aksharas set apart, broken glyphs), and each fragment is then read without its context. This joins
same-line boxes separated by less than ``max_gap`` x the smaller box height (or overlapping) before recognition.
Measured on real validation pages it did not help: the gaps inside letter-spaced words overlap the spaces between
words, so any useful threshold also joins real words. The fix went into detector training data instead; the option
stays (``PipelineConfig.word_merge_gap``, default None) to re-check future detectors with ``evaluate-pages --set``.
"""

from __future__ import annotations

import numpy as np

from strataocr.detection.geometry import order_clockwise
from strataocr.detection.postprocess import DetectedBox
from strataocr.pipeline.reading_order import Box, group_lines


def merge_word_fragments(boxes: list[DetectedBox], max_gap: float, min_v_overlap: float = 0.6) -> list[DetectedBox]:
    """Join same-line neighbours whose horizontal gap is < ``max_gap`` x the smaller height.

    Neighbours must overlap vertically by at least ``min_v_overlap`` of the smaller height (a detached vowel sign
    above or below a word, or the next line, is never joined). A negative gap (overlapping boxes) always qualifies
    when ``max_gap`` >= 0. The joined box is the axis-aligned union (boxes are near axis-aligned after deskew); its
    score is the width-weighted mean. Boxes that are not merged are returned unchanged.
    """
    if max_gap < 0:
        raise ValueError("max_gap must be >= 0")
    if len(boxes) < 2:
        return list(boxes)
    rects = [Box.of(b.polygon) for b in boxes]
    out: list[DetectedBox] = []
    for line in group_lines(rects):
        run: list[int] = []
        cur: Box | None = None
        for i in line.word_indices:  # sorted by x0
            r = rects[i]
            if cur is not None and run:
                last = rects[run[-1]]
                small = max(1e-6, min(r.h, last.h))
                v_ov = (min(r.y1, last.y1) - max(r.y0, last.y0)) / small
                if r.x0 - cur.x1 < max_gap * small and v_ov >= min_v_overlap:
                    run.append(i)
                    cur = cur.union(r)
                    continue
                out.append(_joined(boxes, rects, run, cur))
            run, cur = [i], r
        if run and cur is not None:
            out.append(_joined(boxes, rects, run, cur))
    return out


def _joined(boxes: list[DetectedBox], rects: list[Box], run: list[int], u: Box) -> DetectedBox:
    if len(run) == 1:
        return boxes[run[0]]
    widths = np.array([max(1e-6, rects[i].x1 - rects[i].x0) for i in run])
    score = float(np.average([boxes[i].score for i in run], weights=widths))
    poly = np.array([[u.x0, u.y0], [u.x1, u.y0], [u.x1, u.y1], [u.x0, u.y1]], dtype=np.float32)
    return DetectedBox(order_clockwise(poly), score)
