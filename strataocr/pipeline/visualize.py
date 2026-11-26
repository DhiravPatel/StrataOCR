"""Render OCR results (word/line/block polygons with reading order) onto the page image for review."""

from __future__ import annotations

import cv2
import numpy as np

from strataocr.pipeline.schema import Page


def draw_page(
    gray: np.ndarray,
    page: Page,
    *,
    words: bool = True,
    lines: bool = True,
    blocks: bool = True,
    low_conf_color=(0, 0, 255),
) -> np.ndarray:
    img = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR) if gray.ndim == 2 else gray.copy()
    for b in page.blocks:
        if blocks:
            cv2.polylines(img, [np.array(b.polygon, np.int32)], True, (255, 140, 0), 2)
            x, y = map(int, b.polygon[0])
            cv2.putText(
                img,
                f"B{b.reading_order}",
                (x, max(12, y - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 140, 0),
                1,
                cv2.LINE_AA,
            )
        for ln in b.lines:
            if lines:
                cv2.polylines(img, [np.array(ln.polygon, np.int32)], True, (0, 170, 0), 1)
            if words:
                for w in ln.words:
                    color = low_conf_color if w.score < 0.6 else (200, 0, 200)
                    cv2.polylines(img, [np.array(w.polygon, np.int32)], True, color, 1)
    return img
