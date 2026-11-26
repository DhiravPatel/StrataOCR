"""Turn a shrunk-region probability map into scored word polygons in original-image coordinates."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from strataocr.detection.geometry import order_clockwise, unshrink


@dataclass
class DetectedBox:
    polygon: np.ndarray  # (4, 2) float, clockwise from top-left, original image pixels
    score: float  # mean probability inside the shrunk region (raw, uncalibrated)


def boxes_from_probability(
    prob: np.ndarray,
    *,
    output_stride: int,
    scale: float,
    shrink_ratio: float,
    max_shrink_fraction: float,
    threshold: float = 0.3,
    box_threshold: float = 0.5,
    min_size: float = 2.0,
    max_candidates: int = 3000,
    image_size: tuple[int, int] | None = None,
) -> list[DetectedBox]:
    """prob: (h, w) map at ``output_stride`` of the resized input. ``scale`` = resized / original."""
    binary = (prob > threshold).astype(np.uint8)
    contours, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    out: list[DetectedBox] = []
    for cnt in contours[:max_candidates]:
        if len(cnt) < 3:
            continue
        (cx, cy), (w, h), angle = cv2.minAreaRect(cnt)
        if min(w, h) < 1:
            continue
        x, y, bw, bh = cv2.boundingRect(cnt)
        mask = np.zeros((bh, bw), np.uint8)
        cv2.fillPoly(mask, [cnt.reshape(-1, 2) - [x, y]], 1)
        score = float(prob[y : y + bh, x : x + bw][mask.astype(bool)].mean())
        if score < box_threshold:
            continue
        # Shrunk region in input-pixel units, then invert the shrink rule.
        f = output_stride
        ws, hs = w * f, h * f  # empirically unbiased (tests/unit/test_detection_geometry.py)
        wo, ho = unshrink(ws, hs, shrink_ratio, max_shrink_fraction)
        if min(wo, ho) < min_size * f:
            continue
        pts = cv2.boxPoints(((cx * f, cy * f), (wo, ho), angle)) / scale
        if image_size is not None:
            pts[:, 0] = np.clip(pts[:, 0], 0, image_size[0])
            pts[:, 1] = np.clip(pts[:, 1], 0, image_size[1])
        out.append(DetectedBox(order_clockwise(pts), score))
    return out
