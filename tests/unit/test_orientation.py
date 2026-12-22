"""Page direction: a turn must beat the upright reading by ``orientation_margin`` (ADR-0043)."""

from __future__ import annotations

import threading
from types import SimpleNamespace

import numpy as np

from strataocr.pipeline.ocr import OCRPipeline, PipelineConfig


def _pick(scores: dict[int, float], **cfg) -> int:
    """Rotation chosen when the sample score of each clockwise turn is ``scores[k]``."""
    gray = np.zeros((40, 60), np.uint8)
    box = SimpleNamespace(polygon=np.array([[0, 0], [10, 0], [10, 4], [0, 4]], float))
    fake = SimpleNamespace(cfg=PipelineConfig(**cfg), _lock=threading.Lock(), _detect=lambda img: [box],
                           _sample_score=None)
    order = iter([0, 90, 180, 270])

    def score(img, bx):
        return scores[next(order)]

    fake._sample_score = score
    k, _, _ = OCRPipeline._orient(fake, gray, [box] * 3, {})
    return k


def test_a_near_tie_keeps_the_page_upright():
    assert _pick({0: 0.4814, 90: 0.1, 180: 0.4816, 270: 0.1}) == 0


def test_a_clearly_better_turn_is_taken():
    assert _pick({0: 0.40, 90: 0.1, 180: 0.75, 270: 0.1}) == 180
    assert _pick({0: 0.30, 90: 0.70, 180: 0.2, 270: 0.65}) == 90


def test_margin_zero_restores_the_old_rule():
    assert _pick({0: 0.4814, 90: 0.1, 180: 0.4816, 270: 0.1}, orientation_margin=0.0) == 180
