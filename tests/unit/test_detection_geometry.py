import json

import numpy as np
import pytest
import torch

from strataocr.detection.geometry import (
    covered_share,
    order_clockwise,
    polygon_area,
    polygon_iou,
    shrink_distance,
    unshrink,
)
from strataocr.detection.model import DetectorConfig, StrataDetNet
from strataocr.detection.postprocess import boxes_from_probability
from strataocr.evaluation.detection_metrics import DetectionAccumulator
from strataocr.training.detection import DetModelCfg, detection_loss, make_targets


def test_order_clockwise_from_top_left():
    pts = np.array([[10, 10], [0, 10], [0, 0], [10, 0]])
    assert order_clockwise(pts).tolist() == [[0, 0], [10, 0], [10, 10], [0, 10]]


def test_iou_and_area():
    a = np.array([[0, 0], [10, 0], [10, 10], [0, 10]], float)
    b = a + [5, 0]
    assert polygon_area(a) == 100
    assert polygon_iou(a, a) == pytest.approx(1.0)
    assert polygon_iou(a, b) == pytest.approx(50 / 150)
    assert polygon_iou(a, a + [100, 0]) == 0


@pytest.mark.parametrize("w,h", [(60, 12), (200, 30), (14, 10), (400, 400)])
def test_unshrink_inverts_shrink(w, h):
    d = shrink_distance(w, h, 0.6, 0.25)
    assert unshrink(w - 2 * d, h - 2 * d, 0.6, 0.25) == pytest.approx((w, h), abs=1e-3)


def test_targets_postprocess_round_trip(tiny_pages_dataset):
    cfg = DetModelCfg()
    acc = DetectionAccumulator()
    for line in (tiny_pages_dataset.parent / "test.jsonl").read_text("utf-8").splitlines():
        r = json.loads(line)
        h, w = (r["height"] + 31) // 32 * 32, (r["width"] + 31) // 32 * 32
        polys = [np.array(g["polygon"]) for g in r["regions"]]
        target, _ = make_targets(polys, [False] * len(polys), (h, w), cfg)
        boxes = boxes_from_probability(
            target,
            output_stride=2,
            scale=1.0,
            shrink_ratio=cfg.shrink_ratio,
            max_shrink_fraction=cfg.max_shrink_fraction,
        )
        acc.add(polys, [b.polygon for b in boxes])
    res = acc.result()
    assert res["f_score"] > 0.97
    assert res["mean_matched_iou"] > 0.85


def test_detection_metrics_matching():
    gt = [
        np.array([[0, 0], [10, 0], [10, 10], [0, 10]], float),
        np.array([[20, 0], [30, 0], [30, 10], [20, 10]], float),
    ]
    pred = [gt[0] + [1, 0], gt[0] + [2, 0], np.array([[50, 50], [60, 50], [60, 60], [50, 60]], float)]
    acc = DetectionAccumulator()
    acc.add(gt, pred)
    r = acc.result()
    assert (r["true_positives"], r["false_positives"], r["false_negatives"]) == (1, 2, 1)


def test_a_box_over_several_ignore_regions_is_not_a_false_positive():
    """page_boxes covers one unsure word with several rectangles."""
    def box(x0, x1):
        return np.array([[x0, 0], [x1, 0], [x1, 20], [x0, 20]], float)

    parts = [box(100, 140), box(140, 160), box(160, 200)]
    assert covered_share(box(100, 200), parts) == pytest.approx(1.0)
    assert covered_share(box(80, 180), parts) == pytest.approx(0.8)
    assert covered_share(box(0, 50), parts) == 0.0 and covered_share(box(0, 50), []) == 0.0
    acc = DetectionAccumulator()
    acc.add([box(0, 60)], [box(0, 60), box(100, 200), box(30, 130)], parts)
    r = acc.result()
    assert (r["true_positives"], r["false_positives"], r["false_negatives"]) == (1, 1, 0)


def test_detector_forward_and_loss_gradients():
    torch.manual_seed(0)
    m = StrataDetNet(DetectorConfig(channels=[8, 16, 24, 32, 48], fpn_channels=16))
    x = torch.rand(2, 1, 128, 96)
    out = m(x)
    assert out.shape == (2, 1, 64, 48)
    target = torch.zeros_like(out)
    target[..., 10:20, 10:30] = 1
    loss = detection_loss(out, target, torch.ones_like(out))
    loss.backward()
    assert torch.isfinite(loss)
    assert all(p.grad is not None for p in m.parameters())
    with pytest.raises(ValueError):
        m(torch.rand(1, 1, 100, 96))
