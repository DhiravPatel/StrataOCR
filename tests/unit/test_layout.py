import numpy as np
import pytest
import torch

from strataocr.evaluation.detection_metrics import DetectionAccumulator
from strataocr.layout.inference import regions_from_probs
from strataocr.layout.model import DEFAULT_CLASSES, LayoutConfig, StrataLayoutNet
from strataocr.synthetic.pages import PagesConfig, generate_pages
from strataocr.training.detection import load_page_records
from strataocr.training.layout import LayoutTrainer, block_regions, layout_target

CLASSES = list(DEFAULT_CLASSES)


@pytest.fixture(scope="module")
def layout_pages(tmp_path_factory):
    out = tmp_path_factory.mktemp("layout") / "lay"
    cfg = PagesConfig.model_validate({
        "seed": 21, "dataset": {"id": "lay-test", "name": "l", "description": "l"}, "output_dir": str(out),
        "languages": {"en": 1, "ta": 1}, "splits": {"train": 8}, "figure_probability": 0.6, "emit_blocks": True,
        "workers": 1,
    })
    return generate_pages(cfg, overwrite=True)


def test_blocks_have_reading_order_and_known_classes(layout_pages):
    _, recs = load_page_records(layout_pages, "train")
    for r in recs:
        blocks = [g for g in r.regions if g.level == "block"]
        assert blocks and sorted(b.order for b in blocks) == list(range(len(blocks)))
        assert {b.category for b in blocks} <= set(CLASSES)


def test_target_postprocess_round_trip(layout_pages):
    _, recs = load_page_records(layout_pages, "train")
    acc = DetectionAccumulator(0.5)
    for r in recs:
        scale = 768 / max(r.width, r.height)
        h, w = (round(r.height * scale) + 31) // 32 * 32, (round(r.width * scale) + 31) // 32 * 32
        gts = block_regions(r, CLASSES)
        probs = np.eye(len(CLASSES) + 1)[layout_target(gts, CLASSES, scale, (h, w))].transpose(2, 0, 1)
        preds = regions_from_probs(probs, CLASSES, scale=scale, image_size=(r.width, r.height), min_score=0)
        for c in CLASSES:
            acc.add([p for cat, p, _ in gts if cat == c], [np.array(x.polygon) for x in preds if x.category == c])
    res = acc.result()
    assert res["f_score"] > 0.95 and res["mean_matched_iou"] > 0.85


def test_layout_forward_and_loss():
    torch.manual_seed(0)
    m = StrataLayoutNet(LayoutConfig(channels=[8, 16, 24, 32, 48], fpn_channels=16))
    out = m(torch.rand(2, 1, 128, 96))
    assert out.shape == (2, len(CLASSES) + 1, 64, 48)
    target = torch.zeros(2, 64, 48, dtype=torch.long)
    target[:, 10:20, 5:30] = 3
    trainer = LayoutTrainer.__new__(LayoutTrainer)
    trainer.cfg = type("C", (), {"data": type("D", (), {"background_weight": 0.4, "loss_reduction": "pixel_mean"})()})()
    loss = trainer._loss(out, target, None)
    loss.backward()
    assert torch.isfinite(loss) and all(p.grad is not None for p in m.parameters())


def test_tiny_speckles_are_dropped_but_small_blocks_kept():
    """ADR-0015 am. 2026-12-06: 1-3 px components along block edges (receipt price columns) became `list` regions;
    the default minimum area (8 output px) drops them and keeps a page-number-sized block (3 x 4 px)."""
    from strataocr.layout.inference import MIN_AREA_PX

    assert MIN_AREA_PX == 8
    probs = np.zeros((len(CLASSES) + 1, 40, 40))
    probs[0] = 1.0
    li, pn = CLASSES.index("list") + 1, CLASSES.index("page_number") + 1
    probs[0, 5:25, 5:25], probs[li, 5:25, 5:25] = 0.0, 1.0  # a real list block
    probs[0, 10:12, 30], probs[li, 10:12, 30] = 0.0, 0.6  # a 2 px speckle
    probs[0, 33:36, 18:22], probs[pn, 33:36, 18:22] = 0.0, 0.9  # a small page number (12 px)
    regions = regions_from_probs(probs, CLASSES, scale=1.0, image_size=(80, 80))
    assert sorted(r.category for r in regions) == ["list", "page_number"]
    assert len(regions_from_probs(probs, CLASSES, scale=1.0, image_size=(80, 80), min_area_px=2)) == 3
