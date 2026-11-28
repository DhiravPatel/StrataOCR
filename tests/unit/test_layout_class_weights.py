"""T-052: inverse-sqrt-frequency class weights for tiny rare layout classes (opt-in, deterministic)."""

from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from strataocr.training.layout import LayoutTrainConfig, LayoutTrainer, class_weights_from_targets

CLASSES = ["paragraph", "title", "page_number", "figure"]


def cfg(**data):
    return LayoutTrainConfig.model_validate(
        {
            "task": "layout",
            "experiment": {"name": "weights-test", "seed": 1},
            "model": {"classes": CLASSES},
            "data": {"train_manifest": "x", "validation_manifest": "x", **data},
        }
    )


class FakeDS:
    """Targets with paragraph >> title >> page_number pixels; figure absent."""

    def __len__(self):
        return 4

    def __getitem__(self, key):
        t = np.zeros((40, 40), np.int64)
        t[:20, :] = 1  # paragraph: 800 px
        t[20:24, :20] = 2  # title: 80 px
        t[30, 30] = 3  # page_number: 1 px
        return torch.zeros(1), torch.from_numpy(t), torch.zeros(1)


def test_default_is_off_so_existing_configs_reproduce():
    assert cfg().data.class_weighting == "none"


def test_weights_follow_inverse_sqrt_frequency_with_cap():
    w = class_weights_from_targets(FakeDS(), cfg(class_weighting="inverse_sqrt_frequency", class_weight_cap=5.0))
    bg, para, title, pn, fig = w
    assert bg == 1.0 and fig == 1.0  # background is set by background_weight; absent classes stay neutral
    assert para == 1.0 and title == pytest.approx(np.sqrt(80 / 80))  # median of (800, 80, 1) is 80
    assert pn == 5.0  # sqrt(80 / 1) ~ 8.9, capped
    assert class_weights_from_targets(
        FakeDS(), cfg(class_weighting="inverse_sqrt_frequency")
    ) == class_weights_from_targets(FakeDS(), cfg(class_weighting="inverse_sqrt_frequency"))


def test_loss_applies_the_weights_to_cross_entropy():
    tr = object.__new__(LayoutTrainer)
    tr.cfg = cfg(class_weighting="inverse_sqrt_frequency", background_weight=0.4)
    tr.class_weights = [1.0, 1.0, 1.0, 7.0, 1.0]
    torch.manual_seed(0)
    logits = torch.randn(2, 5, 8, 8)
    target = torch.randint(0, 5, (2, 8, 8))
    expected_ce = F.cross_entropy(logits, target, weight=torch.tensor([0.4, 1.0, 1.0, 7.0, 1.0]))
    tr2 = object.__new__(LayoutTrainer)
    tr2.cfg, tr2.class_weights = tr.cfg, None
    diff = tr._loss(logits, target, None) - tr2._loss(logits, target, None)  # dice part identical
    ce_unweighted = F.cross_entropy(logits, target, weight=torch.tensor([0.4, 1.0, 1.0, 1.0, 1.0]))
    assert float(diff) == pytest.approx(float(expected_ce - ce_unweighted), abs=1e-6)


def test_class_mean_reduction_gives_every_present_class_equal_weight():
    tr = object.__new__(LayoutTrainer)
    tr.cfg, tr.class_weights = cfg(loss_reduction="class_mean", background_weight=1.0), None
    logits = torch.zeros(1, 5, 4, 4)
    logits[0, 1] = 5.0  # confidently predicts class 1 everywhere
    target = torch.ones(1, 4, 4, dtype=torch.long)
    target[0, 0, 0] = 3  # one tiny class-3 pixel, predicted wrongly
    ce_px = F.cross_entropy(logits, target, reduction="none")
    expected = (ce_px[target == 1].mean() + ce_px[target == 3].mean()) / 2
    tr_px = object.__new__(LayoutTrainer)
    tr_px.cfg, tr_px.class_weights = cfg(background_weight=1.0), None
    dice_only = tr_px._loss(logits, target, None) - F.cross_entropy(logits, target)
    assert float(tr._loss(logits, target, None) - dice_only) == pytest.approx(float(expected), abs=1e-5)
    # the single wrong pixel dominates far more under class_mean than under pixel_mean
    assert float(expected) > 5 * float(F.cross_entropy(logits, target))
    assert cfg().data.loss_reduction == "pixel_mean"  # default unchanged: existing configs reproduce


def test_pixel_plus_class_mean_is_the_average_of_both_reductions():
    torch.manual_seed(1)
    logits, target = torch.randn(2, 5, 6, 6), torch.randint(0, 5, (2, 6, 6))
    out = {}
    for mode in ("pixel_mean", "class_mean", "pixel_plus_class_mean"):
        tr = object.__new__(LayoutTrainer)
        tr.cfg, tr.class_weights = cfg(loss_reduction=mode), None
        out[mode] = float(tr._loss(logits, target, None))
    assert out["pixel_plus_class_mean"] == pytest.approx((out["pixel_mean"] + out["class_mean"]) / 2, abs=1e-5)


def test_class_mean_mix_interpolates_between_the_reductions():
    torch.manual_seed(2)
    logits, target = torch.randn(2, 5, 6, 6), torch.randint(0, 5, (2, 6, 6))

    def loss(**kw):
        tr = object.__new__(LayoutTrainer)
        tr.cfg, tr.class_weights = cfg(**kw), None
        return float(tr._loss(logits, target, None))

    px, cm = loss(loss_reduction="pixel_mean"), loss(loss_reduction="class_mean")
    mixed = loss(loss_reduction="pixel_plus_class_mean", class_mean_mix=0.2)
    assert mixed == pytest.approx(0.2 * cm + 0.8 * px, abs=1e-5)
    assert cfg().data.class_mean_mix == 0.5  # the evaluated 50/50 run stays reproducible


def test_validation_logs_per_class_f_as_scalars(monkeypatch):
    """T-052: a collapsing class must be visible in metrics.jsonl during training, not only after export."""
    import strataocr.training.layout as L

    res = {
        "precision": 0.9,
        "recall": 0.9,
        "f_score": 0.9,
        "small_text_recall": None,
        "per_class": {"paragraph": {"f_score": 0.95}, "page_number": {"f_score": 0.0}},
    }
    monkeypatch.setattr(L, "evaluate_layout_records", lambda *a, **k: dict(res))
    tr = object.__new__(LayoutTrainer)
    tr.cfg = cfg()
    tr.model = torch.nn.Linear(1, 1)
    tr.model_cfg = tr.val_root = tr.val_records = tr.device = None
    out = tr.validate()
    assert out["f_page_number"] == 0.0 and out["f_paragraph"] == 0.95
    logged = {k: v for k, v in out.items() if isinstance(v, (int, float))}  # what DetectionTrainer._eval logs
    assert "f_page_number" in logged and tr.model.training
