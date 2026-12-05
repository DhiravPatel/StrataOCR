"""Scratch training of StrataLayoutNet (Track A). Reuses the detection trainer's loop (resume, NaN guard,
interrupts, tracking, export) with a layout dataset, loss, validation and artifact."""

from __future__ import annotations

import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from pydantic import BaseModel, ConfigDict, Field
from torch.utils.data import Dataset

from strataocr.core.device import detect_device
from strataocr.core.env import git_commit, runtime_versions
from strataocr.core.errors import ValidationFailed
from strataocr.core.io import safe_join
from strataocr.data.manifest import PageRecord, load_manifest
from strataocr.data.validate import validate_dataset
from strataocr.evaluation.detection_metrics import DetectionAccumulator
from strataocr.layout.inference import prepare_layout_page, regions_from_probs
from strataocr.layout.model import (
    ARCHITECTURE_NAME,
    ARCHITECTURE_VERSION,
    DEFAULT_CLASSES,
    INIT_DETAIL,
    INIT_METHOD,
    OUTPUT_STRIDE,
    LayoutConfig,
    StrataLayoutNet,
)
from strataocr.preprocessing.input import read_gray
from strataocr.recognition.model import count_parameters
from strataocr.registry.checkpoint import export_artifact
from strataocr.registry.provenance import DatasetRef
from strataocr.training.config import ExperimentCfg, TrainingCfg
from strataocr.training.data import split_key
from strataocr.training.detection import DetectionTrainer, load_page_records
from strataocr.training.recognition import _lr_lambda, seed_everything


class _Cfg(BaseModel):
    model_config = ConfigDict(extra="forbid")


class LayoutModelCfg(_Cfg):
    family: str = "strataocr-layout-seg"
    version: str = Field("0.1.0", pattern=r"^\d+\.\d+\.\d+$")
    track: Literal["strataocr-scratch"] = "strataocr-scratch"
    initialization: Literal["random"] = "random"
    pretrained_weights: Literal[False] = False
    classes: list[str] = Field(default_factory=lambda: list(DEFAULT_CLASSES))
    channels: list[int] = Field(default_factory=lambda: [24, 48, 96, 160, 224])
    fpn_channels: int = 64
    input_long_side: int = 768


class ManifestSplit(_Cfg):
    manifest: str
    split: str = "train"


class LayoutDataCfg(_Cfg):
    train_manifest: str
    train_split: str = "train"
    # More training data (validated and recorded like the main manifest), e.g. the 10-class set next to a 14-class set.
    extra_train: list[ManifestSplit] = Field(default_factory=list)
    validation_manifest: str
    validation_split: str = "validation"
    license_purpose: Literal["training-commercial", "training-research"] = "training-commercial"
    verify_images: bool = True
    scale_jitter: tuple[float, float] = (0.85, 1.1)
    batch_size: int = 8
    workers: int = 0
    max_samples: int | None = None
    max_validation_pages: int | None = 60
    background_weight: float = 0.4
    # T-052: tiny rare classes (page_number = 0.02% of foreground target pixels) get almost no cross-entropy gradient
    # with uniform weights, so whether they are learned at all depends on the training trajectory. With
    # "inverse_sqrt_frequency", class c gets weight sqrt(median_freq / freq_c), clipped to [1, class_weight_cap],
    # computed deterministically from the training targets of the first class_weight_pages pages (epoch 0).
    class_weighting: Literal["none", "inverse_sqrt_frequency"] = "none"
    class_weight_cap: float = Field(10.0, ge=1.0, le=100.0)
    class_weight_pages: int = Field(300, ge=1)
    # T-052: "class_mean" averages the cross-entropy within each class present in the batch, then over those classes, so
    # a 24-pixel page number weighs as much as a page of paragraph (with "pixel_mean" it is ~0.004% of the gradient).
    # "pixel_plus_class_mean" = average of both: big classes keep their gradient and every class gets a floor (a full
    # run with pure class_mean restored page_number but cost 0.12 overall F; see ADR-0015 update).
    loss_reduction: Literal["pixel_mean", "class_mean", "pixel_plus_class_mean"] = "pixel_mean"
    # Share of the class-mean term in "pixel_plus_class_mean" (0.5 = the plain average). Choose on VALIDATION only.
    class_mean_mix: float = Field(0.5, gt=0.0, lt=1.0)


class LayoutEvalCfg(_Cfg):
    iou_threshold: float = 0.5


class LayoutTrainConfig(_Cfg):
    task: Literal["layout"] = "layout"
    experiment: ExperimentCfg
    model: LayoutModelCfg = LayoutModelCfg()
    data: LayoutDataCfg
    training: TrainingCfg = TrainingCfg()
    evaluation: LayoutEvalCfg = LayoutEvalCfg()


def load_layout_config(path: str | Path) -> LayoutTrainConfig:
    try:
        return LayoutTrainConfig.model_validate(yaml.safe_load(Path(path).read_text(encoding="utf-8")))
    except Exception as exc:
        raise ValidationFailed(f"invalid layout config {path}: {exc}") from exc


def block_regions(rec: PageRecord, classes: list[str]) -> list[tuple[str, np.ndarray, int]]:
    """Ground-truth blocks of ``classes``. When the class set has ``signature`` (14-class taxonomy, ADR-0015 amendment
    2026-12-05), a block made only of ``signature`` words is a signature block, whatever older datasets called it
    (layout-r2 labels them ``paragraph``); 10-class models see the data exactly as before."""
    sig_blocks: set[str] = set()
    if "signature" in classes:
        cats: dict[str, set[str]] = {}
        for w in rec.regions:
            if w.level == "word" and w.group and w.category:
                cats.setdefault(w.group.split("-")[0], set()).add(w.category)
        sig_blocks = {k for k, c in cats.items() if c == {"signature"}}
    out = []
    for g in rec.regions:
        if g.level != "block":
            continue
        cat = "signature" if g.group in sig_blocks else g.category
        if cat in classes:
            out.append((cat, np.array(g.polygon, np.float64), g.order if g.order is not None else 0))
    return out


SHRINK_MIN = 3  # output px (stride 2): blocks at least this large get a 1-px separating gap


def layout_target(blocks, classes: list[str], scale: float, shape: tuple[int, int]) -> np.ndarray:
    """Class-index map at OUTPUT_STRIDE (0 = background). Larger blocks are painted first."""
    h, w = shape[0] // OUTPUT_STRIDE, shape[1] // OUTPUT_STRIDE
    target = np.zeros((h, w), np.uint8)  # fillPoly needs uint8; converted to int64 for the loss
    order = sorted(blocks, key=lambda b: -float(np.ptp(b[1][:, 0]) * np.ptp(b[1][:, 1])))
    for cat, poly, _ in order:
        q = poly * scale / OUTPUT_STRIDE
        x0, y0 = q.min(axis=0)
        x1, y1 = q.max(axis=0)
        if min(x1 - x0, y1 - y0) >= SHRINK_MIN:  # 1-px gap keeps touching blocks separable
            x0, y0, x1, y1 = x0 + 1, y0 + 1, x1 - 1, y1 - 1
        pts = np.round(np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])).astype(np.int32)
        cv2.fillPoly(target, [pts], classes.index(cat) + 1)
    return target


class LayoutPageDataset(Dataset):
    def __init__(self, manifest: Path, split: str, cfg: LayoutTrainConfig, seed: int,
                 extra: list[tuple[Path, str]] | None = None):
        self.root, self.records = load_page_records(manifest, split, cfg.data.max_samples)
        self.roots = [self.root] * len(self.records)
        for m, sp in extra or []:
            root, recs = load_page_records(m, sp, cfg.data.max_samples)
            self.records = [*self.records, *recs]
            self.roots += [root] * len(recs)
        self.cfg = cfg
        self.seed = seed
        self.epoch = 0

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, key):
        i, epoch = split_key(key)
        epoch = self.epoch if epoch is None else epoch
        r = self.records[i]
        gray = read_gray(safe_join(self.roots[i], r.image))
        rng = np.random.default_rng([self.seed, epoch, i])
        long_side = int(self.cfg.model.input_long_side * rng.uniform(*self.cfg.data.scale_jitter))
        long_side = max(64, long_side // 32 * 32)
        page, scale = prepare_layout_page(gray, long_side)
        # Fixed-size canvas so pages batch together; padding is white paper and background class.
        side = int(self.cfg.model.input_long_side * self.cfg.data.scale_jitter[1]) // 32 * 32 + 32
        canvas = np.ones((side, side), np.float32)
        canvas[: page.shape[0], : page.shape[1]] = page
        target = layout_target(block_regions(r, self.cfg.model.classes), self.cfg.model.classes, scale, (side, side))
        return torch.from_numpy(canvas)[None], torch.from_numpy(target.astype(np.int64)), torch.zeros(1)


def class_weights_from_targets(ds: LayoutPageDataset, cfg: LayoutTrainConfig) -> list[float]:
    """Per-class CE weights (index 0 = background, overwritten by background_weight in the loss)."""
    n_cls = len(cfg.model.classes) + 1
    counts = np.zeros(n_cls, np.float64)
    for i in range(min(len(ds), cfg.data.class_weight_pages)):
        _, t, _ = ds[(i, 0)]
        counts += np.bincount(t.numpy().ravel(), minlength=n_cls)[:n_cls]
    fg = counts[1:]
    present = fg > 0
    weights = np.ones(n_cls)
    if present.any():
        med = float(np.median(fg[present]))
        w = np.sqrt(med / np.where(present, fg, med))
        weights[1:] = np.clip(w, 1.0, cfg.data.class_weight_cap)
    return [round(float(x), 4) for x in weights]


class LayoutTrainer(DetectionTrainer):
    task_name = "layout"
    cfg: LayoutTrainConfig  # type: ignore[assignment]

    class_weights: list[float] | None = None

    def _loss(self, logits, target, mask):  # noqa: ARG002 - mask unused (no ignore regions for layout)
        if self.class_weights is not None:
            weights = torch.tensor(self.class_weights, device=logits.device, dtype=logits.dtype)
        else:
            weights = torch.ones(logits.shape[1], device=logits.device)
        weights[0] = self.cfg.data.background_weight
        mode = self.cfg.data.loss_reduction
        if mode in ("class_mean", "pixel_plus_class_mean"):
            ce_px = F.cross_entropy(logits, target, reduction="none")
            classes_present = [c for c in range(logits.shape[1]) if bool((target == c).any())]
            ce_class = torch.stack([ce_px[target == c].mean() * weights[c] for c in classes_present]).mean()
            if mode == "class_mean":
                ce = ce_class
            else:
                mix = self.cfg.data.class_mean_mix
                ce = mix * ce_class + (1 - mix) * F.cross_entropy(logits, target, weight=weights)
        else:
            ce = F.cross_entropy(logits, target, weight=weights)
        probs = torch.softmax(logits, dim=1)
        onehot = F.one_hot(target, logits.shape[1]).permute(0, 3, 1, 2).float()
        inter = (probs * onehot)[:, 1:].sum(dim=(0, 2, 3))
        denom = (probs + onehot)[:, 1:].sum(dim=(0, 2, 3))
        present = onehot[:, 1:].sum(dim=(0, 2, 3)) > 0
        dice = 1 - (2 * inter + 1) / (denom + 1)
        return ce + (dice[present].mean() if present.any() else 0.0)

    def build(self) -> None:
        cfg = self.cfg
        seed_everything(cfg.experiment.seed)
        self.device_info = detect_device(cfg.training.device)
        self.device = self.device_info.selected
        if cfg.training.mixed_precision and self.device != "cuda":
            raise ValidationFailed("mixed_precision is only validated on CUDA")
        self.dataset_refs, self.reports = [], {}
        for manifest, split in (
            (cfg.data.train_manifest, cfg.data.train_split),
            *((e.manifest, e.split) for e in cfg.data.extra_train),
            (cfg.data.validation_manifest, cfg.data.validation_split),
        ):
            rep = validate_dataset(
                self._path(manifest), purpose=cfg.data.license_purpose, verify_images=cfg.data.verify_images
            )
            self.reports[f"{manifest}:{split}"] = rep.to_dict()
            if not rep.passed:
                raise ValidationFailed(
                    f"dataset {manifest} failed validation (fail closed): "
                    + "; ".join(f"{i.code}: {i.message}" for i in rep.errors[:8])
                )
            m = load_manifest(self._path(manifest))
            if "layout" not in [t.value for t in m.tasks]:
                raise ValidationFailed(f"dataset {manifest} is not declared for the layout task")
            self.dataset_refs.append(
                DatasetRef(
                    id=m.dataset.id,
                    version=m.dataset.version,
                    manifest_sha256=rep.manifest_sha256,
                    splits_used={split: m.splits[split].sha256},
                    license_purpose=cfg.data.license_purpose,
                    license_allowed=rep.license["allowed"],
                    research_only=rep.license["research_only"],
                )
            )
        mc = cfg.model
        self.model_cfg = LayoutConfig(
            classes=list(mc.classes),
            channels=list(mc.channels),
            fpn_channels=mc.fpn_channels,
            input_long_side=mc.input_long_side,
        )
        torch.manual_seed(cfg.experiment.seed)
        self.model = StrataLayoutNet(self.model_cfg).to(self.device)
        self.train_ds = LayoutPageDataset(
            self._path(cfg.data.train_manifest), cfg.data.train_split, cfg, cfg.experiment.seed,
            extra=[(self._path(e.manifest), e.split) for e in cfg.data.extra_train],
        )
        self.class_weights = (class_weights_from_targets(self.train_ds, cfg) if cfg.data.class_weighting != "none"
                              else None)
        self.val_root, self.val_records = load_page_records(
            self._path(cfg.data.validation_manifest), cfg.data.validation_split, cfg.data.max_validation_pages
        )
        steps_per_epoch = max(1, len(self.train_ds) // cfg.data.batch_size)
        self.total_steps = cfg.training.max_steps or steps_per_epoch * cfg.training.epochs
        t = cfg.training
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=t.learning_rate, weight_decay=t.weight_decay)
        self.sched = torch.optim.lr_scheduler.LambdaLR(self.opt, _lr_lambda(cfg, self.total_steps))  # type: ignore[arg-type]
        self.step, self.epoch, self.batch_in_epoch = 0, 0, 0
        self.best_metric = None
        self.best_validation = None
        self.last_eval_step = -1
        self.elapsed_before = 0.0
        self.t0 = time.time()

    @torch.no_grad()
    def validate(self) -> dict:
        self.model.eval()
        res = evaluate_layout_records(
            self.model, self.model_cfg, self.val_root, self.val_records, self.device, self.cfg.evaluation.iou_threshold
        )
        self.model.train()
        # Per-class F as scalars so metrics.jsonl shows a class collapsing during training (T-052: RC1 lost
        # page_number while the aggregate F looked fine). Classes absent from the validation pages are omitted.
        res.update({f"f_{c}": v["f_score"] for c, v in res.get("per_class", {}).items()})
        return res

    def _export(self, duration: float) -> Path:
        from safetensors.torch import load_file

        best = load_file(str(self.run_dir / "checkpoints" / "best.safetensors"))
        version = f"{self.cfg.model.version}+{self.run_id}"
        out = self._path(self.cfg.experiment.artifact_root) / "models" / self.cfg.model.family / version
        prov = {
            "model_name": f"{self.cfg.model.family}-{self.cfg.experiment.name}",
            "model_family": self.cfg.model.family,
            "model_version": version,
            "task": "layout",
            "track": "strataocr-scratch",
            "architecture": ARCHITECTURE_NAME,
            "architecture_version": ARCHITECTURE_VERSION,
            "initialization_method": INIT_METHOD,
            "initialization_detail": INIT_DETAIL,
            "pretrained_weights_used": False,
            "datasets": [r.model_dump() for r in self.dataset_refs],
            "training_config": self.config_dict,
            "training_config_sha256": self.config_sha,
            "git_commit": git_commit(),
            "seed": self.cfg.experiment.seed,
            "framework_versions": runtime_versions(),
            "device": self.device_info.to_dict(),
            "parameter_count": count_parameters(self.model),
            "created_at": datetime.now(UTC),
            "training_summary": {
                "class_weights": (dict(zip(["background", *self.cfg.model.classes], self.class_weights, strict=True))
                                  if self.class_weights is not None else None),
                "run_id": self.run_id,
                "steps": self.step,
                "duration_seconds": round(duration, 1),
                "train_pages": len(self.train_ds),
                "best_step": (self.best_validation or {}).get("step"),
            },
            "evaluation": {"validation": self.best_validation, "note": "validation split; not a held-out test result"},
            "research_only": any(r.research_only for r in self.dataset_refs),
            "smoke_test": self.cfg.experiment.smoke_test,
        }
        export_artifact(out, best, self.model_cfg.to_dict(), {}, prov)
        return out


@torch.no_grad()
def evaluate_layout_records(
    model: StrataLayoutNet, cfg: LayoutConfig, root: Path, records: list[PageRecord], device: str, iou: float = 0.5,
    rows: list | None = None,
) -> dict:
    """Class-aware region matching (IoU >= iou within the same class). Micro P/R/F over all classes + per class."""
    per_class = {c: DetectionAccumulator(iou) for c in cfg.classes}
    agnostic = DetectionAccumulator(iou)
    t0 = time.time()
    for r in records:
        gray = read_gray(safe_join(root, r.image))
        page, scale = prepare_layout_page(gray, cfg.input_long_side)
        probs = torch.softmax(model(torch.from_numpy(page)[None, None].to(device)), dim=1)[0].float().cpu().numpy()
        preds = regions_from_probs(probs, cfg.classes, scale=scale, image_size=(r.width, r.height))
        gts = block_regions(r, cfg.classes)
        page_counts = {}
        for c in cfg.classes:
            page_counts[c] = per_class[c].add(
                [p for cat, p, _ in gts if cat == c], [np.array(x.polygon) for x in preds if x.category == c]
            )
        ag = agnostic.add([p for _, p, _ in gts], [np.array(x.polygon) for x in preds])
        if rows is not None:  # per-sample counts (report_version 2)
            rows.append({"id": r.id, "tp": sum(v["tp"] for v in page_counts.values()),
                         "fp": sum(v["fp"] for v in page_counts.values()),
                         "fn": sum(v["fn"] for v in page_counts.values()),
                         "ag_tp": ag["tp"], "ag_fp": ag["fp"], "ag_fn": ag["fn"],
                         "per_class": {c: [v["tp"], v["fp"], v["fn"]] for c, v in page_counts.items()
                                       if v["tp"] + v["fp"] + v["fn"]}})
    tp = sum(a.tp for a in per_class.values())
    fp = sum(a.fp for a in per_class.values())
    fn = sum(a.fn for a in per_class.values())
    p = tp / (tp + fp) if tp + fp else 0.0
    rr = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * rr / (p + rr) if p + rr else 0.0
    classes = {c: a.result() for c, a in per_class.items() if a.tp + a.fn + a.fp}
    macro = [v["f_score"] for v in classes.values() if v["true_positives"] + v["false_negatives"] > 0]
    return {
        "iou_threshold": iou,
        "precision": round(p, 6),
        "recall": round(rr, 6),
        "f_score": round(f, 6),
        "macro_f_score": round(float(np.mean(macro)), 6) if macro else 0.0,
        "class_agnostic_f_score": agnostic.result()["f_score"],
        "small_text_recall": None,
        "per_class": classes,
        "pages": len(records),
        "seconds_per_page": round((time.time() - t0) / max(1, len(records)), 4),
    }
