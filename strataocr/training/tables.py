"""Scratch training of StrataTableNet (Track A) on synthetic tables with per-cell (span) ground truth (T-038).

Reuses the detection trainer's loop (resume, NaN guard, interrupts, persistent workers, tracking, export).
Validation runs the *same* evaluator as the rule-based baseline (``evaluate_table_structure``) with the model
plugged in, and selects the best checkpoint by span-aware cell-structure F1.
"""

from __future__ import annotations

import math
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import numpy as np
import torch
import yaml
from pydantic import BaseModel, ConfigDict, Field
from torch.utils.data import Dataset

from strataocr.core.device import detect_device
from strataocr.core.env import git_commit, runtime_versions
from strataocr.core.errors import ValidationFailed
from strataocr.core.io import safe_join
from strataocr.data.manifest import load_manifest
from strataocr.data.validate import validate_dataset
from strataocr.preprocessing.input import read_gray
from strataocr.recognition.model import count_parameters
from strataocr.registry.checkpoint import export_artifact
from strataocr.registry.provenance import DatasetRef
from strataocr.synthetic.degrade import DegradationConfig, degrade
from strataocr.tables.evaluate import _deskew_from_gt, _transform, evaluate_table_structure, gt_tables
from strataocr.tables.learned import (
    ARCHITECTURE_NAME,
    ARCHITECTURE_VERSION,
    INIT_DETAIL,
    INIT_METHOD,
    INPUT_MULTIPLE,
    StrataTableNet,
    TableNetConfig,
    crop_geometry,
    gt_cell_boxes,
    prepare_crop,
    separator_loss,
    separator_targets,
    structure_from_maps,
)
from strataocr.training.config import ExperimentCfg, TrainingCfg
from strataocr.training.data import split_key
from strataocr.training.detection import DetectionTrainer, load_page_records
from strataocr.training.recognition import _lr_lambda, seed_everything


class _Cfg(BaseModel):
    model_config = ConfigDict(extra="forbid")


class TableModelCfg(_Cfg):
    family: str = "strataocr-table-split"
    version: str = Field("0.1.0", pattern=r"^\d+\.\d+\.\d+$")
    track: Literal["strataocr-scratch"] = "strataocr-scratch"
    initialization: Literal["random"] = "random"
    pretrained_weights: Literal[False] = False
    channels: list[int] = Field(default_factory=lambda: [24, 48, 96, 160, 224])
    fpn_channels: int = 64
    input_long_side: int = 512
    separator_px: float = 4.0


class TableDataCfg(_Cfg):
    train_manifest: str
    train_split: str = "train"
    validation_manifest: str
    validation_split: str = "validation"
    license_purpose: Literal["training-commercial", "training-research"] = "training-commercial"
    verify_images: bool = True
    batch_size: int = 8
    workers: int = 2
    max_samples: int | None = None
    margin_jitter: tuple[float, float] = (0.6, 1.8)
    scale_jitter: tuple[float, float] = (0.85, 1.0)
    augment_probability: float = 0.5


class TableTrainConfig(_Cfg):
    task: Literal["table"] = "table"
    experiment: ExperimentCfg
    model: TableModelCfg = TableModelCfg()
    data: TableDataCfg
    training: TrainingCfg = TrainingCfg()


def load_table_config(path: str | Path) -> TableTrainConfig:
    try:
        return TableTrainConfig.model_validate(yaml.safe_load(Path(path).read_text(encoding="utf-8")))
    except Exception as exc:
        raise ValidationFailed(f"invalid table config {path}: {exc}") from exc


class TableCropDataset(Dataset):
    """One item per GT table that has complete per-cell ground truth (``table_cell`` regions)."""

    def __init__(self, manifest: Path, split: str, cfg: TableTrainConfig, seed: int):
        self.root, recs = load_page_records(manifest, split)
        self.items = [(r, tid) for r in recs for tid, t in gt_tables(r).items() if t["cells_complete"]]
        if cfg.data.max_samples:
            self.items = self.items[: cfg.data.max_samples]
        if not self.items:
            raise ValidationFailed("no tables with per-cell ground truth in this split")
        self.cfg, self.seed, self.epoch = cfg, seed, 0
        m = cfg.model
        self.side = int(math.ceil(m.input_long_side / INPUT_MULTIPLE) * INPUT_MULTIPLE)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, key):
        i, epoch = split_key(key)
        epoch = self.epoch if epoch is None else epoch
        rec, tid = self.items[i]
        rng = np.random.default_rng([self.seed, epoch, i])
        gray = read_gray(safe_join(self.root, rec.image))
        gray, matrix = _deskew_from_gt(gray, rec)
        t = gt_tables(rec, matrix)[tid]
        boxes = []
        for _, _, g in t["words"]:
            p = _transform(g.polygon, matrix)
            boxes.append((p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max()))
        crop, med_h = crop_geometry(gray.shape[:2], t["box"], boxes)
        # Margin jitter: the real crop margin depends on how tightly the layout region hugs the text.
        k = rng.uniform(*self.cfg.data.margin_jitter)
        dx, dy = (k - 1) * med_h, (k - 1) * med_h
        crop = (max(0, int(crop[0] - dx)), max(0, int(crop[1] - dy)),
                min(gray.shape[1], int(crop[2] + dx)), min(gray.shape[0], int(crop[3] + dy)))
        long_side = int(self.cfg.model.input_long_side * rng.uniform(*self.cfg.data.scale_jitter))
        img, scale = prepare_crop(gray, crop, long_side)
        if self.cfg.data.augment_probability:
            img, _, _ = degrade(img, rng, DegradationConfig(probability=self.cfg.data.augment_probability,
                                                            max_ops=2), allow_geometric=False)
        canvas = np.ones((self.side, self.side), np.float32)
        h, w = min(img.shape[0], self.side), min(img.shape[1], self.side)
        canvas[:h, :w] = img[:h, :w]
        target = separator_targets(gt_cell_boxes(rec, tid, matrix), crop, scale, (self.side, self.side),
                                   self.cfg.model.separator_px)
        return torch.from_numpy(canvas)[None], torch.from_numpy(target), torch.zeros(1)


class TableTrainer(DetectionTrainer):
    task_name = "table"
    cfg: TableTrainConfig  # type: ignore[assignment]

    def _loss(self, logits, target, mask):  # noqa: ARG002
        return separator_loss(logits, target)

    def build(self) -> None:
        cfg = self.cfg
        seed_everything(cfg.experiment.seed)
        self.device_info = detect_device(cfg.training.device)
        self.device = self.device_info.selected
        if cfg.training.mixed_precision and self.device != "cuda":
            raise ValidationFailed("mixed_precision is only validated on CUDA")
        self.dataset_refs, self.reports = [], {}
        for manifest, split in ((cfg.data.train_manifest, cfg.data.train_split),
                                (cfg.data.validation_manifest, cfg.data.validation_split)):
            rep = validate_dataset(self._path(manifest), purpose=cfg.data.license_purpose,
                                   verify_images=cfg.data.verify_images)
            self.reports[f"{manifest}:{split}"] = rep.to_dict()
            if not rep.passed:
                raise ValidationFailed(f"dataset {manifest} failed validation (fail closed)")
            m = load_manifest(self._path(manifest))
            self.dataset_refs.append(DatasetRef(
                id=m.dataset.id, version=m.dataset.version, manifest_sha256=rep.manifest_sha256,
                splits_used={split: m.splits[split].sha256}, license_purpose=cfg.data.license_purpose,
                license_allowed=rep.license["allowed"], research_only=rep.license["research_only"]))
        mc = cfg.model
        self.model_cfg = TableNetConfig(channels=list(mc.channels), fpn_channels=mc.fpn_channels,
                                        input_long_side=mc.input_long_side, separator_px=mc.separator_px)
        torch.manual_seed(cfg.experiment.seed)
        self.model = StrataTableNet(self.model_cfg).to(self.device)
        self.train_ds = TableCropDataset(self._path(cfg.data.train_manifest), cfg.data.train_split, cfg,
                                         cfg.experiment.seed)
        self.val_records = []  # validation uses the full table evaluator (see validate)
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

    def structure_fn(self):
        model, device, cfg = self.model, self.device, self.model_cfg

        @torch.no_grad()
        def fn(gray, box, word_boxes, word_texts):
            crop, med_h = crop_geometry(gray.shape[:2], box, word_boxes)
            img, scale = prepare_crop(gray, crop, cfg.input_long_side)
            probs = torch.sigmoid(model(torch.from_numpy(img)[None, None].to(device)))[0].float().cpu().numpy()
            return structure_from_maps(probs, crop, scale, word_boxes, word_texts, med_h)

        return fn

    @torch.no_grad()
    def validate(self) -> dict:
        self.model.eval()
        r = evaluate_table_structure(self._path(self.cfg.data.validation_manifest), self.cfg.data.validation_split,
                                     structure_fn=self.structure_fn())
        self.model.train()
        return {"precision": r["cell_structure_precision"], "recall": r["cell_structure_accuracy"],
                "f_score": r["cell_structure_f1"], "small_text_recall": None,
                "table_structure_exact_accuracy": r["table_structure_exact_accuracy"],
                "span_cell_recall": r["span_cell_recall"], "tables": r["tables"]}

    def _export(self, duration: float) -> Path:
        from safetensors.torch import load_file

        best = load_file(str(self.run_dir / "checkpoints" / "best.safetensors"))
        version = f"{self.cfg.model.version}+{self.run_id}"
        out = self._path(self.cfg.experiment.artifact_root) / "models" / self.cfg.model.family / version
        prov = {
            "model_name": f"{self.cfg.model.family}-{self.cfg.experiment.name}", "model_family": self.cfg.model.family,
            "model_version": version, "task": "table", "track": "strataocr-scratch",
            "architecture": ARCHITECTURE_NAME, "architecture_version": ARCHITECTURE_VERSION,
            "initialization_method": INIT_METHOD, "initialization_detail": INIT_DETAIL,
            "pretrained_weights_used": False, "datasets": [r.model_dump() for r in self.dataset_refs],
            "training_config": self.config_dict, "training_config_sha256": self.config_sha,
            "git_commit": git_commit(), "seed": self.cfg.experiment.seed, "framework_versions": runtime_versions(),
            "device": self.device_info.to_dict(), "parameter_count": count_parameters(self.model),
            "created_at": datetime.now(UTC),
            "training_summary": {"run_id": self.run_id, "steps": self.step, "duration_seconds": round(duration, 1),
                                 "train_tables": len(self.train_ds),
                                 "best_step": (self.best_validation or {}).get("step")},
            "evaluation": {"validation": self.best_validation, "note": "validation split; not a held-out test result"},
            "research_only": any(r.research_only for r in self.dataset_refs),
            "smoke_test": self.cfg.experiment.smoke_test,
        }
        export_artifact(out, best, self.model_cfg.to_dict(), {}, prov)
        return out
