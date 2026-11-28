"""Scratch training of StrataDocNet on page-level document-type labels (Track A).

Labels come from the page manifest ``meta.layout`` mapped through ``LAYOUT_TO_DOC_CLASS`` (synthetic templates).
Reuses the detection trainer loop (resume, NaN guard, interrupts, tracking, export)."""

from __future__ import annotations

import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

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
from strataocr.data.manifest import load_manifest
from strataocr.data.validate import validate_dataset
from strataocr.document.classifier import (
    ARCHITECTURE_NAME,
    ARCHITECTURE_VERSION,
    DEFAULT_DOC_CLASSES,
    INIT_DETAIL,
    INIT_METHOD,
    LAYOUT_TO_DOC_CLASS,
    DocClassifierConfig,
    StrataDocNet,
    prepare_doc_page,
)
from strataocr.preprocessing.input import read_gray
from strataocr.recognition.model import count_parameters
from strataocr.registry.checkpoint import export_artifact
from strataocr.registry.provenance import DatasetRef
from strataocr.synthetic.degrade import DegradationConfig, degrade
from strataocr.training.config import ExperimentCfg, TrainingCfg
from strataocr.training.data import split_key
from strataocr.training.detection import DetectionTrainer, load_page_records
from strataocr.training.recognition import _lr_lambda, seed_everything


class _Cfg(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ClsModelCfg(_Cfg):
    family: str = "strataocr-doc-classifier"
    version: str = Field("0.1.0", pattern=r"^\d+\.\d+\.\d+$")
    track: Literal["strataocr-scratch"] = "strataocr-scratch"
    initialization: Literal["random"] = "random"
    pretrained_weights: Literal[False] = False
    classes: list[str] = Field(default_factory=lambda: list(DEFAULT_DOC_CLASSES))
    channels: list[int] = Field(default_factory=lambda: [16, 32, 64, 96, 128])
    input_side: int = 384
    dropout: float = 0.2


class ClsDataCfg(_Cfg):
    train_manifest: str
    train_split: str = "train"
    validation_manifest: str
    validation_split: str = "validation"
    license_purpose: Literal["training-commercial", "training-research"] = "training-commercial"
    verify_images: bool = True
    batch_size: int = 16
    workers: int = 0
    max_samples: int | None = None
    max_validation_pages: int | None = None
    augment_probability: float = 0.5


class ClsTrainConfig(_Cfg):
    task: Literal["classification"] = "classification"
    experiment: ExperimentCfg
    model: ClsModelCfg = ClsModelCfg()
    data: ClsDataCfg
    training: TrainingCfg = TrainingCfg()


def load_classification_config(path: str | Path) -> ClsTrainConfig:
    try:
        return ClsTrainConfig.model_validate(yaml.safe_load(Path(path).read_text(encoding="utf-8")))
    except Exception as exc:
        raise ValidationFailed(f"invalid classification config {path}: {exc}") from exc


def page_label(meta: dict, classes: list[str]) -> int:
    name = LAYOUT_TO_DOC_CLASS.get(str(meta.get("layout")))
    if name is None or name not in classes:
        raise ValidationFailed(f"page has no document-class label (layout={meta.get('layout')})")
    return classes.index(name)


class DocPageDataset(Dataset):
    def __init__(self, manifest: Path, split: str, cfg: ClsTrainConfig, seed: int, train: bool, limit: int | None):
        self.root, self.records = load_page_records(manifest, split, limit)
        self.cfg, self.seed, self.train, self.epoch = cfg, seed, train, 0
        self.labels = [page_label(r.meta, cfg.model.classes) for r in self.records]

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, key):
        i, epoch = split_key(key)
        epoch = self.epoch if epoch is None else epoch
        gray = read_gray(safe_join(self.root, self.records[i].image))
        x = prepare_doc_page(gray, self.cfg.model.input_side)
        if self.train and self.cfg.data.augment_probability:
            rng = np.random.default_rng([self.seed, epoch, i])
            x, _, _ = degrade(
                x,
                rng,
                DegradationConfig(probability=self.cfg.data.augment_probability, max_ops=2),
                allow_geometric=False,
            )
            x = np.ascontiguousarray(x, dtype=np.float32)
        return torch.from_numpy(x)[None], torch.tensor(self.labels[i]), torch.zeros(1)


class ClassificationTrainer(DetectionTrainer):
    task_name = "classification"
    cfg: ClsTrainConfig  # type: ignore[assignment]

    def _loss(self, logits, target, mask):  # noqa: ARG002
        return F.cross_entropy(logits, target, label_smoothing=0.05)

    def build(self) -> None:
        cfg = self.cfg
        seed_everything(cfg.experiment.seed)
        self.device_info = detect_device(cfg.training.device)
        self.device = self.device_info.selected
        self.dataset_refs, self.reports = [], {}
        for manifest, split in (
            (cfg.data.train_manifest, cfg.data.train_split),
            (cfg.data.validation_manifest, cfg.data.validation_split),
        ):
            rep = validate_dataset(
                self._path(manifest), purpose=cfg.data.license_purpose, verify_images=cfg.data.verify_images
            )
            self.reports[f"{manifest}:{split}"] = rep.to_dict()
            if not rep.passed:
                raise ValidationFailed(f"dataset {manifest} failed validation (fail closed)")
            m = load_manifest(self._path(manifest))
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
        self.model_cfg = DocClassifierConfig(
            classes=list(mc.classes), channels=list(mc.channels), input_side=mc.input_side, dropout=mc.dropout
        )
        torch.manual_seed(cfg.experiment.seed)
        self.model = StrataDocNet(self.model_cfg).to(self.device)
        self.train_ds = DocPageDataset(
            self._path(cfg.data.train_manifest),
            cfg.data.train_split,
            cfg,
            cfg.experiment.seed,
            True,
            cfg.data.max_samples,
        )
        self.val_ds = DocPageDataset(
            self._path(cfg.data.validation_manifest),
            cfg.data.validation_split,
            cfg,
            0,
            False,
            cfg.data.max_validation_pages,
        )
        self.val_records = self.val_ds.records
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
        res = evaluate_classifier(self.model, self.val_ds, self.device)
        self.model.train()
        # Keys expected by the shared trainer loop (best model = highest accuracy).
        return {
            **res,
            "precision": res["accuracy"],
            "recall": res["accuracy"],
            "f_score": res["accuracy"],
            "small_text_recall": None,
        }

    def _export(self, duration: float) -> Path:
        from safetensors.torch import load_file

        best = load_file(str(self.run_dir / "checkpoints" / "best.safetensors"))
        version = f"{self.cfg.model.version}+{self.run_id}"
        out = self._path(self.cfg.experiment.artifact_root) / "models" / self.cfg.model.family / version
        prov = {
            "model_name": f"{self.cfg.model.family}-{self.cfg.experiment.name}",
            "model_family": self.cfg.model.family,
            "model_version": version,
            "task": "classification",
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
def evaluate_classifier(model: StrataDocNet, ds: DocPageDataset, device: str, rows: list | None = None) -> dict:
    classes = model.cfg.classes
    conf = np.zeros((len(classes), len(classes)), int)
    for i in range(len(ds)):
        x, y, _ = ds[i]
        pred = int(model(x[None].to(device)).argmax(dim=1).item())
        conf[int(y), pred] += 1
        if rows is not None:  # per-sample results (report_version 2)
            rows.append({"id": ds.records[i].id, "label": classes[int(y)], "pred": classes[pred],
                         "correct": int(pred == int(y)), "n": 1})
    total = int(conf.sum())
    acc = float(np.trace(conf)) / total if total else 0.0
    per = {}
    for k, c in enumerate(classes):
        tp, fp, fn = conf[k, k], conf[:, k].sum() - conf[k, k], conf[k, :].sum() - conf[k, k]
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        per[c] = {"precision": round(float(p), 4), "recall": round(float(r), 4), "support": int(conf[k].sum())}
    return {
        "accuracy": round(acc, 6),
        "pages": total,
        "per_class": per,
        "confusion": conf.tolist(),
        "classes": list(classes),
    }
