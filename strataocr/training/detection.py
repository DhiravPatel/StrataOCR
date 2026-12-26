"""Scratch training of StrataDetNet (Track A): data, targets, loss, trainer."""

from __future__ import annotations

import json
import time
from collections.abc import Iterable, Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
import psutil
import torch
import torch.nn.functional as F
import yaml
from pydantic import BaseModel, ConfigDict, Field
from torch.utils.data import DataLoader, Dataset

from strataocr.core.device import detect_device
from strataocr.core.env import one_commit, run_commits, runtime_versions
from strataocr.core.errors import ValidationFailed
from strataocr.core.hashing import sha256_json
from strataocr.core.io import atomic_write_json, safe_join
from strataocr.data.manifest import PageRecord, load_manifest, manifest_data_root
from strataocr.data.validate import ValidationReport
from strataocr.data.validation_memory import StartChecks
from strataocr.detection.geometry import polygon_area, rect_of, shrink_distance
from strataocr.detection.inference import prepare_page
from strataocr.detection.model import (
    ARCHITECTURE_NAME,
    ARCHITECTURE_VERSION,
    INIT_DETAIL,
    INIT_METHOD,
    OUTPUT_STRIDE,
    DetectorConfig,
    StrataDetNet,
)
from strataocr.detection.postprocess import boxes_from_probability
from strataocr.evaluation.detection_metrics import DetectionAccumulator
from strataocr.preprocessing.input import read_gray
from strataocr.recognition.model import count_parameters
from strataocr.registry.checkpoint import export_artifact, load_training_state, save_training_state, save_weights
from strataocr.registry.provenance import DatasetRef
from strataocr.training.config import ExperimentCfg, TrainingCfg
from strataocr.training.data import EpochKeyedBatches, split_key
from strataocr.training.recognition import _lr_lambda, _StopFlag, best_validation_of, seed_everything
from strataocr.training.tracker import ExperimentTracker


class _Cfg(BaseModel):
    model_config = ConfigDict(extra="forbid")


class DetModelCfg(_Cfg):
    family: str = "strataocr-detection-seg"
    version: str = Field("0.1.0", pattern=r"^\d+\.\d+\.\d+$")
    track: Literal["strataocr-scratch"] = "strataocr-scratch"
    initialization: Literal["random"] = "random"
    pretrained_weights: Literal[False] = False
    channels: list[int] = Field(default_factory=lambda: [24, 48, 96, 160, 224])
    fpn_channels: int = 64
    shrink_ratio: float = 0.6
    max_shrink_fraction: float = 0.25


class DetDataCfg(_Cfg):
    train_manifest: str
    train_split: str = "train"
    # Additional training datasets (their train_split), concatenated after train_manifest (T-062 book print). Empty
    # = left out of the recorded config, so earlier recipes keep their config hash.
    extra_train_manifests: list[str] = Field(default_factory=list)
    validation_manifest: str
    validation_split: str = "validation"
    license_purpose: Literal["training-commercial", "training-research"] = "training-commercial"
    verify_images: bool = True
    crop_size: int = 512
    scale_range: tuple[float, float] = (0.75, 1.25)
    batch_size: int = 8
    workers: int = 0
    max_samples: int | None = None
    max_validation_pages: int | None = 50
    # Share of training crops turned by 90 degrees (half each way), so the detector learns sideways words (T-097). 0 =
    # off, no RNG draw, and left out of the recorded config.
    rotate90_probability: float = Field(default=0.0, ge=0.0, le=1.0)
    # Pages with a longer side are first brought to this size, as the detector sees them at inference
    # (evaluation.max_side); scale_range comes on top. Needed for real scans, whose letters are about twice as large
    # as those of the synthetic pages. None = off, left out of the recorded config.
    page_max_side: int | None = Field(default=None, ge=256)


class DetEvalCfg(_Cfg):
    iou_threshold: float = 0.5
    max_side: int = 1280
    threshold: float = 0.3
    box_threshold: float = 0.5


class DetectionTrainConfig(_Cfg):
    task: Literal["detection"] = "detection"
    experiment: ExperimentCfg
    model: DetModelCfg = DetModelCfg()
    data: DetDataCfg
    training: TrainingCfg = TrainingCfg()
    evaluation: DetEvalCfg = DetEvalCfg()


def load_detection_config(path: str | Path) -> DetectionTrainConfig:
    try:
        return DetectionTrainConfig.model_validate(yaml.safe_load(Path(path).read_text(encoding="utf-8")))
    except Exception as exc:
        raise ValidationFailed(f"invalid detection config {path}: {exc}") from exc


def load_page_records(manifest_path: Path, split: str, limit: int | None = None) -> tuple[Path, list[PageRecord]]:
    m = load_manifest(manifest_path)
    if m.annotation.format != "strata-pages-jsonl":
        raise ValidationFailed("detection training requires a strata-pages-jsonl dataset")
    root = manifest_data_root(manifest_path, m)
    recs = []
    with open(safe_join(root, m.splits[split].annotations), encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                recs.append(PageRecord.model_validate(json.loads(line)))
                if limit and len(recs) >= limit:
                    break
    return root, recs


def make_targets(polys: list[np.ndarray], ignore: list[bool], size: tuple[int, int], cfg: DetModelCfg):
    """Return (target, mask) at OUTPUT_STRIDE for an input of ``size`` (h, w)."""
    h, w = size[0] // OUTPUT_STRIDE, size[1] // OUTPUT_STRIDE
    target = np.zeros((h, w), np.float32)
    mask = np.ones((h, w), np.float32)
    for poly, ig in zip(polys, ignore, strict=True):
        scaled = (poly / OUTPUT_STRIDE).astype(np.int32)
        if ig:
            cv2.fillPoly(mask, [scaled], 0.0)
            continue
        (cx, cy), (rw, rh), ang = rect_of(poly)
        d = shrink_distance(rw, rh, cfg.shrink_ratio, cfg.max_shrink_fraction)
        sw, sh = rw - 2 * d, rh - 2 * d
        if min(sw, sh) < OUTPUT_STRIDE:  # too small to represent: don't train on it either way
            cv2.fillPoly(mask, [scaled], 0.0)
            continue
        pts = cv2.boxPoints(((cx, cy), (sw, sh), ang)) / OUTPUT_STRIDE
        cv2.fillPoly(target, [np.round(pts).astype(np.int32)], 1.0)
    return target, mask


def turn_crop(crop: np.ndarray, polys: list[np.ndarray], *, up: bool) -> tuple[np.ndarray, list[np.ndarray]]:
    """Turn a square crop and its word polygons by 90 degrees, so that horizontal text runs up (or down) the page."""
    c = crop.shape[0]
    turned = [np.stack([p[:, 1], c - p[:, 0]] if up else [c - p[:, 1], p[:, 0]], axis=1) for p in polys]
    return np.rot90(crop, 1 if up else -1).copy(), turned


class DetPageDataset(Dataset):
    def __init__(self, manifest: Path, split: str, cfg: DetectionTrainConfig, seed: int,
                 extra: tuple[Path, ...] = ()):
        self.items: list[tuple[Path, PageRecord]] = []
        for m in (manifest, *extra):  # max_samples applies per dataset
            root, recs = load_page_records(m, split, cfg.data.max_samples)
            self.items += [(root, r) for r in recs]
        self.cfg = cfg
        self.seed = seed
        self.epoch = 0

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, key):
        i, epoch = split_key(key)
        epoch = self.epoch if epoch is None else epoch
        root, r = self.items[i]
        gray = cv2.imread(str(safe_join(root, r.image)), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise ValidationFailed(f"cannot decode page {r.id}")
        rng = np.random.default_rng([self.seed, epoch, i])
        s = rng.uniform(*self.cfg.data.scale_range)
        if self.cfg.data.page_max_side:
            s *= min(1.0, self.cfg.data.page_max_side / max(gray.shape))
        img = cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
        polys = [np.array(reg.polygon, np.float64) * s for reg in r.regions if reg.level == "word"]
        ign = [reg.ignore for reg in r.regions if reg.level == "word"]
        c = self.cfg.data.crop_size
        h, w = img.shape
        words = [p for p, g in zip(polys, ign, strict=True) if not g]  # ignore regions teach nothing
        if words and rng.random() < 0.8:
            cx, cy = words[int(rng.integers(0, len(words)))].mean(axis=0)
            x0 = int(np.clip(cx - rng.uniform(0, c), 0, max(0, w - c)))
            y0 = int(np.clip(cy - rng.uniform(0, c), 0, max(0, h - c)))
        else:
            x0 = int(rng.integers(0, max(1, w - c + 1)))
            y0 = int(rng.integers(0, max(1, h - c + 1)))
        crop = np.full((c, c), 255, np.uint8)
        part = img[y0 : y0 + c, x0 : x0 + c]
        crop[: part.shape[0], : part.shape[1]] = part
        out_polys, out_ign = [], []
        for p, g in zip(polys, ign, strict=True):
            q = p - [x0, y0]
            if q[:, 0].max() < 0 or q[:, 1].max() < 0 or q[:, 0].min() > c or q[:, 1].min() > c:
                continue
            clipped = np.clip(q, 0, c)
            frac = polygon_area(clipped) / max(polygon_area(q), 1e-6)
            out_polys.append(clipped)
            out_ign.append(g or frac < 0.6)
        if self.cfg.data.rotate90_probability and rng.random() < self.cfg.data.rotate90_probability:
            crop, out_polys = turn_crop(crop, out_polys, up=bool(rng.random() < 0.5))
        target, mask = make_targets(out_polys, out_ign, (c, c), self.cfg.model)
        x = torch.from_numpy(crop.astype(np.float32) / 255.0)[None]
        return x, torch.from_numpy(target)[None], torch.from_numpy(mask)[None]


def detection_loss(logits: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, neg_ratio: float = 3.0):
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none") * mask
    pos = (target > 0.5) & (mask > 0)
    neg = (target <= 0.5) & (mask > 0)
    n_pos = int(pos.sum())
    n_neg = min(int(neg.sum()), max(int(n_pos * neg_ratio), 256))
    neg_loss = torch.topk(bce[neg], n_neg).values if n_neg > 0 else bce.new_zeros(0)
    l_bce = (bce[pos].sum() + neg_loss.sum()) / (n_pos + n_neg + 1e-6)
    prob = torch.sigmoid(logits) * mask
    dice = 1 - (2 * (prob * target).sum() + 1) / (prob.sum() + (target * mask).sum() + 1)
    return l_bce + dice


class DetectionTrainer:
    task_name = "detection"
    # Subclasses (layout, classification) swap in their own model/config/dataset types.
    model: Any
    model_cfg: Any
    train_ds: Any
    reports: dict[str, dict[str, Any]]

    def _loss(self, logits: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return detection_loss(logits, target, mask)

    def __init__(self, cfg: DetectionTrainConfig, *, repo_root: Path | None = None, run_dir: Path | None = None,
                 full_validation: bool = False):
        """``full_validation``: see ``RecognitionTrainer``."""
        self.cfg = cfg
        self.full_validation = full_validation
        self.root = repo_root or Path.cwd()
        self.config_dict = cfg.model_dump(mode="json")
        if not self.config_dict.get("data", {}).get("extra_train_manifests", True):
            del self.config_dict["data"]["extra_train_manifests"]  # unset: keep earlier recipes' config hash
        if not self.config_dict.get("data", {}).get("rotate90_probability", True):
            del self.config_dict["data"]["rotate90_probability"]
        if self.config_dict.get("data", {}).get("page_max_side", 0) is None:
            del self.config_dict["data"]["page_max_side"]
        self.config_sha = sha256_json(self.config_dict)
        stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
        self.run_id = run_dir.name if run_dir else f"{cfg.experiment.name}-{stamp}"
        self.run_dir = run_dir or (self.root / cfg.experiment.output_dir / cfg.experiment.name / self.run_id)

    def _path(self, p: str) -> Path:
        return (self.root / p).resolve()

    def _validated(self, sources: Iterable[tuple[str, str]]) -> Iterator[tuple[str, str, ValidationReport]]:
        """Check the dataset of each (manifest, split) and record its report. The caller refuses one that failed."""
        sources = list(sources)
        d = self.cfg.data
        checks = StartChecks([self._path(m) for m, _ in sources], purpose=d.license_purpose,
                             verify_images=d.verify_images, full=self.full_validation,
                             artifacts=self._path(self.cfg.experiment.artifact_root))
        for manifest, split in sources:
            report, check = checks.check(self._path(manifest))
            self.reports[f"{manifest}:{split}"] = {**report.to_dict(), "check": check}
            yield manifest, split, report

    def build(self) -> None:
        cfg = self.cfg
        seed_everything(cfg.experiment.seed)
        self.device_info = detect_device(cfg.training.device)
        self.device = self.device_info.selected
        if cfg.training.mixed_precision and self.device != "cuda":
            raise ValidationFailed("mixed_precision is only validated on CUDA")
        self.dataset_refs, self.reports = [], {}
        extra = list(getattr(cfg.data, "extra_train_manifests", []))
        for manifest, split, rep in self._validated((
            (cfg.data.train_manifest, cfg.data.train_split),
            *((m, cfg.data.train_split) for m in extra),
            (cfg.data.validation_manifest, cfg.data.validation_split),
        )):
            if not rep.passed:
                raise ValidationFailed(
                    f"dataset {manifest} failed validation (fail closed): "
                    + "; ".join(f"{i.code}: {i.message}" for i in rep.errors[:8])
                )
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
        self.model_cfg = DetectorConfig(
            channels=list(mc.channels),
            fpn_channels=mc.fpn_channels,
            shrink_ratio=mc.shrink_ratio,
            max_shrink_fraction=mc.max_shrink_fraction,
        )
        torch.manual_seed(cfg.experiment.seed)
        self.model = StrataDetNet(self.model_cfg).to(self.device)
        self.train_ds = DetPageDataset(
            self._path(cfg.data.train_manifest), cfg.data.train_split, cfg, cfg.experiment.seed,
            tuple(self._path(m) for m in extra),
        )
        self.val_root, self.val_records = load_page_records(
            self._path(cfg.data.validation_manifest), cfg.data.validation_split, cfg.data.max_validation_pages
        )
        steps_per_epoch = max(1, len(self.train_ds) // cfg.data.batch_size)
        self.total_steps = cfg.training.max_steps or steps_per_epoch * cfg.training.epochs
        t = cfg.training
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=t.learning_rate, weight_decay=t.weight_decay)
        self.sched = torch.optim.lr_scheduler.LambdaLR(self.opt, _lr_lambda(cfg, self.total_steps))  # type: ignore[arg-type]
        self.step, self.epoch, self.batch_in_epoch = 0, 0, 0
        self.best_metric: float | None = None
        self.best_validation: dict | None = None
        self.last_eval_step = -1
        self.elapsed_before = 0.0
        self.t0 = time.time()

    def _order(self, epoch: int) -> list[list[int]]:
        g = torch.Generator().manual_seed(self.cfg.experiment.seed * 1000 + epoch)
        perm = torch.randperm(len(self.train_ds), generator=g).tolist()
        b = self.cfg.data.batch_size
        return [perm[i : i + b] for i in range(0, len(perm) - b + 1, b)]

    def _state(self) -> dict:
        return {
            "model": self.model.state_dict(),
            "optimizer": self.opt.state_dict(),
            "scheduler": self.sched.state_dict(),
            "step": self.step,
            "epoch": self.epoch,
            "batch_in_epoch": self.batch_in_epoch,
            "best_metric": self.best_metric if self.best_metric is not None else -1.0,
            "torch_rng": torch.get_rng_state(),
            "config_sha256": self.config_sha,
            "elapsed_seconds": self.elapsed_before + (time.time() - self.t0),
        }

    def save_state(self) -> None:
        (self.run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
        save_training_state(self.run_dir / "checkpoints" / "last.pt", self._state())

    def load_state(self, path: Path) -> None:
        s = load_training_state(path)
        if s["config_sha256"] != self.config_sha:
            raise ValidationFailed("resume checkpoint was produced with a different config")
        self.model.load_state_dict(s["model"])
        self.opt.load_state_dict(s["optimizer"])
        self.sched.load_state_dict(s["scheduler"])
        self.step, self.epoch, self.batch_in_epoch = int(s["step"]), int(s["epoch"]), int(s["batch_in_epoch"])
        self.best_metric = None if float(s["best_metric"]) < 0 else float(s["best_metric"])
        if self.best_metric is not None:
            self.best_validation = best_validation_of(path)
        torch.set_rng_state(s["torch_rng"])
        self.elapsed_before = float(s.get("elapsed_seconds", 0.0))

    @torch.no_grad()
    def validate(self) -> dict:
        self.model.eval()
        ev = self.cfg.evaluation
        acc = DetectionAccumulator(ev.iou_threshold)
        t0 = time.time()
        for r in self.val_records:
            gray = read_gray(safe_join(self.val_root, r.image))
            page, scale = prepare_page(gray, ev.max_side)
            prob = torch.sigmoid(self.model(torch.from_numpy(page)[None, None].to(self.device)))[0, 0].cpu().numpy()
            boxes = boxes_from_probability(
                prob,
                output_stride=OUTPUT_STRIDE,
                scale=scale,
                shrink_ratio=self.model_cfg.shrink_ratio,
                max_shrink_fraction=self.model_cfg.max_shrink_fraction,
                threshold=ev.threshold,
                box_threshold=ev.box_threshold,
                image_size=(r.width, r.height),
            )
            gts = [np.array(g.polygon) for g in r.regions if not g.ignore and g.level == "word"]
            ign = [np.array(g.polygon) for g in r.regions if g.ignore and g.level == "word"]
            acc.add(gts, [b.polygon for b in boxes], ign)
        self.model.train()
        res = acc.result()
        res["pages"] = len(self.val_records)
        res["seconds_per_page"] = round((time.time() - t0) / max(1, len(self.val_records)), 4)
        return res

    def _eval(self, tracker: ExperimentTracker) -> None:
        val = self.validate()
        self.last_eval_step = self.step
        tracker.log(self.step, {k: v for k, v in val.items() if isinstance(v, (int, float))}, "val")
        print(
            f"[val] step {self.step} P {val['precision']:.4f} R {val['recall']:.4f} F {val['f_score']:.4f} "
            f"small-R {val['small_text_recall']}",
            flush=True,
        )
        # Ties go to the LATER checkpoint: a saturated validation metric (e.g. 1.0 accuracy on a small split) must
        # not freeze an early, under-trained model (found in RC1: classifier exported step 250 of 744).
        if self.best_metric is None or val["f_score"] >= self.best_metric:
            self.best_metric = val["f_score"]
            self.best_validation = {**val, "step": self.step}
            save_weights(self.run_dir / "checkpoints" / "best.safetensors", self.model.state_dict())
            atomic_write_json(self.run_dir / "checkpoints" / "best_validation.json", self.best_validation)

    def train(self, *, resume: bool = False, dry_run: bool = False):
        from strataocr.training.recognition import TrainResult

        self.build()
        tracker = ExperimentTracker(
            self._path(self.cfg.experiment.artifact_root) / "tracking.sqlite", self.run_dir, self.run_id
        )
        if resume:
            self.load_state(self.run_dir / "checkpoints" / "last.pt")
        atomic_write_json(self.run_dir / "config.json", self.config_dict)
        atomic_write_json(self.run_dir / "dataset_validation.json", self.reports)
        commits = run_commits(self.run_dir)
        self.code_version = one_commit(commits)
        env: dict[str, Any] = {
            "device": self.device_info.to_dict(),
            "versions": runtime_versions(),
            "git_commit": self.code_version,
            "git_commits": commits,
        }
        atomic_write_json(self.run_dir / "environment.json", env)
        tracker.start(self.cfg.experiment.name, self.task_name, self.config_sha, self.device, env["git_commit"])
        tracker.event(
            "setup",
            parameters=count_parameters(self.model),
            train_pages=len(self.train_ds),
            val_pages=len(self.val_records),
            total_steps=self.total_steps,
            device=self.device_info.to_dict(),
        )
        loader_kw: dict[str, Any] = dict(
            num_workers=self.cfg.data.workers, prefetch_factor=2 if self.cfg.data.workers else None
        )
        if dry_run:
            x, y, m = next(iter(DataLoader(self.train_ds, batch_size=2, **loader_kw)))
            loss = self._loss(self.model(x.to(self.device)), y.to(self.device), m.to(self.device))
            tracker.finish("dry_run", {"loss": loss.item()})
            return TrainResult(self.run_dir, None, "dry_run", 0, None, None)
        t0 = self.t0 = time.time()
        status = "completed"
        proc = psutil.Process()
        tc = self.cfg.training
        win_t, win_n = time.time(), 0
        self.model.train()
        # One DataLoader for the whole run: workers persist across epochs (no per-epoch process spawns, T-046);
        # the epoch travels inside each sample key, so augmentation seeds stay per-epoch.
        batches = EpochKeyedBatches(self._order)
        train_loader = DataLoader(self.train_ds, batch_sampler=batches,
                                  persistent_workers=bool(self.cfg.data.workers), **loader_kw)
        with _StopFlag() as flag:
            while self.epoch < tc.epochs and self.step < self.total_steps:
                batches.set_epoch(self.epoch, skip=self.batch_in_epoch)
                for x, y, m in train_loader:
                    x, y, m = x.to(self.device), y.to(self.device), m.to(self.device)
                    loss = self._loss(self.model(x), y, m)
                    self.batch_in_epoch += 1
                    if not torch.isfinite(loss):
                        tracker.event("nonfinite_loss", step=self.step)
                        self.opt.zero_grad(set_to_none=True)
                        continue
                    self.opt.zero_grad(set_to_none=True)
                    loss.backward()
                    gn = torch.nn.utils.clip_grad_norm_(self.model.parameters(), tc.gradient_clip_norm)
                    self.opt.step()
                    self.sched.step()
                    self.step += 1
                    win_n += x.shape[0]
                    if self.step % tc.log_interval_steps == 0:
                        dt = time.time() - win_t
                        met = {
                            "loss": loss.item(),
                            "lr": self.sched.get_last_lr()[0],
                            "grad_norm": float(gn),
                            "crops_per_sec": win_n / max(dt, 1e-9),
                            "rss_gb": proc.memory_info().rss / 1e9,
                        }
                        tracker.log(self.step, met, "train")
                        print(
                            f"step {self.step}/{self.total_steps} loss {met['loss']:.4f} "
                            f"{met['crops_per_sec']:.1f} crops/s",
                            flush=True,
                        )
                        win_t, win_n = time.time(), 0
                    if self.step % tc.eval_interval_steps == 0:
                        self._eval(tracker)
                    if self.step % tc.checkpoint_interval_steps == 0:
                        self.save_state()
                    if flag.stop or self.step >= self.total_steps:
                        break
                if flag.stop:
                    status = "interrupted"
                    break
                if self.step >= self.total_steps:
                    break
                self.epoch += 1
                self.batch_in_epoch = 0
            self.save_state()
        if status == "interrupted":
            tracker.finish("interrupted", {"step": self.step})
            return TrainResult(self.run_dir, None, status, self.step, self.best_metric, self.best_validation)
        if self.last_eval_step != self.step:
            self._eval(tracker)
        artifact = self._export(self.elapsed_before + (time.time() - t0))  # cumulative across resumes
        tracker.finish("completed", {"step": self.step, "best_val_f": self.best_metric, "artifact": str(artifact)})
        return TrainResult(self.run_dir, artifact, "completed", self.step, self.best_metric, self.best_validation)

    def _export(self, duration: float) -> Path:
        from safetensors.torch import load_file

        best = load_file(str(self.run_dir / "checkpoints" / "best.safetensors"))
        version = f"{self.cfg.model.version}+{self.run_id}"
        out = self._path(self.cfg.experiment.artifact_root) / "models" / self.cfg.model.family / version
        prov = {
            "model_name": f"{self.cfg.model.family}-{self.cfg.experiment.name}",
            "model_family": self.cfg.model.family,
            "model_version": version,
            "task": "detection",
            "track": "strataocr-scratch",
            "architecture": ARCHITECTURE_NAME,
            "architecture_version": ARCHITECTURE_VERSION,
            "initialization_method": INIT_METHOD,
            "initialization_detail": INIT_DETAIL,
            "pretrained_weights_used": False,
            "datasets": [r.model_dump() for r in self.dataset_refs],
            "training_config": self.config_dict,
            "training_config_sha256": self.config_sha,
            "git_commit": self.code_version,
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
        export_artifact(
            out, best, self.model_cfg.to_dict(), {"postprocess.json": self.cfg.evaluation.model_dump()}, prov
        )
        return out
