"""Scratch training of StrataRecNet with CTC (Track A).

Features: dataset validation gate (fail closed), deterministic seeding, AdamW + warmup/cosine,
gradient clipping and accumulation, NaN/Inf detection, periodic validation (CER/WER/GER/exact),
atomic resume checkpoints (model/optimizer/scheduler/RNG/sampler position), graceful SIGINT/SIGTERM,
local JSONL+SQLite tracking, and export of a provenance-checked safetensors artifact.
"""

from __future__ import annotations

import contextlib
import math
import random
import signal
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import torch
from torch import nn
from torch.utils.data import DataLoader

from strataocr.core.device import detect_device
from strataocr.core.env import git_commit, runtime_versions
from strataocr.core.errors import ValidationFailed
from strataocr.core.hashing import sha256_json
from strataocr.core.io import atomic_write_json
from strataocr.data.validate import validate_dataset
from strataocr.evaluation.metrics import evaluate_pairs
from strataocr.recognition.decode import greedy_decode
from strataocr.recognition.model import (
    ARCHITECTURE_NAME,
    INIT_DETAIL,
    INIT_METHOD,
    RecognizerConfig,
    StrataRecNet,
    count_parameters,
)
from strataocr.recognition.tokenizer import load_tokenizer
from strataocr.registry.checkpoint import (
    export_artifact,
    load_training_state,
    save_training_state,
    save_weights,
)
from strataocr.registry.provenance import DatasetRef
from strataocr.training.config import RecognitionTrainConfig
from strataocr.training.data import (
    BucketBatchSampler,
    ConcatLineDataset,
    EpochKeyedBatches,
    LineDataset,
    collate_lines,
    ctc_feasible,
)
from strataocr.training.tracker import ExperimentTracker


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)  # noqa: NPY002 - legacy global seeding for third-party code
    torch.manual_seed(seed)


@dataclass
class TrainResult:
    run_dir: Path
    artifact_dir: Path | None
    status: str
    steps: int
    best_metric: float | None
    validation: dict | None


class _StopFlag:
    def __init__(self) -> None:
        self.stop = False
        self._prev: dict[int, object] = {}

    def __enter__(self) -> _StopFlag:
        for sig in (signal.SIGINT, signal.SIGTERM):
            with contextlib.suppress(ValueError):  # not in main thread
                self._prev[sig] = signal.signal(sig, self._handle)
        return self

    def _handle(self, signum, frame) -> None:  # noqa: ARG002
        if self.stop:
            raise KeyboardInterrupt
        self.stop = True

    def __exit__(self, *exc) -> None:
        for sig, handler in self._prev.items():
            signal.signal(sig, handler)  # type: ignore[arg-type]


def _lr_lambda(cfg: RecognitionTrainConfig, total_steps: int):
    warm = max(1, cfg.training.warmup_steps)

    def f(step: int) -> float:
        if step < warm:
            return (step + 1) / warm
        if cfg.training.scheduler == "constant":
            return 1.0
        progress = min(1.0, (step - warm) / max(1, total_steps - warm))
        return 0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * progress))

    return f


def _dataset_ref(manifest_path: str, split: str, purpose: str, report) -> DatasetRef:
    from strataocr.data.manifest import load_manifest

    m = load_manifest(manifest_path)
    return DatasetRef(
        id=m.dataset.id,
        version=m.dataset.version,
        manifest_sha256=report.manifest_sha256,
        splits_used={split: m.splits[split].sha256},
        license_purpose=purpose,
        license_allowed=report.license["allowed"],
        research_only=report.license["research_only"],
    )


class RecognitionTrainer:
    def __init__(self, cfg: RecognitionTrainConfig, *, repo_root: Path | None = None, run_dir: Path | None = None):
        self.cfg = cfg
        self.root = repo_root or Path.cwd()
        self.config_dict = cfg.model_dump(mode="json")
        self.config_sha = sha256_json(self.config_dict)
        stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
        self.run_id = run_dir.name if run_dir else f"{cfg.experiment.name}-{stamp}"
        self.run_dir = run_dir or (self.root / cfg.experiment.output_dir / cfg.experiment.name / self.run_id)

    def _path(self, p: str) -> Path:
        return (self.root / p).resolve()

    # ------------------------------------------------------------------ setup
    def _validate_data(self) -> tuple[list[DatasetRef], dict]:
        cfg = self.cfg.data
        refs: list[DatasetRef] = []
        reports = {}
        sources = [
            (cfg.train_manifest, cfg.train_split, cfg.license_purpose),
            (cfg.validation_manifest, cfg.validation_split, cfg.license_purpose),
            *[(s.manifest, s.split, cfg.license_purpose) for s in (*cfg.extra_train, *cfg.extra_validation)],
        ]
        for manifest, split, purpose in sources:
            key = f"{manifest}:{split}"
            if key in reports:
                continue
            report = validate_dataset(self._path(manifest), purpose=purpose, verify_images=cfg.verify_images)
            reports[key] = report.to_dict()
            if not report.passed:
                errs = "; ".join(f"{i.code}: {i.message}" for i in report.errors[:8])
                raise ValidationFailed(f"dataset {manifest} failed validation (fail closed): {errs}")
            refs.append(_dataset_ref(str(self._path(manifest)), split, purpose, report))
        return refs, reports

    def build(self) -> None:
        cfg = self.cfg
        seed_everything(cfg.experiment.seed)
        self.device_info = detect_device(cfg.training.device)
        self.device = self.device_info.selected
        if cfg.training.mixed_precision and self.device != "cuda":
            raise ValidationFailed("mixed_precision is only validated on CUDA; disable it for cpu/mps")
        self.tok = load_tokenizer(self._path(cfg.tokenizer.vocabulary))
        if self.tok.to_dict()["type"] != cfg.tokenizer.type:
            raise ValidationFailed(f"tokenizer.type {cfg.tokenizer.type} does not match the vocabulary file "
                                   f"({self.tok.to_dict()['type']})")
        self.dataset_refs, self.validation_reports = self._validate_data()
        m = cfg.model
        self.model_cfg = RecognizerConfig(
            vocab_size=len(self.tok),
            input_height=m.input_height,
            channels=list(m.channels),
            hidden_size=m.hidden_size,
            sequence_layers=m.sequence_layers,
            sequence_model=m.sequence_model,
            dropout=m.dropout,
            stem_downsample=m.stem_downsample,
            height_features=m.height_features,
        )
        torch.manual_seed(cfg.experiment.seed)
        self.model = StrataRecNet(self.model_cfg).to(self.device)
        d = cfg.data
        train_sources = [(d.train_manifest, d.train_split, d.max_samples)] + [
            (s.manifest, s.split, s.max_samples) for s in d.extra_train
        ]
        val_sources = [(d.validation_manifest, d.validation_split, d.max_validation_samples)] + [
            (s.manifest, s.split, s.max_samples) for s in d.extra_validation
        ]
        self.train_ds = ConcatLineDataset(
            [
                LineDataset(
                    self._path(mf),
                    sp,
                    self.tok,
                    m.input_height,
                    m.max_width,
                    n,
                    d.augment_probability,
                    cfg.experiment.seed + k,
                )
                for k, (mf, sp, n) in enumerate(train_sources)
            ]
        )
        self.val_ds = ConcatLineDataset(
            [LineDataset(self._path(mf), sp, self.tok, m.input_height, m.max_width, n) for mf, sp, n in val_sources]
        )
        widths = [self.train_ds.scaled_width(i) for i in range(len(self.train_ds))]
        infeasible = sum(not ctc_feasible(t, w // 4) for t, w in zip(self.train_ds.targets, widths, strict=True))
        self.infeasible_train = infeasible
        self.sampler = BucketBatchSampler(widths, d.batch_size, cfg.experiment.seed)
        steps_per_epoch = len(self.sampler) // cfg.training.grad_accum_steps
        self.total_steps = cfg.training.max_steps or steps_per_epoch * cfg.training.epochs
        params = [p for p in self.model.parameters() if p.requires_grad]
        t = cfg.training
        if t.optimizer == "adamw":
            self.opt: torch.optim.Optimizer = torch.optim.AdamW(params, lr=t.learning_rate, weight_decay=t.weight_decay)
        elif t.optimizer == "adam":
            self.opt = torch.optim.Adam(params, lr=t.learning_rate)
        else:
            self.opt = torch.optim.SGD(params, lr=t.learning_rate, momentum=0.9, weight_decay=t.weight_decay)
        self.sched = torch.optim.lr_scheduler.LambdaLR(self.opt, _lr_lambda(cfg, self.total_steps))
        self.ctc = nn.CTCLoss(blank=self.tok.blank_index, reduction="mean", zero_infinity=True)
        self.step = 0
        self.epoch = 0
        self.batch_in_epoch = 0
        self.best_metric: float | None = None
        self.best_validation: dict | None = None
        self.nonfinite = 0
        self.last_eval_step = -1
        self.elapsed_before = 0.0  # training seconds from earlier (resumed) segments
        self.t0 = time.time()

    def _loader(self, ds, sampler, persistent: bool = False) -> DataLoader:
        return DataLoader(
            ds,
            batch_sampler=sampler,
            collate_fn=collate_lines,
            num_workers=self.cfg.data.workers,
            persistent_workers=persistent and bool(self.cfg.data.workers),
            prefetch_factor=2 if self.cfg.data.workers else None,
        )

    def _epoch_order(self, epoch: int) -> list[list[int]]:
        self.sampler.set_epoch(epoch)
        return list(iter(self.sampler))

    # ---------------------------------------------------------------- state io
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
            "nonfinite": self.nonfinite,
            "elapsed_seconds": self.elapsed_before + (time.time() - self.t0),
        }

    def save_state(self) -> Path:
        path = self.run_dir / "checkpoints" / "last.pt"
        path.parent.mkdir(parents=True, exist_ok=True)
        save_training_state(path, self._state())
        return path

    def load_state(self, path: Path) -> None:
        s = load_training_state(path)
        if s["config_sha256"] != self.config_sha:
            raise ValidationFailed("resume checkpoint was produced with a different config (sha mismatch)")
        self.model.load_state_dict(s["model"])
        self.opt.load_state_dict(s["optimizer"])
        self.sched.load_state_dict(s["scheduler"])
        self.step, self.epoch, self.batch_in_epoch = int(s["step"]), int(s["epoch"]), int(s["batch_in_epoch"])
        self.best_metric = None if float(s["best_metric"]) < 0 else float(s["best_metric"])
        self.nonfinite = int(s["nonfinite"])
        self.elapsed_before = float(s.get("elapsed_seconds", 0.0))
        torch.set_rng_state(s["torch_rng"])

    # ---------------------------------------------------------------- loops
    def _loss(self, batch) -> torch.Tensor:
        images = batch.images.to(self.device)
        log_probs = self.model(images, batch.widths)
        t = log_probs.shape[0]
        in_lens = torch.clamp(StrataRecNet.output_lengths(batch.widths), max=t)
        return self.ctc(log_probs.float(), batch.targets, in_lens, batch.target_lengths)

    @torch.no_grad()
    def validate(self, max_batches: int | None = None) -> dict:
        self.model.eval()
        sampler = BucketBatchSampler(
            [self.val_ds.scaled_width(i) for i in range(len(self.val_ds))], self.cfg.data.batch_size, 0, shuffle=False
        )
        pairs: list[tuple[str, str, str | None]] = []
        samples: list[dict] = []
        losses: list[float] = []
        for k, batch in enumerate(self._loader(self.val_ds, sampler)):
            if max_batches is not None and k >= max_batches:
                break
            log_probs = self.model(batch.images.to(self.device), batch.widths)
            t = log_probs.shape[0]
            in_lens = torch.clamp(StrataRecNet.output_lengths(batch.widths), max=t)
            losses.append(float(self.ctc(log_probs.float(), batch.targets, in_lens, batch.target_lengths)))
            for dec, ref, lang, sid in zip(
                greedy_decode(log_probs, in_lens, self.tok), batch.texts, batch.languages, batch.ids, strict=True
            ):
                pairs.append((ref, dec.text, lang))
                if len(samples) < self.cfg.evaluation.samples_to_log:
                    samples.append({"id": sid, "ref": ref, "hyp": dec.text, "score": round(dec.score, 4)})
        self.model.train()
        metrics = evaluate_pairs(pairs)
        metrics["loss"] = sum(losses) / max(1, len(losses))
        metrics["samples"] = samples
        return metrics

    def train(self, *, resume: bool = False, dry_run: bool = False) -> TrainResult:
        self.build()
        tracker = ExperimentTracker(
            self._path(self.cfg.experiment.artifact_root) / "tracking.sqlite", self.run_dir, self.run_id
        )
        last = self.run_dir / "checkpoints" / "last.pt"
        if resume:
            if not last.is_file():
                raise ValidationFailed(f"no resume checkpoint at {last}")
            self.load_state(last)
            tracker.event("resumed", step=self.step, epoch=self.epoch)
        atomic_write_json(self.run_dir / "config.json", self.config_dict)
        atomic_write_json(self.run_dir / "dataset_validation.json", self.validation_reports)
        env: dict[str, Any] = {
            "device": self.device_info.to_dict(),
            "versions": runtime_versions(),
            "git_commit": git_commit(),
        }
        atomic_write_json(self.run_dir / "environment.json", env)
        tracker.start(self.cfg.experiment.name, "recognition", self.config_sha, self.device, env["git_commit"])
        tracker.event(
            "setup",
            parameters=count_parameters(self.model),
            train_samples=len(self.train_ds),
            val_samples=len(self.val_ds),
            ctc_infeasible_train=self.infeasible_train,
            total_steps=self.total_steps,
            device=self.device_info.to_dict(),
        )
        if dry_run:
            batch = next(iter(self._loader(self.train_ds, self.sampler)))
            loss = self._loss(batch)
            tracker.event("dry_run", loss=float(loss))
            tracker.finish("dry_run", {"loss": float(loss)})
            return TrainResult(self.run_dir, None, "dry_run", 0, None, None)

        status = "completed"
        t0 = self.t0 = time.time()
        window_t, window_n = time.time(), 0
        accum = self.cfg.training.grad_accum_steps
        self.model.train()
        proc = psutil.Process()
        # Persistent workers across epochs (T-046); the epoch travels inside each sample key.
        keyed = EpochKeyedBatches(self._epoch_order)
        loader = self._loader(self.train_ds, keyed, persistent=True)
        with _StopFlag() as flag:
            while self.epoch < self.cfg.training.epochs and self.step < self.total_steps:
                keyed.set_epoch(self.epoch, skip=self.batch_in_epoch)
                self.opt.zero_grad(set_to_none=True)
                for micro, batch in enumerate(loader, 1):
                    loss = self._loss(batch)
                    if not torch.isfinite(loss):
                        self.nonfinite += 1
                        tracker.event("nonfinite_loss", step=self.step, ids=batch.ids[:8])
                        self.opt.zero_grad(set_to_none=True)
                        if self.nonfinite > self.cfg.training.max_nonfinite_steps:
                            status = "failed_nonfinite"
                            break
                        self.batch_in_epoch += 1
                        continue
                    (loss / accum).backward()
                    self.batch_in_epoch += 1
                    window_n += len(batch.ids)
                    if micro % accum:
                        continue
                    gnorm = nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.training.gradient_clip_norm)
                    if not torch.isfinite(gnorm):
                        self.nonfinite += 1
                        self.opt.zero_grad(set_to_none=True)
                        tracker.event("nonfinite_grad", step=self.step)
                        continue
                    self.opt.step()
                    self.sched.step()
                    self.opt.zero_grad(set_to_none=True)
                    self.step += 1
                    tc = self.cfg.training
                    if self.step % tc.log_interval_steps == 0:
                        dt = time.time() - window_t
                        m = {
                            "loss": loss.item(),
                            "lr": self.sched.get_last_lr()[0],
                            "grad_norm": float(gnorm),
                            "samples_per_sec": window_n / max(dt, 1e-9),
                            "epoch": self.epoch,
                            "rss_gb": proc.memory_info().rss / 1e9,
                        }
                        if self.device == "mps":
                            m["mps_allocated_gb"] = torch.mps.current_allocated_memory() / 1e9
                        elif self.device == "cuda":
                            m["cuda_allocated_gb"] = torch.cuda.memory_allocated() / 1e9
                        tracker.log(self.step, {k: float(v) for k, v in m.items()}, "train")
                        print(
                            f"step {self.step}/{self.total_steps} epoch {self.epoch} loss {m['loss']:.4f} "
                            f"lr {m['lr']:.2e} {m['samples_per_sec']:.0f} samples/s",
                            flush=True,
                        )
                        window_t, window_n = time.time(), 0
                    if self.step % tc.eval_interval_steps == 0:
                        self._evaluate_and_keep_best(tracker)
                    if self.step % tc.checkpoint_interval_steps == 0:
                        self.save_state()
                    if flag.stop or self.step >= self.total_steps:
                        break
                if status != "completed":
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
            tracker.event("interrupted", step=self.step)
            tracker.finish("interrupted", {"step": self.step})
            print(f"interrupted; resume with --resume {self.run_dir}")
            return TrainResult(self.run_dir, None, status, self.step, self.best_metric, self.best_validation)
        if status != "completed":
            tracker.finish(status, {"step": self.step})
            return TrainResult(self.run_dir, None, status, self.step, self.best_metric, self.best_validation)

        # Final validation (unless this step was just evaluated), then export best weights.
        if self.last_eval_step != self.step:
            self._evaluate_and_keep_best(tracker)
        duration = self.elapsed_before + (time.time() - t0)  # cumulative across resumes
        artifact = self._export(duration)
        tracker.finish("completed", {"step": self.step, "best_val_cer": self.best_metric, "artifact": str(artifact)})
        return TrainResult(self.run_dir, artifact, "completed", self.step, self.best_metric, self.best_validation)

    def _evaluate_and_keep_best(self, tracker: ExperimentTracker) -> None:
        val = self.validate()
        self.last_eval_step = self.step
        o = val["strict"]["overall"]
        tracker.log(
            self.step,
            {
                "loss": val["loss"],
                "cer": o["cer"] or 0.0,
                "wer": o["wer"] or 0.0,
                "ger": o["ger"] or 0.0,
                "exact": o["exact_line_accuracy"] or 0.0,
            },
            "val",
        )
        atomic_write_json(self.run_dir / "samples" / f"step-{self.step:07d}.json", val["samples"])
        print(
            f"[val] step {self.step} loss {val['loss']:.4f} CER {o['cer']} WER {o['wer']} "
            f"exact {o['exact_line_accuracy']}",
            flush=True,
        )
        cer = o["cer"] if o["cer"] is not None else 1.0
        # Ties go to the later checkpoint (see DetectionTrainer._eval).
        if self.best_metric is None or cer <= self.best_metric:
            self.best_metric = cer
            self.best_validation = {k: v for k, v in val.items() if k != "samples"}
            self.best_validation["step"] = self.step
            save_weights(self.run_dir / "checkpoints" / "best.safetensors", self.model.state_dict())
            atomic_write_json(self.run_dir / "checkpoints" / "best_validation.json", self.best_validation)

    def _export(self, duration: float) -> Path:
        from safetensors.torch import load_file

        best = load_file(str(self.run_dir / "checkpoints" / "best.safetensors"))
        version = f"{self.cfg.model.version}+{self.run_id}"
        out = self._path(self.cfg.experiment.artifact_root) / "models" / self.cfg.model.family / version
        research_only = any(r.research_only for r in self.dataset_refs)
        prov = {
            "model_name": f"{self.cfg.model.family}-{self.cfg.experiment.name}",
            "model_family": self.cfg.model.family,
            "model_version": version,
            "task": "recognition",
            "track": "strataocr-scratch",
            "architecture": ARCHITECTURE_NAME,
            "architecture_version": self.model_cfg.architecture_version,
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
            "tokenizer_sha256": self.tok.sha256,
            "parameter_count": count_parameters(self.model),
            "created_at": datetime.now(UTC),
            "training_summary": {
                "run_id": self.run_id,
                "steps": self.step,
                "epochs_started": self.epoch + 1,
                "duration_seconds": round(duration, 1),
                "nonfinite_events": self.nonfinite,
                "train_samples": len(self.train_ds),
                "ctc_infeasible_train_samples": self.infeasible_train,
                "best_step": (self.best_validation or {}).get("step"),
            },
            "evaluation": {"validation": self.best_validation, "note": "validation split; not a held-out test result"},
            "research_only": research_only,
            "smoke_test": self.cfg.experiment.smoke_test,
        }
        export_artifact(out, best, self.model_cfg.to_dict(), {"vocab.json": self.tok.to_dict()}, prov)
        return out
