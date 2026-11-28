"""Held-out evaluation of a detection artifact (and optional end-to-end page CER with a recognizer)."""

from __future__ import annotations

import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from strataocr.core.device import detect_device
from strataocr.core.env import git_commit, runtime_versions
from strataocr.core.errors import ValidationFailed
from strataocr.core.hashing import sha256_file
from strataocr.core.io import atomic_write_json, safe_join
from strataocr.data.manifest import load_manifest
from strataocr.data.validate import validate_dataset
from strataocr.detection.inference import PREPROCESSING_VERSION, Detector
from strataocr.evaluation.detection_metrics import DetectionAccumulator
from strataocr.preprocessing.input import read_gray
from strataocr.training.detection import load_page_records


def _pct(values: list[float]) -> dict:
    a = np.asarray(values)
    return {f"p{p}": round(float(np.percentile(a, p)), 2) for p in (50, 95, 99)} if len(a) else {}


def evaluate_detector(
    artifact_dir: str | Path,
    manifest_path: str | Path,
    split: str = "test",
    *,
    device: str = "auto",
    iou_threshold: float = 0.5,
    max_side: int = 1280,
    max_pages: int | None = None,
    write_report: bool = True,
) -> dict:
    manifest_path = Path(manifest_path)
    rep = validate_dataset(manifest_path, purpose="evaluation")
    if not rep.passed:
        raise ValidationFailed("evaluation dataset failed validation")
    manifest = load_manifest(manifest_path)
    det = Detector.from_artifact(artifact_dir, device)
    for ds in det.provenance.datasets:
        if ds.id == manifest.dataset.id and split in ds.splits_used:
            raise ValidationFailed(f"split {split!r} of {ds.id} was used for training/validation of this model")
    root, records = load_page_records(manifest_path, split, max_pages)
    acc = DetectionAccumulator(iou_threshold)
    per_layout: dict[str, DetectionAccumulator] = {}
    latencies = []
    rows: list[dict] = []
    for k, r in enumerate(records):
        gray = read_gray(safe_join(root, r.image))
        t = time.perf_counter()
        boxes = det.detect(gray, max_side=max_side)
        if k > 0:  # first page is warm-up
            latencies.append((time.perf_counter() - t) * 1000)
        gts = [np.array(g.polygon) for g in r.regions if not g.ignore and g.level == "word"]
        ign = [np.array(g.polygon) for g in r.regions if g.ignore and g.level == "word"]
        preds = [b.polygon for b in boxes]
        counts = acc.add(gts, preds, ign)
        layout = str(r.meta.get("layout", "unknown"))
        rows.append({"id": r.id, "layout": layout, **counts})
        per_layout.setdefault(layout, DetectionAccumulator(iou_threshold)).add(gts, preds, ign)
    p = det.provenance
    out = {
        "report_version": 2,
        "task": "detection",
        "created_at": datetime.now(UTC).isoformat(),
        "model": {
            "family": p.model_family,
            "version": p.model_version,
            "checkpoint_sha256": p.checkpoint_sha256,
            "architecture": p.architecture,
            "smoke_test": p.smoke_test,
            "parameter_count": p.parameter_count,
        },
        "dataset": {
            "id": manifest.dataset.id,
            "version": manifest.dataset.version,
            "license": manifest.license.spdx,
            "origin": manifest.origin.type.value,
            "manifest_sha256": sha256_file(manifest_path),
            "split_annotations_sha256": manifest.splits[split].sha256,
        },
        "split": split,
        "samples": len(records),
        "methodology": {
            "preprocessing": PREPROCESSING_VERSION,
            "max_side": max_side,
            "matching": f"one-to-one greedy, convex polygon IoU >= {iou_threshold}",
            "metric_definitions": "strataocr/evaluation/detection_metrics.py",
            "timing": "per-page wall clock of detect() incl. pre/postprocessing; first page excluded",
            "batch_size": 1,
        },
        "hardware": detect_device(device).to_dict(),
        "runtime": runtime_versions(),
        "evaluator_git_commit": git_commit(),
        "metrics": acc.result(),
        "by_layout": {k: v.result() for k, v in sorted(per_layout.items())},
        "performance": {
            "page_latency_ms": _pct(latencies),
            "pages_per_second": round(1000 / float(np.mean(latencies)), 3) if latencies else None,
        },
        "limitations": [
            "Synthetic pages only; real-document detection quality is unmeasured."
            if manifest.origin.type.value == "synthetic"
            else "See dataset card."
        ],
    }
    if write_report:
        from strataocr.evaluation.samples import write_samples

        name = f"{manifest.dataset.id}-{manifest.dataset.version}-{split}.json"
        out["per_sample"] = write_samples(artifact_dir, name, "detection", rows)
        atomic_write_json(Path(artifact_dir) / "evaluations" / name, out)
    return out
