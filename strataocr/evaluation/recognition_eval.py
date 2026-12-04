"""Evaluate a recognition artifact on a dataset split and write a methodology-complete report."""

from __future__ import annotations

import time
from datetime import UTC, datetime
from pathlib import Path

import cv2
import numpy as np
import torch

from strataocr.core.device import detect_device
from strataocr.core.env import git_commit, runtime_versions
from strataocr.core.errors import ValidationFailed
from strataocr.core.hashing import sha256_file
from strataocr.core.io import atomic_write_json, safe_join
from strataocr.data.manifest import load_manifest
from strataocr.data.validate import validate_dataset
from strataocr.evaluation.metrics import evaluate_pairs
from strataocr.recognition.inference import PREPROCESSING_VERSION, Recognizer
from strataocr.training.data import load_line_records

REPORT_VERSION = 2  # 2: per-sample counts sidecar (per_sample)


def breakdown_uncertainty(records, outputs) -> dict:
    """Page-clustered intervals for the strict per-language and per-script CER/GER/AER (see ``clustered_breakdown``).
    The cluster is ``meta.page`` when the dataset records it (crops cut from pages), otherwise each sample."""
    from strataocr.core.unicode import dominant_script
    from strataocr.evaluation.metrics import _norm, clustered_breakdown, pair_counts

    lang_rows, script_rows = [], []
    clustered_by_page = all((r.meta or {}).get("page") for r in records)
    for r, o in zip(records, outputs, strict=True):
        ref, hyp = _norm(r.text, "strict"), _norm(o.text, "strict")
        c = pair_counts(ref, hyp)
        cluster = (r.meta or {}).get("page") if clustered_by_page else r.id
        base = {"cluster": cluster, "char_err": c["char_err"], "chars": c["chars"], "graph_err": c["graph_err"],
                "graphs": c["graphs"], "aks_err": c["aks_err"], "aks": c["aks"]}
        if r.language:
            lang_rows.append(base | {"group": r.language})
        script_rows.append(base | {"group": dominant_script(ref) or "Common"})
    return {"cluster": "page" if clustered_by_page else "sample", "interval": "percentile bootstrap over clusters, 95%",
            "by_language": clustered_breakdown(lang_rows), "by_script": clustered_breakdown(script_rows)}


def _percentiles(values: list[float]) -> dict:
    if not values:
        return {}
    arr = np.asarray(values)
    return {f"p{p}": round(float(np.percentile(arr, p)), 3) for p in (50, 95, 99)} | {
        "mean": round(float(arr.mean()), 3)
    }


def evaluate_recognizer(
    artifact_dir: str | Path,
    manifest_path: str | Path,
    split: str = "test",
    *,
    device: str = "auto",
    batch_size: int = 32,
    beam_width: int = 0,
    max_samples: int | None = None,
    write_report: bool = True,
    script_consistent: bool = True,
) -> dict:
    manifest_path = Path(manifest_path)
    report = validate_dataset(manifest_path, purpose="evaluation")
    if not report.passed:
        raise ValidationFailed(
            "evaluation dataset failed validation: " + "; ".join(f"{i.code}: {i.message}" for i in report.errors[:5])
        )
    manifest = load_manifest(manifest_path)
    rec = Recognizer.from_artifact(artifact_dir, device)
    prov = rec.provenance
    # Guard against evaluating on data the model was trained/tuned on.
    for ds in prov.datasets:
        if ds.id == manifest.dataset.id and split in ds.splits_used:
            raise ValidationFailed(f"split {split!r} of {ds.id} was used for training/validation of this model")
    root, records = load_line_records(manifest_path, split, max_samples)
    images = []
    for r in records:
        img = cv2.imread(str(safe_join(root, r.image)), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise ValidationFailed(f"cannot decode {r.id}")
        images.append(img)

    # Warm-up (excluded from timing), then timed batched inference.
    rec.recognize(images[: min(len(images), batch_size)], batch_size=batch_size, beam_width=beam_width,
                  script_consistent=script_consistent)
    batch_latencies_ms: list[float] = []
    outputs = []
    t0 = time.perf_counter()
    for start in range(0, len(images), batch_size):
        chunk = images[start : start + batch_size]
        tb = time.perf_counter()
        outputs.extend(rec.recognize(chunk, batch_size=batch_size, beam_width=beam_width,
                                     script_consistent=script_consistent))
        if rec.device == "mps":
            torch.mps.synchronize()
        elif rec.device == "cuda":
            torch.cuda.synchronize()
        batch_latencies_ms.append((time.perf_counter() - tb) * 1000)
    total = time.perf_counter() - t0
    pairs = [(r.text, o.text, r.language) for r, o in zip(records, outputs, strict=True)]
    metrics = evaluate_pairs(pairs)
    metrics["uncertainty"] = breakdown_uncertainty(records, outputs)
    errors = [
        {"id": r.id, "ref": r.text, "hyp": o.text, "score": round(o.score, 4)}
        for r, o in zip(records, outputs, strict=True)
        if r.text != o.text
    ][:50]
    thin = sorted(f"{kind} {g} ({v['clusters']} pages)" for kind in ("by_language", "by_script")
                  for g, v in metrics["uncertainty"][kind].items() if not v["comparable"])
    out = {
        "report_version": REPORT_VERSION,
        "created_at": datetime.now(UTC).isoformat(),
        "task": "recognition",
        "model": {
            "family": prov.model_family,
            "version": prov.model_version,
            "checkpoint_sha256": prov.checkpoint_sha256,
            "architecture": prov.architecture,
            "architecture_version": prov.architecture_version,
            "smoke_test": prov.smoke_test,
            "parameter_count": prov.parameter_count,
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
            "decoder": f"beam(width={beam_width})" if beam_width > 1
            else ("greedy+script_consistent" if script_consistent else "greedy"),
            "normalization": "NFC; 'normalized' mode also collapses whitespace; case preserved",
            "metric_definitions": "docs/evaluation/recognition-metrics.md",
            "batch_size": batch_size,
            "timing": "wall-clock per batch after one warm-up batch, includes preprocessing and decoding; "
            "accelerator synchronized per batch",
            "exclusions": "none",
        },
        "hardware": detect_device(device).to_dict(),
        "runtime": runtime_versions(),
        "evaluator_git_commit": git_commit(),
        "metrics": metrics,
        "performance": {
            "lines_per_second": round(len(records) / total, 2) if total else None,
            "batch_latency_ms": _percentiles(batch_latencies_ms),
            "total_seconds": round(total, 3),
        },
        "error_samples": errors,
        "limitations": [
            "Synthetic data results do not predict accuracy on real scanned documents."
            if manifest.origin.type.value == "synthetic"
            else "See dataset card for limitations.",
            "Scores are raw model posteriors, not calibrated probabilities.",
            *(["Too few independent pages to compare these groups (see metrics.uncertainty): " + ", ".join(thin)]
              if thin else []),
        ],
    }
    if write_report:
        from strataocr.evaluation.metrics import sample_row
        from strataocr.evaluation.samples import write_samples

        name = f"{manifest.dataset.id}-{manifest.dataset.version}-{split}.json"
        rows = [sample_row(r.id, r.text, o.text, r.language) for r, o in zip(records, outputs, strict=True)]
        out["per_sample"] = write_samples(artifact_dir, name, "recognition", rows)
        atomic_write_json(Path(artifact_dir) / "evaluations" / name, out)
    return out
