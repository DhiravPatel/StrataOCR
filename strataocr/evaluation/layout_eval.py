"""Held-out evaluation of a layout artifact (class-aware region P/R/F, per class)."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from strataocr.core.env import git_commit, runtime_versions
from strataocr.core.errors import ValidationFailed
from strataocr.core.hashing import sha256_file
from strataocr.core.io import atomic_write_json
from strataocr.data.manifest import load_manifest
from strataocr.data.validate import validate_dataset
from strataocr.layout.inference import PREPROCESSING_VERSION, LayoutModel
from strataocr.training.detection import load_page_records
from strataocr.training.layout import evaluate_layout_records


def evaluate_layout(artifact_dir: str | Path, manifest: str | Path, split: str = "test", device: str = "auto") -> dict:
    manifest = Path(manifest)
    if not validate_dataset(manifest, purpose="evaluation").passed:
        raise ValidationFailed("evaluation dataset failed validation")
    m = load_manifest(manifest)
    lm = LayoutModel.from_artifact(artifact_dir, device)
    for ds in lm.provenance.datasets:
        if ds.id == m.dataset.id and split in ds.splits_used:
            raise ValidationFailed(f"split {split!r} of {ds.id} was used for training/validation of this model")
    root, recs = load_page_records(manifest, split)
    rows: list[dict] = []
    res = evaluate_layout_records(lm.model, lm.cfg, root, recs, lm.device, rows=rows)
    p = lm.provenance
    out = {
        "report_version": 2,
        "task": "layout",
        "created_at": datetime.now(UTC).isoformat(),
        "model": {
            "family": p.model_family,
            "version": p.model_version,
            "checkpoint_sha256": p.checkpoint_sha256,
            "smoke_test": p.smoke_test,
            "parameter_count": p.parameter_count,
        },
        "dataset": {
            "id": m.dataset.id,
            "version": m.dataset.version,
            "origin": m.origin.type.value,
            "license": m.license.spdx,
            "manifest_sha256": sha256_file(manifest),
            "split_annotations_sha256": m.splits[split].sha256,
        },
        "split": split,
        "samples": len(recs),
        "metrics": res,
        "methodology": {
            "preprocessing": PREPROCESSING_VERSION,
            "matching": "class-aware one-to-one IoU>=0.5",
            "batch_size": 1,
        },
        "runtime": runtime_versions(),
        "evaluator_git_commit": git_commit(),
        "limitations": ["Synthetic template layouts only; no real annotated documents."],
    }
    from strataocr.evaluation.samples import write_samples

    name = f"{m.dataset.id}-{m.dataset.version}-{split}.json"
    out["per_sample"] = write_samples(artifact_dir, name, "layout", rows)
    atomic_write_json(Path(artifact_dir) / "evaluations" / name, out)
    return out
