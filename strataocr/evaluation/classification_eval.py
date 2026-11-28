"""Held-out evaluation of a document classifier artifact (methodology-complete report)."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from strataocr.core.env import git_commit, runtime_versions
from strataocr.core.errors import ValidationFailed
from strataocr.core.hashing import sha256_file
from strataocr.core.io import atomic_write_json
from strataocr.data.manifest import load_manifest
from strataocr.data.validate import validate_dataset
from strataocr.document.classifier import PREPROCESSING_VERSION, DocClassifier
from strataocr.training.classification import ClsTrainConfig, DocPageDataset, evaluate_classifier


def evaluate_doc_classifier(
    clf: DocClassifier, artifact_dir: str | Path, manifest: str | Path, split: str = "test"
) -> dict:
    manifest = Path(manifest)
    if not validate_dataset(manifest, purpose="evaluation").passed:
        raise ValidationFailed("evaluation dataset failed validation")
    m = load_manifest(manifest)
    for ds in clf.provenance.datasets:
        if ds.id == m.dataset.id and split in ds.splits_used:
            raise ValidationFailed(f"split {split!r} of {ds.id} was used for training/validation of this model")
    cfg = ClsTrainConfig.model_validate(clf.provenance.training_config)
    pages = DocPageDataset(manifest, split, cfg, 0, False, None)
    rows: list[dict] = []
    res = evaluate_classifier(clf.model, pages, clf.device, rows=rows)
    p = clf.provenance
    out = {
        "report_version": 2,
        "task": "classification",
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
        "samples": res["pages"],
        "metrics": res,
        "methodology": {"preprocessing": PREPROCESSING_VERSION, "decision": "argmax of raw softmax", "batch_size": 1},
        "runtime": runtime_versions(),
        "evaluator_git_commit": git_commit(),
        "limitations": ["Labels are synthetic template types; trivially separable compared with real documents."],
    }
    from strataocr.evaluation.samples import write_samples

    name = f"{m.dataset.id}-{m.dataset.version}-{split}.json"
    out["per_sample"] = write_samples(artifact_dir, name, "classification", rows)
    atomic_write_json(Path(artifact_dir) / "evaluations" / name, out)
    return out
