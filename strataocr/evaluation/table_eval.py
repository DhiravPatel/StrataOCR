"""Held-out evaluation of a learned table-structure artifact (T-038), head to head with the rule-based reader.

Both readers run through the *same* evaluator (``evaluate_table_structure``) on the same split, with GT word
boxes and the same deskew, so the only variable is the structure reader. The report stores both results.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from strataocr.core.env import git_commit, runtime_versions
from strataocr.core.errors import ValidationFailed
from strataocr.core.hashing import sha256_file
from strataocr.core.io import atomic_write_json
from strataocr.data.manifest import load_manifest
from strataocr.data.validate import validate_dataset
from strataocr.tables.evaluate import evaluate_table_structure
from strataocr.tables.learned import STRUCTURE_VERSION, TableStructureModel
from strataocr.tables.structure import STRUCTURE_VERSION as BASELINE_VERSION

HEADLINE = ("cell_structure_f1", "cell_structure_accuracy", "cell_structure_precision", "shape_accuracy",
            "table_structure_exact_accuracy", "span_cell_recall")


def _summary(r: dict) -> dict:
    return {k: v for k, v in r.items() if not isinstance(v, (list, dict))} | {"breakdown": r.get("breakdown", {})}


def _delta(r: dict, base: dict) -> dict:
    num = (int, float)
    return {k: round(r[k] - base[k], 6) for k in HEADLINE if isinstance(r.get(k), num) and isinstance(base.get(k), num)}


def evaluate_table_model(model: TableStructureModel, artifact_dir: str | Path, manifest: str | Path,
                         split: str = "test", max_pages: int | None = None) -> dict:
    manifest = Path(manifest)
    if not validate_dataset(manifest, purpose="evaluation").passed:
        raise ValidationFailed("evaluation dataset failed validation")
    m = load_manifest(manifest)
    for ds in model.provenance.datasets:
        if ds.id == m.dataset.id and split in ds.splits_used:
            raise ValidationFailed(f"split {split!r} of {ds.id} was used for training/validation of this model")
    l_rows: list[dict] = []
    h_rows: list[dict] = []
    learned = evaluate_table_structure(manifest, split, max_pages, structure_fn=model.recognize, rows=l_rows)
    baseline = evaluate_table_structure(manifest, split, max_pages)
    hybrid = evaluate_table_structure(manifest, split, max_pages, structure_fn=model.recognize_hybrid, rows=h_rows)
    p = model.provenance
    out = {
        "report_version": 2,
        "task": "table",
        "created_at": datetime.now(UTC).isoformat(),
        "model": {"family": p.model_family, "version": p.model_version, "checkpoint_sha256": p.checkpoint_sha256,
                  "smoke_test": p.smoke_test, "parameter_count": p.parameter_count},
        "dataset": {"id": m.dataset.id, "version": m.dataset.version, "origin": m.origin.type.value,
                    "license": m.license.spdx, "manifest_sha256": sha256_file(manifest),
                    "split_annotations_sha256": m.splits[split].sha256},
        "split": split,
        "samples": learned.get("tables"),
        "metrics": _summary(learned),
        "baseline": {"structure_version": BASELINE_VERSION, "metrics": _summary(baseline)},
        "hybrid": {"rule": "rule-based when a full ruling grid is found, else learned", "metrics": _summary(hybrid)},
        "delta_vs_baseline": {name: _delta(r, baseline) for name, r in (("learned", learned), ("hybrid", hybrid))},
        "methodology": {"structure_version": STRUCTURE_VERSION, "words": "ground-truth word boxes and text",
                        "deskew": "ground-truth page angle (same as baseline)", "same_evaluator": True},
        "runtime": runtime_versions(),
        "evaluator_git_commit": git_commit(),
        "limitations": ["Synthetic tables only; no real-document table evidence.",
                        "GT words isolate structure quality from OCR/detection errors."],
    }
    from strataocr.evaluation.samples import write_samples

    by_id = {r["id"]: r for r in l_rows}
    rows = []
    for h in h_rows:  # same tables in the same order for both readers
        lr = by_id[h["id"]]
        rows.append({"id": h["id"], "groups": h["groups"], "n": 1,
                     "h_ok": h.get("struct_ok", 0), "h_pred": h.get("pred_cells", 0), "h_gt": h.get("gt_cells", 0),
                     "h_exact": h.get("tables_exact", 0), "h_span_ok": h.get("span_cells_ok", 0),
                     "h_gt_span": h.get("gt_span_cells", 0),
                     "l_ok": lr.get("struct_ok", 0), "l_pred": lr.get("pred_cells", 0), "l_gt": lr.get("gt_cells", 0),
                     "l_exact": lr.get("tables_exact", 0)})
    name = f"{m.dataset.id}-{m.dataset.version}-{split}.json"
    out["per_sample"] = write_samples(artifact_dir, name, "table", rows)
    atomic_write_json(Path(artifact_dir) / "evaluations" / name, out)
    return out
