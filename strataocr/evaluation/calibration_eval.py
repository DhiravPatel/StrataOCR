"""Fit and check the word confidence calibration on real page-text data (spec v2 §7.7, §14.4, ADR-0029).

Label: a recognised word is *correct* when it matches a word of the page's reference text, matching words as a
multiset in reading order (normalised like the page evaluation: NFC, whitespace tokens). This is the same matching
as the page report's word recall/precision, so "calibrated confidence 0.8" means "about 80% of such words are in the
reference".

The calibration is fitted on the **validation** split only. ``check_split`` (the test split, once per fitted
calibration) reports the calibration error without refitting.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from strataocr.core.errors import LicenseRejected, ValidationFailed
from strataocr.core.io import atomic_write_json, safe_join


def _word_samples(pipe, root: Path, recs) -> tuple[np.ndarray, np.ndarray, list[str]]:
    from strataocr.core.unicode import normalize
    from strataocr.evaluation.pagetext_eval import _page_string

    scores: list[float] = []
    labels: list[int] = []
    langs: list[str] = []
    for r in recs:
        result = pipe.process_bytes(safe_join(root, r.image).read_bytes(), filename=r.id)
        ref = Counter(_page_string(r.lines).split())
        for block in result.pages[0].blocks:
            for line in block.lines:
                for w in line.words:
                    for token in normalize(w.text).split():  # a word box holds one token in practice
                        ok = ref[token] > 0
                        if ok:
                            ref[token] -= 1
                        scores.append(w.score)
                        labels.append(int(ok))
                        langs.append(r.language)
    return np.array(scores), np.array(labels), langs


def _summary(scores: np.ndarray, labels: np.ndarray, a: float, b: float) -> dict[str, Any]:
    from strataocr.pipeline.calibration import apply_platt, brier, ece

    cal = apply_platt(scores, a, b) if len(scores) else np.array([])
    bins = []
    for k in range(10):
        m = (np.minimum((cal * 10).astype(int), 9) == k) if len(cal) else np.array([], bool)
        if m.any():
            bins.append({"bin": f"{k / 10:.1f}-{(k + 1) / 10:.1f}", "words": int(m.sum()),
                         "mean_confidence": round(float(cal[m].mean()), 4),
                         "accuracy": round(float(labels[m].mean()), 4)})
    return {
        "words": int(len(scores)), "word_accuracy": round(float(labels.mean()), 4) if len(labels) else None,
        "raw": {"ece": round(ece(scores, labels), 4), "brier": round(brier(scores, labels), 4)},
        "calibrated": {"ece": round(ece(cal, labels), 4), "brier": round(brier(cal, labels), 4)},
        "reliability": bins,
    }


def fit_calibration(manifest_path: str | Path, split: str = "validation", *, check_split: str | None = None,
                    artifacts: str | Path = "artifacts", device: str = "auto",
                    out_dir: str | Path = "benchmarks/reports/real/calibration", write: bool = True) -> dict:
    """Fit the word calibration of the served pipeline (active models, default profile) on ``split`` and, when
    ``write``, store it next to the active recognizer, where the pipeline picks it up."""
    from strataocr.data.manifest import PageTextRecord, load_manifest, manifest_data_root
    from strataocr.data.validate import validate_dataset
    from strataocr.pipeline.calibration import (
        CALIBRATION_VERSION,
        calibration_acceptable,
        calibration_path,
        config_fingerprint,
        fit_platt,
    )
    from strataocr.pipeline.ocr import OCRPipeline
    from strataocr.pipeline.profiles import DEFAULT_PROFILE, profile_config

    if split == "test":
        raise ValidationFailed("fit the calibration on validation; the test split only checks it (check_split)")
    manifest_path = Path(manifest_path)
    manifest = load_manifest(manifest_path)
    if manifest.annotation.format != "strata-pagetext-jsonl":
        raise ValidationFailed("calibration needs a strata-pagetext-jsonl dataset")
    for sp in filter(None, (split, check_split)):
        if sp not in manifest.splits:
            raise ValidationFailed(f"split {sp!r} not in the dataset")
    if manifest.origin.type.value == "synthetic":
        raise ValidationFailed("calibration must be fitted on real data")
    vr = validate_dataset(manifest_path, purpose="evaluation")
    if not vr.passed:
        raise LicenseRejected("dataset does not validate for evaluation")
    root = manifest_data_root(manifest_path, manifest)

    def records(sp: str):
        text = safe_join(root, manifest.splits[sp].annotations).read_text(encoding="utf-8")
        return [PageTextRecord.model_validate(json.loads(ln)) for ln in text.split("\n") if ln.strip()]

    pipe = OCRPipeline.from_registry(artifacts, device=device, config=profile_config(DEFAULT_PROFILE))
    scores, labels, langs = _word_samples(pipe, root, records(split))
    if len(scores) < 200 or labels.min() == labels.max():
        raise ValidationFailed("too few words, or no errors/no correct words, to fit a calibration")
    a, b = fit_platt(scores, labels)
    lang_arr = np.array(langs)
    fitted_on = {
        "dataset": {"id": manifest.dataset.id, "version": manifest.dataset.version, "split": split,
                    "split_annotations_sha256": manifest.splits[split].sha256},
        "detector": pipe.det_ref.version, "detector_sha256": pipe.det_ref.checkpoint_sha256,
        "recognizer": pipe.rec_ref.version, "recognizer_sha256": pipe.rec_ref.checkpoint_sha256,
        "profile": pipe.cfg.profile, "config_fingerprint": config_fingerprint(pipe.cfg),
        **({"partner": ", ".join(ref.version for ref in pipe.partner_refs.values()),
            "partner_sha256": pipe.partners_sha256} if pipe.partner_refs else {}),
        "layout_sha256": pipe.layout_sha256,  # always written: null = no layout model
    }
    report_id = hashlib.sha256(json.dumps({"fitted_on": fitted_on, "a": a, "b": b}, sort_keys=True)
                               .encode()).hexdigest()[:16]
    report: dict[str, Any] = {
        "version": CALIBRATION_VERSION, "report_id": report_id, "created_at": datetime.now(UTC).isoformat(),
        "method": "Platt scaling on the logit of the raw word score: p = sigmoid(a * logit(score) + b)",
        "target": "word matches a reference word (multiset, NFC, whitespace tokens), as page word recall",
        "params": {"a": round(a, 6), "b": round(b, 6)},
        "fitted_on": fitted_on,
        "fit": _summary(scores, labels, a, b),
        "fit_by_language": {lg: _summary(scores[lang_arr == lg], labels[lang_arr == lg], a, b)["calibrated"]
                            for lg in sorted(set(langs))},
    }
    if check_split:
        s2, l2, _ = _word_samples(pipe, root, records(check_split))
        report["check"] = {"split": check_split, **_summary(s2, l2, a, b)}
    problems = calibration_acceptable(a, b, report["fit"]["raw"]["ece"], report["fit"]["calibrated"]["ece"])
    report["accepted"] = not problems
    report["rejection_reasons"] = problems
    if write:
        atomic_write_json(Path(out_dir) / f"word-calibration-{report_id}.json", report)
        if pipe.rec_dir is not None and not problems:  # a bad fit is reported, never installed
            atomic_write_json(calibration_path(pipe.rec_dir), report)
    return report
