"""T-021: pairing by identical split annotations, comparability, noise bands, primary verdict, breakdowns."""

from __future__ import annotations

import copy
import json

import pytest

from strataocr.core.errors import NotFound
from strataocr.evaluation.compare import compare_artifacts, compare_reports, noise_band


def cls_report(acc: float, pages: int = 80, sha: str = "s" * 64, **kw) -> dict:
    """A classification report shaped like classification_eval output (test input, not a model result)."""
    r = {
        "task": "classification",
        "split": "test",
        "samples": pages,
        "created_at": "2026-11-26T00:00:00+00:00",
        "evaluator_git_commit": "abc",
        "dataset": {
            "id": "ds",
            "version": "0.2.0",
            "origin": "synthetic",
            "license": "X",
            "manifest_sha256": "m" * 64,
            "split_annotations_sha256": sha,
        },
        "metrics": {
            "accuracy": acc,
            "pages": pages,
            "per_class": {
                "invoice": {"precision": 1.0, "recall": acc, "support": pages // 2},
                "letter": {"precision": 1.0, "recall": 1.0, "support": pages // 2},
            },
        },
        "methodology": {"batch_size": 1, "decision": "argmax of raw softmax", "preprocessing": "doccls-pre-v1"},
    }
    r.update(kw)
    return r


def test_noise_band_matches_normal_approximation():
    assert noise_band(0.5, 100, 0.5, 100) == pytest.approx(1.96 * (0.5 / 100) ** 0.5)
    assert noise_band(0.5, None, 0.5, 100) is None and noise_band(1.5, 10, 0.5, 10) is None


def test_small_differences_on_small_sets_are_within_noise_large_ones_are_not():
    c = compare_reports(cls_report(0.9875), cls_report(0.9375))
    assert c["comparable"] and c["primary"]["change"] == "within_noise" and not c["primary"]["b_at_least_as_good"]
    big = compare_reports(cls_report(0.99, pages=5000), cls_report(0.90, pages=5000))
    assert big["primary"]["change"] == "worse"
    better = compare_reports(cls_report(0.90, pages=5000), cls_report(0.99, pages=5000))
    assert better["primary"]["change"] == "better" and better["primary"]["b_at_least_as_good"]
    assert compare_reports(cls_report(0.9), cls_report(0.9))["primary"]["change"] == "equal"


def test_lower_is_better_metrics_and_breakdown():
    a = {
        "task": "recognition",
        "split": "test",
        "samples": 1000,
        "dataset": {"id": "d", "origin": "public", "split_annotations_sha256": "x"},
        "methodology": {"decoder": "greedy"},
        "metrics": {
            "strict": {
                "overall": {"cer": 0.10, "chars": 20000, "samples": 1000},
                "by_language": {"hi": {"cer": 0.2, "chars": 5000}, "en": {"cer": 0.05, "chars": 15000}},
            }
        },
    }
    b = copy.deepcopy(a)
    b["metrics"]["strict"]["overall"]["cer"] = 0.08
    b["metrics"]["strict"]["by_language"]["hi"]["cer"] = 0.25
    c = compare_reports(a, b)
    assert c["primary"]["metric"] == "cer" and c["primary"]["change"] == "better" and c["primary"]["b_at_least_as_good"]
    rows = {r["group"]: r for r in c["breakdown"]["rows"]}
    assert rows["hi"]["change"] == "worse" and rows["en"]["change"] == "equal"
    assert c["warnings"] == []  # public data, same manifest and evaluator: nothing to warn about


def test_methodology_or_sample_differences_make_a_pair_not_comparable():
    a = cls_report(0.9)
    b = cls_report(
        0.95, methodology={"batch_size": 8, "decision": "calibrated threshold", "preprocessing": "doccls-pre-v1"}
    )
    c = compare_reports(a, b)
    assert not c["comparable"] and "decision" in c["reasons"][0] and not c["primary"]["b_at_least_as_good"]
    ok = compare_reports(a, cls_report(0.95, methodology={**a["methodology"], "batch_size": 32}))
    assert ok["comparable"]  # batch size is not methodology
    assert not compare_reports(a, cls_report(0.95, pages=81))["comparable"]
    assert any("synthetic" in w for w in ok["warnings"])


def _artifact(tmp_path, name, *reports):
    d = tmp_path / name / "evaluations"
    d.mkdir(parents=True)
    for i, r in enumerate(reports):
        (d / f"r{i}.json").write_text(json.dumps(r))
    return tmp_path / name


def test_pairing_uses_identical_split_annotations_only(tmp_path):
    a = _artifact(tmp_path, "a", cls_report(0.9, sha="1" * 64), cls_report(0.8, sha="2" * 64))
    b = _artifact(tmp_path, "b", cls_report(0.95, sha="1" * 64), cls_report(0.7, sha="3" * 64))
    (b / "evaluations" / "broken.json").write_text("{not json")  # skipped, never guessed
    out = compare_artifacts(a, b)
    assert len(out["comparisons"]) == 1 and out["comparisons"][0]["primary"]["a"] == 0.9
    assert [r["dataset"]["split_annotations_sha256"][0] for r in out["only_a"]] == ["2"]
    assert [r["dataset"]["split_annotations_sha256"][0] for r in out["only_b"]] == ["3"]
    with pytest.raises(NotFound):
        compare_artifacts(tmp_path / "x", tmp_path / "y")


def test_a_difference_without_any_uncertainty_estimate_claims_nothing():
    from strataocr.evaluation.compare import _change

    assert _change(0.96, 0.88, True, None) == "untested"  # e.g. macro F: no counts, no per-sample statistic
    assert _change(0.96, 0.96, True, None) == "equal"
