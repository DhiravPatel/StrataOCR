"""P10 and the language status when the real test set has more than one version (ADR-0049). Without a model."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from strataocr.release import gates

MODELS = {"detector": {"version": "d1"}, "recognizer": {"version": "r1"}}


def _report(art: Path, name: str, version: str, upper: float, created: str, **change) -> None:
    report = {"split": "test", "created_at": created, "models": MODELS,
              "dataset": {"id": "strata-real-unit", "version": version, "origin": "public"},
              "metrics": {"by_language": {"en": {"cer": upper / 2, "cer_ci95": [0.0, upper], "clusters": 12}}}} | change
    path = art / "evaluations/e2e" / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report), encoding="utf-8")


@pytest.fixture
def served(tmp_path):
    """(registry with one active detector and recognizer, repository with a target of 0.05, recognizer artifact)."""
    active = {"strataocr-recognition-ctc": {"version": "r1", "artifact_dir": str(tmp_path / "rec")},
              "strataocr-detection-seg": {"version": "d1", "artifact_dir": str(tmp_path / "det")}}
    target = tmp_path / gates.QUALITY_TARGETS
    target.parent.mkdir(parents=True)
    target.write_text("max_page_cer: {default: 0.05}\n", encoding="utf-8")
    return SimpleNamespace(active=active.get), tmp_path, tmp_path / "rec"


def _supported(reg, repo: Path) -> bool:
    passed = gates.quality_evidence(reg, repo)[0] == "pass"
    assert (gates.language_status(reg, repo)["en"]["status"] == "supported") == passed  # one rule for both
    return passed


def test_an_easier_version_of_the_test_set_cannot_open_the_gate(served):
    reg, repo, art = served
    _report(art, "old", "0.2.0", 0.06, "2026-12-01")
    assert not _supported(reg, repo)
    _report(art, "new", "0.3.0", 0.04, "2026-12-27")
    assert not _supported(reg, repo)
    _report(art, "old-again", "0.2.0", 0.045, "2026-12-28")
    assert _supported(reg, repo)


@pytest.mark.parametrize("change", [
    {"split": "validation"}, {"dataset": {"id": "x", "version": "1.0.0", "origin": "synthetic"}},
    {"models": MODELS | {"detector": {"version": "d0"}}}, {"models": MODELS | {"recognizer": {"version": "r0"}}}])
def test_other_reports_do_not_count(served, change):
    reg, repo, art = served
    _report(art, "good", "0.3.0", 0.04, "2026-12-01")
    _report(art, "other", "0.3.0", 0.9, "2026-12-27", **change)
    assert _supported(reg, repo)
    _report(art, "good", "0.3.0", 0.04, "2026-12-01", **change)
    assert gates.quality_evidence(reg, repo)[0] == "fail"
