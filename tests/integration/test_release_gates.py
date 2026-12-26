import json
import shutil
from pathlib import Path

import pytest
import torch

from strataocr.registry.checkpoint import export_artifact
from strataocr.registry.registry import ModelRegistry
from strataocr.release.candidate import FAMILY_TASK, PARTNER_FAMILY_NAMES
from strataocr.release.gates import OPTIONAL_FAMILIES, REQUIRED_FAMILIES, check_release
from tests.conftest import REPO


def _gate(rep, gid, scope_prefix):
    return [g for g in rep["gates"] if g["id"] == gid and g["scope"].startswith(scope_prefix)]


def test_smoke_models_are_never_production_ready(tiny_models):
    rep = check_release(REPO, tiny_models["artifacts"])
    assert rep["production_ready"] is False
    rec = "model:strataocr-recognition-ctc"
    assert _gate(rep, "M1", rec)[0]["status"] == "pass"
    assert _gate(rep, "M2", rec)[0]["status"] == "pass"
    assert _gate(rep, "M6", rec)[0]["status"] == "fail"  # smoke test
    assert _gate(rep, "M7", rec)[0]["status"] == "fail"  # not stable
    assert any("M5" in b for b in rep["summary"]["blocking"])


def test_real_data_gate_requires_non_synthetic_heldout_report(tiny_models, tmp_path):
    art = tmp_path / "artifacts"
    shutil.copytree(tiny_models["artifacts"], art)
    import sqlite3

    with sqlite3.connect(art / "registry.sqlite") as c:  # registry stores absolute paths: point them at the copy
        c.execute("UPDATE model_versions SET artifact_dir = replace(artifact_dir, ?, ?)",
                  (str(tiny_models["artifacts"].resolve()), str(art.resolve())))
    rec = ModelRegistry(art).active("strataocr-recognition-ctc")
    ev = Path(rec["artifact_dir"]) / "evaluations"
    assert str(art.resolve()) in rec["artifact_dir"]
    ev.mkdir(parents=True, exist_ok=True)
    (ev / "synthetic.json").write_text(json.dumps({"split": "test", "dataset": {"id": "s", "origin": "synthetic"}}))
    before = check_release(REPO, art)
    assert _gate(before, "M5", "model:strataocr-recognition-ctc")[0]["status"] == "fail"
    # A real-origin held-out report (as the evaluator would write for a public dataset) flips only that gate.
    (ev / "real.json").write_text(json.dumps({"split": "test", "dataset": {"id": "r", "origin": "public"},
                                              "metrics": {"strict": {"by_language": {"en": {}}}}}))
    after = check_release(REPO, art)
    assert _gate(after, "M5", "model:strataocr-recognition-ctc")[0]["status"] == "pass"
    assert after["production_ready"] is False  # other gates still block


def test_missing_required_model_blocks(tmp_path):
    rep = check_release(REPO, tmp_path / "empty")
    m0 = [g for g in rep["gates"] if g["id"] == "M0" and g["required"]]
    assert len(m0) == 2 and all(g["status"] == "fail" for g in m0)


def test_the_gates_know_every_model_the_pipeline_can_use(tmp_path):
    assert {*REQUIRED_FAMILIES, *OPTIONAL_FAMILIES} == set(FAMILY_TASK)
    rep = check_release(REPO, tmp_path / "empty")
    for family in OPTIONAL_FAMILIES:  # none active: nothing to check, nothing failed
        [g] = [g for g in rep["gates"] if g["scope"] == f"model:{family}"]
        assert (g["id"], g["status"], g["required"]) == ("M0", "not_run", False)


@pytest.mark.parametrize("family", PARTNER_FAMILY_NAMES)
def test_an_active_partner_must_be_intact_and_licensed(tmp_path, family):
    """It has an equal say about every uncertain word. Like for other optional models, its quality gates only advise."""
    def artifact(version, purpose="training-commercial"):
        return export_artifact(tmp_path / version, {"w": torch.zeros(1)}, {}, {}, {
            "model_name": "p", "model_family": family, "model_version": version, "task": "recognition",
            "track": "strataocr-scratch", "architecture": "a", "architecture_version": "1",
            "initialization_method": "random", "pretrained_weights_used": False,
            "datasets": [{"id": "d", "version": "1", "manifest_sha256": "0" * 64, "splits_used": {},
                          "license_purpose": purpose, "license_allowed": True}],
            "training_config": {}, "training_config_sha256": "0" * 64, "git_commit": "abc", "seed": 1,
            "framework_versions": {}, "device": {}, "parameter_count": 1, "created_at": "2026-12-26T00:00:00Z"})

    def required():
        gates = [g for g in check_release(REPO, tmp_path / "art")["gates"] if g["scope"].startswith(f"model:{family}@")]
        return {g["id"]: g["status"] for g in gates if g["required"]}

    reg = ModelRegistry(tmp_path / "art")
    for version, purpose in (("0.1.0", "training-commercial"), ("0.2.0", "evaluation")):
        artifact(version, purpose)
        reg.register(tmp_path / version)
    reg.activate(family, "0.1.0")
    assert required() == {"M1": "pass", "M2": "pass", "M3": "pass"}
    reg.activate(family, "0.2.0")
    assert required()["M3"] == "fail"
    (tmp_path / "0.2.0" / "model.safetensors").write_bytes(b"changed")
    assert required() == {"M1": "fail"}
