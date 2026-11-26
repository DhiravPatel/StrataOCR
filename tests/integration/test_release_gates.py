import json
import shutil
from pathlib import Path

from strataocr.registry.registry import ModelRegistry
from strataocr.release.gates import check_release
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
