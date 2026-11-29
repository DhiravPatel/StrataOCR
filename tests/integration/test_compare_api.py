"""T-021: compare two really trained versions through the API and CLI, using real evaluation reports."""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from strataocr.api.app import create_app
from tests.integration.test_api import make_key, make_settings


@pytest.fixture(scope="module")
def two_versions(tiny_models, tiny_lines_dataset, tmp_path_factory):
    from strataocr.evaluation.recognition_eval import evaluate_recognizer
    from strataocr.registry.registry import ModelRegistry
    from strataocr.training.recognition import RecognitionTrainer

    root = tmp_path_factory.mktemp("cmp")
    art = root / "artifacts"
    reg = ModelRegistry(art)
    versions = []
    for name, seed, steps in (("cmp-a", 1, 4), ("cmp-b", 2, 8)):
        cfg = tiny_models["rec_cfg"].model_copy(deep=True)
        cfg.experiment.name, cfg.experiment.seed = name, seed
        cfg.experiment.artifact_root, cfg.experiment.output_dir = str(art), str(root / "exp")
        cfg.training.max_steps = steps
        res = RecognitionTrainer(cfg).train()
        evaluate_recognizer(res.artifact_dir, tiny_lines_dataset, "test", device="cpu", batch_size=8)
        versions.append(reg.register(res.artifact_dir)["version"])
    return art, versions


def test_per_sample_sidecar_matches_report_totals(two_versions):
    from strataocr.evaluation.compare import load_reports
    from strataocr.evaluation.samples import load_samples
    from strataocr.registry.registry import ModelRegistry

    art, versions = two_versions
    for v in versions:
        (r,) = load_reports(ModelRegistry(art).find_version(v)["artifact_dir"])
        rows = load_samples(r["_dir"], r)
        o = r["metrics"]["strict"]["overall"]
        assert r["report_version"] == 2 and len(rows) == r["samples"] == r["per_sample"]["count"]
        assert sum(x["char_err"] for x in rows) == o["char_errors"] and sum(x["chars"] for x in rows) == o["chars"]
        assert not any("text" in x or "ref" in x or "hyp" in x for x in rows)


def test_compare_api_and_cli(two_versions, tmp_path, capsys):
    art, (va, vb) = two_versions
    s = make_settings(tmp_path / "var", art)
    reader = make_key(s, "readonly")
    with TestClient(create_app(s)) as c:
        fam = "strataocr-recognition-ctc"
        ev = c.get(f"/api/v1/models/{fam}/versions/{va}/evaluations", headers=reader)
        assert ev.status_code == 200
        (summary,) = ev.json()["data"]
        assert summary["task"] == "recognition" and summary["split"] == "test" and "cer" in summary["metrics"]
        assert "error_samples" not in ev.text and "/" not in json.dumps(summary["dataset"]["id"])
        r = c.get(f"/api/v1/models/{fam}/compare", params={"a": va, "b": vb}, headers=reader)
        assert r.status_code == 200, r.text
        data = r.json()["data"]
        (cmp,) = data["comparisons"]
        assert cmp["comparable"] and cmp["primary"]["metric"] == "cer"
        assert cmp["dataset"]["origin"] == "synthetic" and any("synthetic" in w for w in cmp["warnings"])
        assert {m["metric"] for m in cmp["metrics"]} >= {"cer", "ger", "wer", "exact_line_accuracy"}
        assert cmp["breakdown"]["by"] == "by_language" and cmp["breakdown"]["rows"]
        # report_version 2: both sides have per-sample results for the same lines -> paired bootstrap decides
        assert cmp["statistics"].startswith("paired bootstrap")
        assert cmp["primary"]["test"] == "paired_bootstrap" and len(cmp["primary"]["paired"]["ci95"]) == 2
        assert all(r["test"] in ("paired_bootstrap", None) for r in cmp["breakdown"]["rows"])
        assert c.get(f"/api/v1/models/{fam}/compare", params={"a": va, "b": va}, headers=reader).status_code == 422
        assert c.get(f"/api/v1/models/{fam}/compare", params={"a": va, "b": "nope"}, headers=reader).status_code == 404
        assert c.get(f"/api/v1/models/{fam}/compare", params={"a": va, "b": vb}).status_code == 401
    from strataocr.cli.main import main

    assert main(["--artifacts", str(art), "--json", "models", "compare", va, vb]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["comparisons"][0]["primary"] == cmp["primary"]
    assert main(["--artifacts", str(art), "models", "compare", va, vb]) == 0
    assert "primary cer: B at least as good as A" in capsys.readouterr().out


def test_latency_ab_runs_both_trained_versions_on_the_same_batches(two_versions, tiny_lines_dataset, tmp_path, capsys):
    """Plumbing and report structure only: real timing verdicts on a shared runner are not asserted."""
    from strataocr.cli.main import main

    art, (va, vb) = two_versions
    out = tmp_path / "ab.json"
    assert (
        main(
            [
                "--artifacts",
                str(art),
                "models",
                "latency-ab",
                va,
                vb,
                "--manifest",
                str(tiny_lines_dataset),
                "--device",
                "cpu",
                "--batch-size",
                "2",
                "--rounds",
                "2",
                "--max-batches",
                "2",
                "-o",
                str(out),
            ]
        )
        == 0
    )
    rep = json.loads(out.read_text())
    assert rep["a"]["version"] == va and rep["b"]["version"] == vb and rep["device"] == "cpu"
    assert rep["batches"] == 2 and rep["rounds"] == 2 and rep["lines"] == 4
    assert rep["verdict"] in ("faster", "slower", "no_difference", "unreliable")
    assert rep["verdict"] != "unreliable" or not rep["valid"]
    assert rep["execution_order_sample"][:2] == ["0:0:a", "0:0:b"] and rep["execution_order_sample"][4:6] == [
        "1:0:b",
        "1:0:a",
    ]
    assert "ratio B/A" in capsys.readouterr().out
