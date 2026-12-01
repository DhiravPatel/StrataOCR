"""Release gate P6 (T-057): container evidence must match the current Dockerfile and lock, with a passing smoke test."""

from __future__ import annotations

import hashlib
import json

from strataocr.release.gates import container_evidence


def _repo(tmp_path, **override):
    d = tmp_path / "deployment/docker"
    d.mkdir(parents=True)
    (d / "Dockerfile").write_text("FROM x\n")
    (d / "requirements-docker.lock").write_text("torch==2.15.0+cpu --hash=sha256:00\n")
    ev = {"image_id": "sha256:abc", "created_at": "2026-12-01T00:00:00", "runtime_user": "strata",
          "dockerfile_sha256": hashlib.sha256(b"FROM x\n").hexdigest(),
          "lock_sha256": hashlib.sha256(b"torch==2.15.0+cpu --hash=sha256:00\n").hexdigest(),
          "smoke": {"passed": True}} | override
    (tmp_path / "benchmarks/reports").mkdir(parents=True)
    (tmp_path / "benchmarks/reports/docker-build.json").write_text(json.dumps(ev))
    return tmp_path


def test_fresh_evidence_passes(tmp_path):
    assert container_evidence(_repo(tmp_path))[0] == "pass"


def test_edited_dockerfile_or_lock_makes_evidence_stale(tmp_path):
    repo = _repo(tmp_path)
    (repo / "deployment/docker/Dockerfile").write_text("FROM y\n")
    status, detail = container_evidence(repo)
    assert status == "fail" and "Dockerfile" in detail and "stale" in detail


def test_root_user_and_failed_smoke_fail(tmp_path):
    assert container_evidence(_repo(tmp_path / "a", runtime_user="root"))[0] == "fail"
    assert container_evidence(_repo(tmp_path / "b", smoke={"passed": False}))[0] == "fail"
    assert container_evidence(_repo(tmp_path / "c", smoke=None))[0] == "fail"  # pre-T-057 evidence had no smoke test


def test_missing_evidence_fails(tmp_path):
    assert container_evidence(tmp_path)[0] == "fail"


def test_deployment_evidence_requires_fresh_passing_smoke(tmp_path):
    from strataocr.release.gates import DEPLOY_INPUTS, deployment_evidence

    assert deployment_evidence(tmp_path)[0] == "fail"
    shas = {}
    for rel in DEPLOY_INPUTS:
        f = tmp_path / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(rel)
        shas[rel] = hashlib.sha256(rel.encode()).hexdigest()
    (tmp_path / "benchmarks/reports").mkdir(parents=True)
    ev = tmp_path / "benchmarks/reports/deploy-smoke.json"
    ev.write_text(json.dumps({"passed": True, "created_at": "2026-12-01", "inputs_sha256": shas}))
    assert deployment_evidence(tmp_path)[0] == "pass"
    (tmp_path / "deployment/compose/docker-compose.yml").write_text("changed")
    status, detail = deployment_evidence(tmp_path)
    assert status == "fail" and "docker-compose.yml" in detail
    ev.write_text(json.dumps({"passed": False, "inputs_sha256": shas}))
    (tmp_path / "deployment/compose/docker-compose.yml").write_text("deployment/compose/docker-compose.yml")
    assert deployment_evidence(tmp_path)[0] == "fail"
