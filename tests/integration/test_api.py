"""End-to-end REST API tests with really trained (tiny) models — no fake OCR results.

Fake pipelines are used only where noted to hold a worker busy (queue_full, cancel, timeout, crash
isolation); those tests never produce or assert OCR output. They run inside the worker child processes
(``worker_fakes.py``, selected via the test-only ``Settings.worker_pipeline_factory``).
"""

from __future__ import annotations

import json
import os
import sqlite3
import sys
import time
from pathlib import Path

import psutil
import pytest
from fastapi.testclient import TestClient
from worker_fakes import HANG_S, KILLED_WITHIN_S

from strataocr.api.app import create_app
from strataocr.api.settings import Settings
from strataocr.api.storage import Store
from strataocr.pipeline.schema import OCRResult


def page_png(tiny_pages_dataset) -> bytes:
    return sorted((tiny_pages_dataset.parent / "images" / "test").glob("*.png"))[0].read_bytes()


def make_settings(data_dir: Path, artifacts: Path, **kw) -> Settings:
    kw.setdefault("rate_limit_per_minute", 100_000)
    return Settings(data_dir=data_dir, artifacts=artifacts, device="cpu", **kw)


def make_key(settings: Settings, role: str, workspace: str = "ws-a") -> dict:
    st = Store(settings.data_dir)
    ws = st.ensure_workspace(workspace)
    raw, _ = st.create_key(ws["id"], f"{role}-key", role)
    return {"Authorization": f"Bearer {raw}"}


def upload(c: TestClient, h: dict, data: bytes, name: str = "page.png"):
    return c.post("/api/v1/documents", headers=h, files={"file": (name, data, "application/octet-stream")})


def wait_job(c: TestClient, h: dict, job_id: str, timeout: float = 180.0, until=("succeeded", "failed", "cancelled")):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        r = c.get(f"/api/v1/ocr/jobs/{job_id}", headers=h)
        assert r.status_code == 200, r.text
        if r.json()["data"]["status"] in until:
            return r.json()["data"]
        time.sleep(0.1)
    raise AssertionError(f"job {job_id} did not reach {until}")


# ----------------------------------------------------------------------------- real-model app
@pytest.fixture(scope="module")
def api(tiny_models, tmp_path_factory):
    s = make_settings(tmp_path_factory.mktemp("api") / "var", tiny_models["artifacts"])
    app = create_app(s)
    keys = {r: make_key(s, r) for r in ("admin", "operator", "reviewer", "readonly")}
    with TestClient(app) as c:
        yield c, s, keys, app


@pytest.fixture(scope="module")
def done_job(api, tiny_pages_dataset):
    c, s, keys, _ = api
    h = keys["operator"]
    doc = upload(c, h, page_png(tiny_pages_dataset)).json()["data"]
    r = c.post("/api/v1/ocr/jobs", headers={**h, "X-Request-ID": "req-e2e-1"}, json={"document_id": doc["id"]})
    assert r.status_code == 202, r.text
    job = wait_job(c, h, r.json()["data"]["id"])
    return doc, job


def test_health_live_and_ready(api):
    c, *_ = api
    r = c.get("/api/v1/health/live")
    assert r.status_code == 200 and r.json()["data"]["status"] == "live"
    assert r.json()["meta"]["api_version"] == "v1" and r.json()["error"] is None
    r = c.get("/api/v1/health/ready")
    assert r.status_code == 200, r.text
    d = r.json()["data"]
    assert set(d["models"]) == {"strataocr-recognition-ctc", "strataocr-detection-seg"}
    assert d["workers"] == 1


def test_security_headers_and_request_id(api):
    c, _, keys, _ = api
    r = c.get("/api/v1/health/live", headers={"X-Request-ID": "client-abc-123"})
    assert r.headers["x-request-id"] == "client-abc-123" == r.json()["meta"]["request_id"]
    assert r.headers["x-content-type-options"] == "nosniff"
    assert r.headers["content-security-policy"].startswith("default-src 'none'")
    assert r.headers["referrer-policy"] == "no-referrer"
    r = c.get("/api/v1/health/live", headers={"X-Request-ID": "bad id with spaces/../"})
    assert r.headers["x-request-id"] != "bad id with spaces/../"
    assert r.headers["x-request-id"] == r.json()["meta"]["request_id"]
    assert (
        "access-control-allow-origin"
        not in c.get("/api/v1/health/live", headers={"Origin": "https://evil.example"}).headers
    )


def test_capabilities(api):
    c, _, keys, _ = api
    assert c.get("/api/v1/capabilities").status_code == 401
    r = c.get("/api/v1/capabilities", headers=keys["readonly"])
    assert r.status_code == 200
    d = r.json()["data"]
    assert d["export_formats"] == ["json", "txt", "best_txt", "md", "csv", "html", "table_csv", "alto", "hocr", "pdf"]
    assert d["limits"]["max_document_pages"] == d["limits"]["max_pdf_pages"] and d["limits"]["max_total_pixels"] > 0
    assert d["limits"]["preview_max_bytes"] == 10 * 1024 * 1024
    # evidence-based (spec §24): no real test report for these models -> experimental, nothing supported
    assert all(lang["status"] == "experimental" and lang["maturity"] == "experimental" and lang["real_test"] is None
               for lang in d["languages"])
    assert {"en", "hi", "ta"} <= {lang["code"] for lang in d["languages"]}
    assert d["backend"]["selected"] == "cpu"
    assert d["features"]["training_api"] is False and d["features"]["model_promotion_api"] is False


def test_me_reports_caller_role_without_secrets(api):
    c, _, keys, _ = api
    assert c.get("/api/v1/me").status_code == 401
    for role, h in keys.items():
        r = c.get("/api/v1/me", headers=h)
        assert r.status_code == 200, r.text
        d = r.json()["data"]
        assert d["role"] == role and d["name"] == f"{role}-key" and d["key_id"]
        assert "capabilities:read" in d["permissions"]
        assert ("keys:manage" in d["permissions"]) == (role == "admin")
        raw = h["Authorization"].split(" ", 1)[1]
        assert raw not in r.text and "hash" not in r.text


def test_models_endpoints(api):
    c, _, keys, _ = api
    r = c.get("/api/v1/models", headers=keys["readonly"])
    fams = {m["family"]: m for m in r.json()["data"]}
    assert fams["strataocr-recognition-ctc"]["active_version"]
    rv = c.get("/api/v1/models/strataocr-recognition-ctc/versions", headers=keys["readonly"]).json()["data"]
    assert rv and all("artifact_dir" not in v for v in rv)
    ver = fams["strataocr-recognition-ctc"]["active_version"]
    path = f"/api/v1/models/strataocr-recognition-ctc/versions/{ver}"
    assert c.get(path, headers=keys["readonly"]).status_code == 403
    r = c.get(path, headers=keys["admin"])
    assert r.status_code == 200
    assert r.json()["data"]["provenance"]["model_version"] == ver
    assert "/Users/" not in r.text and "artifact_dir" not in r.json()["data"]
    assert c.get("/api/v1/models/nope/versions", headers=keys["readonly"]).status_code == 404


def test_upload_job_result_export_end_to_end(api, done_job):
    c, s, keys, _ = api
    h = keys["operator"]
    doc, job = done_job
    assert doc["mime"] == "image/png" and doc["filename"] == "page.png" and len(doc["sha256"]) == 64
    assert job["status"] == "succeeded", job
    assert job["progress"]["fraction"] == 1.0 and job["result_available"]
    r = c.get(f"/api/v1/ocr/jobs/{job['id']}/result", headers=keys["readonly"])
    assert r.status_code == 200
    res = OCRResult.model_validate(r.json()["data"])
    assert res.document_id == doc["id"] and res.request_id == "req-e2e-1"
    assert len(res.pages) == 1 and res.pages[0].error is None
    assert "smoke_test_model" in {w.code for w in res.warnings}
    d = c.get(f"/api/v1/documents/{doc['id']}", headers=keys["readonly"]).json()["data"]
    assert d["status"] == "succeeded" and d["pages"] == 1
    # result file stored under generated ids only
    rpath = c.app.state.store.result_path(_ws(s, "ws-a"), job["id"])
    assert rpath.is_file() and rpath.name == f"{job['id']}.json"
    formats = (("json", "application/json"), ("txt", "text/plain"), ("md", "text/markdown"), ("csv", "text/csv"))
    for fmt, media in formats:
        assert (
            c.get(f"/api/v1/documents/{doc['id']}/export", params={"format": fmt}, headers=keys["readonly"]).status_code
            == 403
        )
        r = c.get(f"/api/v1/documents/{doc['id']}/export", params={"format": fmt}, headers=keys["reviewer"])
        assert r.status_code == 200, r.text
        assert r.headers["content-type"].startswith(media)
        assert r.headers["content-disposition"] == f'attachment; filename="{doc["id"]}.{fmt}"'
        assert r.content
    OCRResult.model_validate_json(
        c.get(f"/api/v1/documents/{doc['id']}/export", params={"format": "json"}, headers=keys["reviewer"]).content
    )
    r = c.get(f"/api/v1/documents/{doc['id']}/export", params={"format": "exe"}, headers=keys["reviewer"])
    assert r.status_code == 422 and r.json()["error"]["code"] == "validation_failed"
    lst = c.get("/api/v1/ocr/jobs", headers=h, params={"status": "succeeded"}).json()
    assert job["id"] in {j["id"] for j in lst["data"]} and lst["meta"]["pagination"]["total"] >= 1
    docs = c.get("/api/v1/documents", headers=h, params={"status": "succeeded", "limit": 10}).json()
    assert doc["id"] in {x["id"] for x in docs["data"]}


def _ws(s: Settings, name: str) -> str:
    return Store(s.data_dir).ensure_workspace(name)["id"]


def test_result_conflict_when_not_succeeded(api, tiny_pages_dataset):
    c, _, keys, app = api
    h = keys["operator"]
    doc = upload(c, h, page_png(tiny_pages_dataset)).json()["data"]
    ws = _ws(app.state.settings, "ws-a")
    job, _ = app.state.store.create_job(ws, doc["id"], None, None)  # row only, never enqueued
    r = c.get(f"/api/v1/ocr/jobs/{job['id']}/result", headers=h)
    assert r.status_code == 409 and r.json()["error"]["code"] == "result_not_ready"
    r = c.get(f"/api/v1/documents/{doc['id']}/export", headers=keys["reviewer"])
    assert r.status_code == 409


def test_idempotency(api, tiny_pages_dataset):
    c, _, keys, _ = api
    h = keys["operator"]
    d1 = upload(c, h, page_png(tiny_pages_dataset)).json()["data"]
    d2 = upload(c, h, page_png(tiny_pages_dataset)).json()["data"]
    hk = {**h, "Idempotency-Key": "idem-key-1"}
    r1 = c.post("/api/v1/ocr/jobs", headers=hk, json={"document_id": d1["id"]})
    r2 = c.post("/api/v1/ocr/jobs", headers=hk, json={"document_id": d1["id"]})
    assert r1.status_code == 202 and r2.status_code == 200
    assert r1.json()["data"]["id"] == r2.json()["data"]["id"]
    assert r2.json()["meta"]["idempotent_replay"] is True
    r3 = c.post("/api/v1/ocr/jobs", headers=hk, json={"document_id": d2["id"]})
    assert r3.status_code == 409 and r3.json()["error"]["code"] == "conflict"
    bad = c.post("/api/v1/ocr/jobs", headers={**h, "Idempotency-Key": "bad key!"}, json={"document_id": d1["id"]})
    assert bad.status_code == 422
    assert c.post("/api/v1/ocr/jobs", headers=h, json={"document_id": d1["id"], "x": 1}).status_code == 422
    assert c.post("/api/v1/ocr/jobs", headers=h, json={"document_id": "0" * 32}).status_code == 404
    wait_job(c, h, r1.json()["data"]["id"])


def test_preview(api, tiny_pages_dataset):
    c, _, keys, _ = api
    files = {"file": ("p.png", page_png(tiny_pages_dataset), "image/png")}
    assert c.post("/api/v1/ocr/preview", headers=keys["reviewer"], files=files).status_code == 403
    r = c.post("/api/v1/ocr/preview", headers=keys["operator"], files=files)
    assert r.status_code == 200, r.text
    res = OCRResult.model_validate(r.json()["data"])
    assert res.document_id is None and len(res.pages) == 1
    r = c.post(
        "/api/v1/ocr/preview",
        headers=keys["operator"],
        files={"file": ("x.pdf", b"%PDF-1.4\n%fake\n", "application/pdf")},
    )
    assert r.status_code == 400 and r.json()["error"]["code"] == "input_rejected"


def test_delete_document(api, done_job, tiny_pages_dataset):
    c, s, keys, app = api
    h = keys["operator"]
    doc = upload(c, h, page_png(tiny_pages_dataset)).json()["data"]
    job = c.post("/api/v1/ocr/jobs", headers=h, json={"document_id": doc["id"]}).json()["data"]
    wait_job(c, h, job["id"])
    ws = _ws(s, "ws-a")
    upath = app.state.store.upload_path(ws, doc["id"])
    rpath = app.state.store.result_path(ws, job["id"])
    assert upath.is_file() and rpath.is_file()
    assert c.delete(f"/api/v1/documents/{doc['id']}", headers=keys["reviewer"]).status_code == 403
    r = c.delete(f"/api/v1/documents/{doc['id']}", headers=h)
    assert r.status_code == 200 and r.json()["data"]["deleted"] is True
    assert not upath.exists() and not rpath.exists()
    for path in (
        f"/api/v1/documents/{doc['id']}",
        f"/api/v1/ocr/jobs/{job['id']}",
        f"/api/v1/ocr/jobs/{job['id']}/result",
        f"/api/v1/documents/{doc['id']}/export",
    ):
        assert c.get(path, headers=keys["admin"]).status_code == 404, path
    assert c.delete(f"/api/v1/documents/{doc['id']}", headers=h).status_code == 404
    audit = c.get("/api/v1/audit", headers=keys["admin"]).json()["data"]
    actions = [(a["action"], a["target"]) for a in audit]
    assert ("document.delete", doc["id"]) in actions and ("document.upload", doc["id"]) in actions
    assert c.get("/api/v1/audit", headers=h).status_code == 403


def test_admin_keys_system_experiments_datasets(api, tiny_models):
    c, s, keys, _ = api
    a = keys["admin"]
    r = c.post("/api/v1/admin/keys", headers=a, json={"name": "ci", "role": "readonly"})
    assert r.status_code == 201
    new = r.json()["data"]
    assert new["key"].startswith("sk_strata_") and new["role"] == "readonly"
    assert c.post("/api/v1/admin/keys", headers=a, json={"name": "x", "role": "root"}).status_code == 422
    r = c.post("/api/v1/admin/keys", headers=keys["operator"], json={"name": "x", "role": "admin"})
    assert r.status_code == 403
    listed = c.get("/api/v1/admin/keys", headers=a).json()["data"]
    assert new["id"] in {k["id"] for k in listed} and all("key" not in k and "key_hash" not in k for k in listed)
    nh = {"X-API-Key": new["key"]}
    assert c.get("/api/v1/documents", headers=nh).status_code == 200
    assert c.delete(f"/api/v1/admin/keys/{new['id']}", headers=a).json()["data"]["revoked_at"]
    assert c.get("/api/v1/documents", headers=nh).status_code == 401
    sysr = c.get("/api/v1/system", headers=a)
    assert sysr.status_code == 200 and sysr.json()["data"]["backend"]["selected"] == "cpu"
    assert c.get("/api/v1/system", headers=keys["operator"]).status_code == 403
    exps = c.get("/api/v1/experiments", headers=a)
    assert exps.status_code == 200
    runs = exps.json()["data"]
    assert runs and all("run_dir" not in r for r in runs) and "/Users/" not in exps.text
    m = c.get(f"/api/v1/experiments/{runs[0]['run_id']}/metrics", headers=a)
    assert m.status_code == 200 and isinstance(m.json()["data"], list)
    assert c.get("/api/v1/experiments/nope/metrics", headers=a).status_code == 404
    assert c.get("/api/v1/experiments", headers=keys["operator"]).status_code == 403
    ds = c.get("/api/v1/datasets", headers=a)
    assert ds.status_code == 200 and ds.json()["data"] == []  # no datasets_root configured in this app


def test_datasets_listing(tmp_path, tiny_pages_dataset):
    s = make_settings(tmp_path / "var", tmp_path / "empty", datasets_root=tiny_pages_dataset.parent.parent)
    with TestClient(create_app(s)) as c:
        r = c.get("/api/v1/datasets", headers=make_key(s, "admin"))
    d = r.json()["data"]
    assert [x["id"] for x in d] == ["tiny-pages"]
    assert d[0]["splits"] == {"train": 6, "validation": 2, "test": 3}
    assert d[0]["license"]["spdx"] and d[0]["version"]


# ----------------------------------------------------------------------------- no-model app
def test_readiness_503_and_model_unavailable_job(tmp_path, tiny_pages_dataset):
    s = make_settings(tmp_path / "var", tmp_path / "empty-artifacts")
    with TestClient(create_app(s)) as c:
        r = c.get("/api/v1/health/ready")
        assert r.status_code == 503
        assert r.json()["data"] is None and r.json()["error"]["code"] == "model_unavailable"
        assert not (tmp_path / "empty-artifacts").exists()  # readiness probe has no side effects
        h = make_key(s, "operator")
        doc = upload(c, h, page_png(tiny_pages_dataset)).json()["data"]
        job = c.post("/api/v1/ocr/jobs", headers=h, json={"document_id": doc["id"]}).json()["data"]
        final = wait_job(c, h, job["id"])
        assert final["status"] == "failed" and final["error"]["code"] == "model_unavailable"
        r = c.get(f"/api/v1/ocr/jobs/{job['id']}/result", headers=h)
        assert r.status_code == 409
        r = c.post("/api/v1/ocr/preview", headers=h, files={"file": ("p.png", page_png(tiny_pages_dataset))})
        assert r.status_code == 503 and r.json()["error"]["code"] == "model_unavailable"
        assert c.get("/api/v1/models", headers=h).json()["data"] == []


def test_queue_full_and_cancel(tmp_path, tiny_pages_dataset):
    # the blocking fake holds the single worker child; it produces no results
    # A child that is still starting on a busy computer cannot answer a cancel: the default grace of 2 s would kill it.
    s = make_settings(tmp_path / "var", tmp_path / "empty", max_queue=1, workers=1, cancel_grace_s=KILLED_WITHIN_S,
                      worker_pipeline_factory="worker_fakes:blocking")
    app = create_app(s)
    with TestClient(app) as c:
        h = make_key(s, "operator")
        doc = upload(c, h, page_png(tiny_pages_dataset)).json()["data"]
        j1 = c.post("/api/v1/ocr/jobs", headers=h, json={"document_id": doc["id"]}).json()["data"]
        assert wait_job(c, h, j1["id"], until=("running",))["status"] == "running"
        j2 = c.post("/api/v1/ocr/jobs", headers=h, json={"document_id": doc["id"]})
        assert j2.status_code == 202
        j3 = c.post("/api/v1/ocr/jobs", headers={**h, "Idempotency-Key": "k3"}, json={"document_id": doc["id"]})
        assert j3.status_code == 503 and j3.json()["error"]["code"] == "queue_full"
        assert c.get("/api/v1/ocr/jobs", headers=h).json()["meta"]["pagination"]["total"] == 2
        # cancel the queued job: immediate
        r = c.post(f"/api/v1/ocr/jobs/{j2.json()['data']['id']}/cancel", headers=h)
        assert r.status_code == 200 and r.json()["data"]["status"] == "cancelled"
        # cancel the running job: cooperative cancel message to the child (no kill needed)
        r = c.post(f"/api/v1/ocr/jobs/{j1['id']}/cancel", headers=h)
        assert r.status_code == 200 and r.json()["data"]["cancel_requested"] is True
        final = wait_job(c, h, j1["id"])
        assert final["status"] == "cancelled" and final["error"]["code"] == "cancelled"
        r = c.post(f"/api/v1/ocr/jobs/{j1['id']}/cancel", headers=h)
        assert r.status_code == 200 and r.json()["data"]["status"] == "cancelled"
        # queue drained: the idempotent retry of the rejected request now succeeds
        j3b = c.post("/api/v1/ocr/jobs", headers={**h, "Idempotency-Key": "k3"}, json={"document_id": doc["id"]})
        assert j3b.status_code == 202
        c.post(f"/api/v1/ocr/jobs/{j3b.json()['data']['id']}/cancel", headers=h)
        assert app.state.jobs.job_workers[0].restarts == 0  # cooperative cancel did not kill the child
        pids = [w.pid for w in (*app.state.jobs.job_workers, *app.state.jobs.preview_workers)]
    assert app.state.jobs.alive_workers() == 0  # graceful shutdown joined the supervisor thread
    _assert_reaped(app, pids)


def _assert_reaped(app, pids):
    """Every worker child was joined (no zombies, nothing left running)."""
    assert all(w.proc is None for w in (*app.state.jobs.job_workers, *app.state.jobs.preview_workers))
    pids = [pid for pid in pids if pid is not None]  # preview children start lazily
    assert pids and os.getpid() not in pids
    assert not any(psutil.pid_exists(pid) for pid in pids)
    assert not psutil.Process().children(recursive=True) or all(
        ch.pid not in pids for ch in psutil.Process().children(recursive=True))


def test_job_timeout(tmp_path, tiny_pages_dataset):
    s = make_settings(tmp_path / "var", tmp_path / "empty", job_timeout_s=0.5,
                      worker_pipeline_factory="worker_fakes:blocking")
    app = create_app(s)
    with TestClient(app) as c:
        h = make_key(s, "operator")
        w = app.state.jobs.job_workers[0]
        pid0 = w.pid
        doc = upload(c, h, page_png(tiny_pages_dataset)).json()["data"]
        j = c.post("/api/v1/ocr/jobs", headers=h, json={"document_id": doc["id"]}).json()["data"]
        final = wait_job(c, h, j["id"])
        assert final["status"] == "failed" and final["error"]["code"] == "timeout"
        # hard timeout: the child was killed and replaced by a fresh one
        assert w.restarts == 1 and w.pid != pid0 and w.is_alive() and not psutil.pid_exists(pid0)


@pytest.mark.skipif(sys.platform == "win32", reason="process groups are POSIX-only")
def test_timeout_kill_reaches_grandchildren(tmp_path, tiny_pages_dataset):
    from worker_fakes import grandchild_pid_file

    pid_file = grandchild_pid_file(os.getpid())
    pid_file.unlink(missing_ok=True)
    for i, limit in enumerate((3.0, 20.0, 90.0)):  # a busy computer may kill the child before it starts anything
        s = make_settings(tmp_path / f"var{i}", tmp_path / "empty", job_timeout_s=limit,
                          worker_pipeline_factory="worker_fakes:spawns_grandchild")
        with TestClient(create_app(s)) as c:
            h = make_key(s, "operator")
            doc = upload(c, h, page_png(tiny_pages_dataset)).json()["data"]
            j = c.post("/api/v1/ocr/jobs", headers=h, json={"document_id": doc["id"]}).json()["data"]
            assert wait_job(c, h, j["id"])["error"]["code"] == "timeout"
        if pid_file.exists():
            break
    gpid = int(pid_file.read_text())
    pid_file.unlink()
    deadline = time.monotonic() + 60
    while psutil.pid_exists(gpid) and psutil.Process(gpid).status() != psutil.STATUS_ZOMBIE:
        assert time.monotonic() < deadline, "grandchild survived the process-group kill"
        time.sleep(0.05)


def test_cancel_kills_unresponsive_worker(tmp_path, tiny_pages_dataset):
    s = make_settings(tmp_path / "var", tmp_path / "empty", cancel_grace_s=0.3,
                      worker_pipeline_factory="worker_fakes:stubborn")
    app = create_app(s)
    with TestClient(app) as c:
        h = make_key(s, "operator")
        w = app.state.jobs.job_workers[0]
        pid0 = w.pid
        doc = upload(c, h, page_png(tiny_pages_dataset)).json()["data"]
        j = c.post("/api/v1/ocr/jobs", headers=h, json={"document_id": doc["id"]}).json()["data"]
        wait_job(c, h, j["id"], until=("running",))
        t0 = time.monotonic()
        assert c.post(f"/api/v1/ocr/jobs/{j['id']}/cancel", headers=h).status_code == 200
        final = wait_job(c, h, j["id"])
        assert final["status"] == "cancelled" and final["error"]["code"] == "cancelled"
        assert time.monotonic() - t0 < KILLED_WITHIN_S  # killed after the grace period, not after its sleep
        assert w.restarts == 1 and w.pid != pid0 and w.is_alive()


@pytest.mark.skipif(sys.platform == "win32", reason="RLIMIT_CPU is POSIX-only")
def test_worker_cpu_rlimit(tmp_path, tiny_pages_dataset):
    s = make_settings(tmp_path / "var", tmp_path / "empty", job_timeout_s=KILLED_WITHIN_S, worker_cpu_limit_s=1,
                      worker_pipeline_factory="worker_fakes:spinning")
    app = create_app(s)
    with TestClient(app) as c:
        h = make_key(s, "operator")
        doc = upload(c, h, page_png(tiny_pages_dataset)).json()["data"]
        j = c.post("/api/v1/ocr/jobs", headers=h, json={"document_id": doc["id"]}).json()["data"]
        final = wait_job(c, h, j["id"], timeout=HANG_S)  # SIGXCPU long before the wall-clock timeout
        assert final["status"] == "failed" and final["error"]["code"] == "timeout"
        assert "CPU" in final["error"]["message"]
        assert app.state.jobs.job_workers[0].restarts == 1


def test_shutdown_interrupts_running_job_and_reaps_children(tmp_path, tiny_pages_dataset):
    s = make_settings(tmp_path / "var", tmp_path / "empty", shutdown_grace_s=0.3, cancel_grace_s=0.3,
                      worker_pipeline_factory="worker_fakes:stubborn")
    app = create_app(s)
    st = Store(s.data_dir)
    with TestClient(app) as c:
        h = make_key(s, "operator")
        doc = upload(c, h, page_png(tiny_pages_dataset)).json()["data"]
        j = c.post("/api/v1/ocr/jobs", headers=h, json={"document_id": doc["id"]}).json()["data"]
        wait_job(c, h, j["id"], until=("running",))
        pids = [w.pid for w in (*app.state.jobs.job_workers, *app.state.jobs.preview_workers)]
        t0 = time.monotonic()
    assert time.monotonic() - t0 < KILLED_WITHIN_S
    row = st.get_job(_ws(s, "ws-a"), j["id"])
    assert row["status"] == "failed" and row["error_code"] == "interrupted"
    _assert_reaped(app, pids)


def test_worker_crash_isolation(tmp_path, tiny_pages_dataset):
    s = make_settings(tmp_path / "var", tmp_path / "empty", worker_pipeline_factory="worker_fakes:exploding")
    app = create_app(s)
    with TestClient(app) as c:
        h = make_key(s, "operator")
        doc = upload(c, h, page_png(tiny_pages_dataset)).json()["data"]
        for _ in range(2):
            j = c.post("/api/v1/ocr/jobs", headers=h, json={"document_id": doc["id"]}).json()["data"]
            final = wait_job(c, h, j["id"])
            assert final["status"] == "failed" and final["error"]["code"] == "internal_error"
            assert "/Users/" not in json.dumps(final)
        assert app.state.jobs.alive_workers() == 1
        assert app.state.jobs.job_workers[0].restarts == 0  # a Python exception does not kill the child


@pytest.mark.parametrize("marker,exit_desc", [(b"CRASH-EXIT", "exit code 139"), (b"CRASH-SEGV", "SIGSEGV")])
def test_worker_process_crash_is_isolated(tmp_path, tiny_pages_dataset, marker, exit_desc):
    if exit_desc == "SIGSEGV" and sys.platform == "win32":
        pytest.skip("POSIX signals")
    s = make_settings(tmp_path / "var", tmp_path / "empty", worker_pipeline_factory="worker_fakes:crashing")
    app = create_app(s)
    with TestClient(app) as c:
        h = make_key(s, "operator")
        w = app.state.jobs.job_workers[0]
        pid0 = w.pid
        bad = upload(c, h, page_png(tiny_pages_dataset) + marker).json()["data"]
        j = c.post("/api/v1/ocr/jobs", headers=h, json={"document_id": bad["id"]}).json()["data"]
        final = wait_job(c, h, j["id"])
        assert final["status"] == "failed" and final["error"]["code"] == "worker_crashed"
        assert exit_desc in final["error"]["message"]
        assert c.get("/api/v1/health/live").status_code == 200  # the API process is unaffected
        assert w.restarts == 1 and w.pid != pid0 and w.is_alive()
        # the next job is served by the fresh child (structured error from the fake, not a crash)
        good = upload(c, h, page_png(tiny_pages_dataset)).json()["data"]
        j2 = c.post("/api/v1/ocr/jobs", headers=h, json={"document_id": good["id"]}).json()["data"]
        final2 = wait_job(c, h, j2["id"])
        assert final2["status"] == "failed" and final2["error"]["code"] == "input_rejected"
        assert f"pid {w.pid}" in final2["error"]["message"]
        # preview crashes are isolated the same way
        r = c.post("/api/v1/ocr/preview", headers=h, files={"file": ("p.png", page_png(tiny_pages_dataset) + marker)})
        assert r.status_code == 500 and r.json()["error"]["code"] == "worker_crashed"
        assert app.state.jobs.preview_workers[0].restarts == 1
        r = c.post("/api/v1/ocr/preview", headers=h, files={"file": ("p.png", page_png(tiny_pages_dataset))})
        assert r.status_code == 400 and r.json()["error"]["code"] == "input_rejected"


def test_preview_timeout_kills_preview_worker(tmp_path, tiny_pages_dataset):
    s = make_settings(tmp_path / "var", tmp_path / "empty", preview_timeout_s=0.5,
                      worker_pipeline_factory="worker_fakes:stubborn")
    app = create_app(s)
    with TestClient(app) as c:
        h = make_key(s, "operator")
        pw = app.state.jobs.preview_workers[0]
        assert pw.pid is None  # preview children start on first use
        t0 = time.monotonic()
        r = c.post("/api/v1/ocr/preview", headers=h, files={"file": ("p.png", page_png(tiny_pages_dataset))})
        assert r.status_code == 504 and r.json()["error"]["code"] == "timeout"
        assert time.monotonic() - t0 < KILLED_WITHIN_S
        assert pw.restarts == 1 and pw.is_alive()
        pid1 = pw.pid
        r = c.post("/api/v1/ocr/preview", headers=h, files={"file": ("p.png", page_png(tiny_pages_dataset))})
        assert r.status_code == 504 and pw.restarts == 2 and pw.pid != pid1 and not psutil.pid_exists(pid1)
        assert app.state.jobs.job_workers[0].restarts == 0  # job workers are separate processes


def test_restart_marks_stale_jobs_interrupted(tmp_path, tiny_pages_dataset):
    s = make_settings(tmp_path / "var", tmp_path / "empty")
    st = Store(s.data_dir)
    ws = st.ensure_workspace("ws-a")["id"]
    doc = st.create_document(ws, "p.png", "image/png", page_png(tiny_pages_dataset), 1)
    j1, _ = st.create_job(ws, doc["id"], None, None)
    j2, _ = st.create_job(ws, doc["id"], None, None)
    st.mark_running(ws, j2["id"])
    with TestClient(create_app(s)):
        pass
    for j in (j1, j2):
        row = st.get_job(ws, j["id"])
        assert row["status"] == "failed" and row["error_code"] == "interrupted"


def test_retention_purge(tmp_path, tiny_pages_dataset):
    s = make_settings(tmp_path / "var", tmp_path / "empty", retention_days=7)
    st = Store(s.data_dir)
    ws = st.ensure_workspace("ws-a")["id"]
    old = st.create_document(ws, "old.png", "image/png", page_png(tiny_pages_dataset), 1)
    new = st.create_document(ws, "new.png", "image/png", page_png(tiny_pages_dataset), 1)
    with sqlite3.connect(s.db_path) as conn:
        conn.execute("UPDATE documents SET created_at='2000-01-01T00:00:00.000+00:00' WHERE id=?", (old["id"],))
    with TestClient(create_app(s)):
        pass
    assert not st.upload_path(ws, old["id"]).exists() and st.upload_path(ws, new["id"]).exists()
    ids = {d["id"] for d in st.list_documents(ws, 10, 0, None)[0]}
    assert ids == {new["id"]}


def test_schema_migration_table(tmp_path):
    st = Store(tmp_path / "var")
    from strataocr.api.storage import MIGRATIONS

    assert st.schema_version() == len(MIGRATIONS)
    assert Store(tmp_path / "var").migrate() == len(MIGRATIONS)  # idempotent
    with sqlite3.connect(st.db_path) as conn:
        assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"


def test_cli_admin_create_and_list_keys(tmp_path, capsys):
    from strataocr.cli.main import main

    data_dir = tmp_path / "var"
    assert (
        main(
            [
                "--json",
                "admin",
                "create-key",
                "--workspace",
                "team1",
                "--role",
                "reviewer",
                "--name",
                "laptop",
                "--data-dir",
                str(data_dir),
            ]
        )
        == 0
    )
    out = json.loads(capsys.readouterr().out)
    assert out["key"].startswith("sk_strata_") and out["role"] == "reviewer"
    assert main(["admin", "list-keys", "--data-dir", str(data_dir)]) == 0
    listing = capsys.readouterr().out
    assert "team1" in listing and "reviewer" in listing and out["key"] not in listing
    assert (
        main(
            [
                "admin",
                "create-key",
                "--workspace",
                "../bad",
                "--role",
                "admin",
                "--name",
                "x",
                "--data-dir",
                str(data_dir),
            ]
        )
        == 3  # spec v2 §18: a rejected workspace name is a validation failure
    )
    s = make_settings(data_dir, tmp_path / "empty")
    with TestClient(create_app(s)) as c:
        r = c.get("/api/v1/documents", headers={"Authorization": f"Bearer {out['key']}"})
        assert r.status_code == 200
        assert (
            c.post(
                "/api/v1/documents",
                headers={"Authorization": f"Bearer {out['key']}"},
                files={"file": ("a.png", b"\x89PNG\r\n\x1a\n" + b"0" * 32)},
            ).status_code
            == 403
        )


def test_settings_from_env(monkeypatch, tmp_path):
    monkeypatch.setenv("STRATAOCR_MAX_QUEUE", "3")
    monkeypatch.setenv("STRATAOCR_WORKERS", "2")
    monkeypatch.setenv("STRATAOCR_RATE_LIMIT_PER_MINUTE", "7")
    monkeypatch.setenv("STRATAOCR_CORS_ORIGINS", "http://localhost:5173, http://127.0.0.1:5173")
    monkeypatch.setenv("STRATAOCR_MAX_UPLOAD_BYTES", "1234")
    s = Settings.from_env(artifacts=tmp_path / "a", data_dir=tmp_path / "d")
    assert (s.max_queue, s.workers, s.rate_limit_per_minute, s.limits.max_bytes) == (3, 2, 7, 1234)
    assert s.cors_origins == ("http://localhost:5173", "http://127.0.0.1:5173")
    assert s.device == "auto" and s.data_dir == tmp_path / "d"
    with pytest.raises(ValueError):
        Settings(data_dir=tmp_path, artifacts=tmp_path, cors_origins=("*",))


def test_cors_only_for_configured_origins(tmp_path):
    s = make_settings(tmp_path / "var", tmp_path / "empty", cors_origins=("http://localhost:5173",))
    with TestClient(create_app(s)) as c:
        ok = c.get("/api/v1/health/live", headers={"Origin": "http://localhost:5173"})
        assert ok.headers.get("access-control-allow-origin") == "http://localhost:5173"
        bad = c.get("/api/v1/health/live", headers={"Origin": "https://evil.example"})
        assert "access-control-allow-origin" not in bad.headers


def test_page_image_and_searchable_pdf_export(api, done_job):
    import io

    import pypdfium2 as pdfium
    from PIL import Image

    c, s, keys, _ = api
    doc, job = done_job
    r = c.get(f"/api/v1/documents/{doc['id']}/pages/0/image", headers=keys["readonly"])
    assert r.status_code == 200 and r.headers["content-type"] == "image/png"
    res = OCRResult.model_validate(
        c.get(f"/api/v1/ocr/jobs/{job['id']}/result", headers=keys["readonly"]).json()["data"]
    )
    img = Image.open(io.BytesIO(r.content))
    assert img.size == (res.pages[0].width, res.pages[0].height)  # overlay geometry matches the served image
    assert c.get(f"/api/v1/documents/{doc['id']}/pages/5/image", headers=keys["readonly"]).status_code == 404
    r = c.get(f"/api/v1/documents/{doc['id']}/export?format=pdf", headers=keys["operator"])
    assert r.status_code == 200 and r.content.startswith(b"%PDF")
    text = pdfium.PdfDocument(r.content)[0].get_textpage().get_text_range()
    for word in res.pages[0].text.split()[:5]:
        assert word in text


def test_html_export_and_table_csv_refusal_without_tables(api, done_job):
    c, s, keys, _ = api
    doc, _job = done_job
    r = c.get(f"/api/v1/documents/{doc['id']}/export?format=html", headers=keys["operator"])
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/html")
    assert b"may contain recognition errors" in r.content
    r = c.get(f"/api/v1/documents/{doc['id']}/export?format=table_csv", headers=keys["operator"])
    assert r.status_code == 422 and r.json()["error"]["code"] == "validation_failed"  # no table: refused, not faked


def test_alto_and_hocr_exports(api, done_job):
    from xml.etree import ElementTree as ET

    c, s, keys, _ = api
    doc, _job = done_job
    r = c.get(f"/api/v1/documents/{doc['id']}/export?format=alto", headers=keys["operator"])
    assert r.status_code == 200 and r.headers["content-type"].startswith("application/xml")
    assert r.headers["content-disposition"] == f'attachment; filename="{doc["id"]}.alto.xml"'
    root = ET.fromstring(r.content)
    assert root.tag == "{http://www.loc.gov/standards/alto/ns-v4#}alto"
    r = c.get(f"/api/v1/documents/{doc['id']}/export?format=hocr", headers=keys["operator"])
    assert r.status_code == 200 and b'class="ocr_page"' in r.content
    assert r.headers["content-disposition"].endswith('.hocr.html"')
    caps = c.get("/api/v1/capabilities", headers=keys["readonly"]).json()["data"]
    assert {"alto", "hocr"} <= set(caps["export_formats"])


# ----------------------------------------------------------------------------- render children (T-041)
def render_fault_hook(task, payload, data):
    """Runs inside the render child (``Settings.worker_render_hook``); crashes/hangs on marker bytes only."""
    if b"CRASH-EXIT" in data:
        os._exit(139)
    if b"RENDER-HANG-MARKER" in data:
        time.sleep(HANG_S)


def _seed_result(store: Store, ws: str, doc_id: str, result: dict) -> str:
    """Attach a real OCR result (copied from the tiny-model run) to a document as a succeeded job."""
    job, _ = store.create_job(ws, doc_id, None, None)
    assert store.mark_running(ws, job["id"])
    rel = store.write_result(ws, job["id"], result)
    assert store.finish_job(ws, job["id"], "succeeded", result_path=rel)
    return job["id"]


def _two_page_pdf() -> bytes:
    import io

    import pypdfium2 as pdfium

    pdf = pdfium.PdfDocument.new()
    pdf.new_page(144, 216)
    pdf.new_page(216, 144)
    buf = io.BytesIO()
    pdf.save(buf)
    return buf.getvalue()


@pytest.fixture(scope="module")
def real_result(api, done_job) -> dict:
    c, _, keys, _ = api
    return c.get(f"/api/v1/ocr/jobs/{done_job[1]['id']}/result", headers=keys["readonly"]).json()["data"]


def test_render_crash_is_isolated(tmp_path, tiny_pages_dataset, real_result):
    # no models at all: render children never load the OCR pipeline
    s = make_settings(tmp_path / "var", tmp_path / "empty", worker_render_hook="test_api:render_fault_hook",
                      render_concurrency=1)
    app = create_app(s)
    with TestClient(app) as c:
        h = make_key(s, "operator")
        ws = _ws(s, "ws-a")
        rw = app.state.jobs.render_workers[0]
        assert rw.pid is None  # render children start on first use
        bad = upload(c, h, page_png(tiny_pages_dataset) + b"CRASH-EXIT").json()["data"]
        _seed_result(app.state.store, ws, bad["id"], real_result)
        r = c.get(f"/api/v1/documents/{bad['id']}/pages/0/image", headers=h)
        assert r.status_code == 500 and r.json()["error"]["code"] == "worker_crashed"
        assert c.get("/api/v1/health/live").status_code == 200  # the API process is unaffected
        assert rw.restarts == 1 and rw.is_alive()
        pid1 = rw.pid
        r = c.get(f"/api/v1/documents/{bad['id']}/export?format=pdf", headers=h)
        assert r.status_code == 500 and r.json()["error"]["code"] == "worker_crashed"
        assert rw.restarts == 2 and rw.pid != pid1 and not psutil.pid_exists(pid1)
        assert not app.state.store.page_cache_dir(ws, bad["id"]).exists()  # nothing cached for a failure
        # the fresh child serves the next request with a real render
        good = upload(c, h, page_png(tiny_pages_dataset)).json()["data"]
        _seed_result(app.state.store, ws, good["id"], real_result)
        r = c.get(f"/api/v1/documents/{good['id']}/pages/0/image", headers=h)
        assert r.status_code == 200 and r.content.startswith(b"\x89PNG")
        r = c.get(f"/api/v1/documents/{good['id']}/export?format=pdf", headers=h)
        assert r.status_code == 200 and r.content.startswith(b"%PDF")
        assert c.get(f"/api/v1/documents/{good['id']}/pages/1/image", headers=h).json()["error"]["code"] == "not_found"
        assert app.state.jobs.job_workers[0].restarts == 0  # job workers are separate processes
        pids = [w.pid for w in (*app.state.jobs.job_workers, *app.state.jobs.render_workers)]
        procs = c.get("/api/v1/system", headers=make_key(s, "admin")).json()["data"]["jobs"]["worker_processes"]
        assert procs["render"] == [{"alive": True, "restarts": 2}]
    assert all(w.proc is None for w in app.state.jobs.render_workers)
    assert not any(psutil.pid_exists(pid) for pid in pids if pid is not None)


def test_render_timeout_kills_render_worker(tmp_path, tiny_pages_dataset, real_result):
    s = make_settings(tmp_path / "var", tmp_path / "empty", worker_render_hook="test_api:render_fault_hook",
                      render_timeout_s=1.0, render_concurrency=1)
    app = create_app(s)
    with TestClient(app) as c:
        h = make_key(s, "operator")
        rw = app.state.jobs.render_workers[0]
        doc = upload(c, h, page_png(tiny_pages_dataset) + b"RENDER-HANG-MARKER").json()["data"]
        _seed_result(app.state.store, _ws(s, "ws-a"), doc["id"], real_result)
        t0 = time.monotonic()
        r = c.get(f"/api/v1/documents/{doc['id']}/pages/0/image", headers=h)
        assert r.status_code == 504 and r.json()["error"]["code"] == "timeout"
        assert time.monotonic() - t0 < KILLED_WITHIN_S  # killed at the render timeout, not after its sleep
        assert rw.restarts == 1 and rw.is_alive()
        pid1 = rw.pid
        r = c.get(f"/api/v1/documents/{doc['id']}/export?format=pdf", headers=h)
        assert r.status_code == 504 and r.json()["error"]["code"] == "timeout"
        assert rw.restarts == 2 and rw.pid != pid1 and not psutil.pid_exists(pid1)
        audit = c.get("/api/v1/audit", headers=make_key(s, "admin")).json()["data"]
        assert not any(a["action"] == "document.export" for a in audit)  # failed exports are not audited


def test_page_cache_is_used_and_dropped_on_delete(tmp_path, tiny_pages_dataset, monkeypatch):
    s = make_settings(tmp_path / "var", tmp_path / "empty")
    app = create_app(s)
    with TestClient(app) as c:
        h = make_key(s, "operator")
        ws = _ws(s, "ws-a")
        doc = upload(c, h, page_png(tiny_pages_dataset)).json()["data"]
        first = c.get(f"/api/v1/documents/{doc['id']}/pages/0/image", headers=h)
        assert first.status_code == 200
        cache_dir = app.state.store.page_cache_dir(ws, doc["id"])
        files = list(cache_dir.glob("*.png"))
        assert len(files) == 1 and files[0].read_bytes() == first.content
        assert cache_dir.is_relative_to(s.data_dir.resolve() / "cache" / "pages")

        def no_render(*a, **kw):
            raise AssertionError("cache miss: rendered again")

        monkeypatch.setattr(app.state.jobs, "run_render", no_render)
        second = c.get(f"/api/v1/documents/{doc['id']}/pages/0/image", headers=h)
        assert second.status_code == 200 and second.content == first.content
        assert c.delete(f"/api/v1/documents/{doc['id']}", headers=h).status_code == 200
        assert not cache_dir.exists()
        assert c.get(f"/api/v1/documents/{doc['id']}/pages/0/image", headers=h).status_code == 404


def test_api_process_never_decodes_for_page_image_or_pdf_export(api, done_job, monkeypatch):
    """Decoders/PDF builders are booby-trapped in the API process; the endpoints still work (render child)."""
    import io

    import cv2
    import PIL.Image
    import pypdfium2

    import strataocr.pipeline.searchable_pdf
    import strataocr.preprocessing.input
    import strataocr.preprocessing.pdf

    c, s, keys, app = api
    doc, job = done_job
    ws = _ws(s, "ws-a")
    app.state.store.drop_page_cache(ws, doc["id"])  # force a real render
    pdf_bytes = _two_page_pdf()

    def boom(*a, **kw):
        raise AssertionError("untrusted input decoded in the API process")

    with monkeypatch.context() as m:
        for mod, attr in ((strataocr.preprocessing.input, "decode_image"),
                          (strataocr.preprocessing.pdf, "rasterize_pdf"),
                          (strataocr.pipeline.searchable_pdf, "build_searchable_pdf"), (PIL.Image, "open"),
                          (cv2, "imencode"), (cv2, "imdecode"), (pypdfium2, "PdfDocument")):
            m.setattr(mod, attr, boom)
        img = c.get(f"/api/v1/documents/{doc['id']}/pages/0/image", headers=keys["readonly"])
        pdf = c.get(f"/api/v1/documents/{doc['id']}/export?format=pdf", headers=keys["operator"])
        pdf_doc = upload(c, keys["operator"], pdf_bytes, "two.pdf").json()["data"]
        p0 = c.get(f"/api/v1/documents/{pdf_doc['id']}/pages/1/image", headers=keys["readonly"])
        p2 = c.get(f"/api/v1/documents/{pdf_doc['id']}/pages/2/image", headers=keys["readonly"])
    assert img.status_code == 200 and img.headers["content-type"] == "image/png", img.text
    assert img.headers["cache-control"] == "private, max-age=300"
    assert pdf.status_code == 200 and pdf.headers["content-type"] == "application/pdf", pdf.text
    assert pdf.headers["content-disposition"] == f'attachment; filename="{doc["id"]}.pdf"'
    res = OCRResult.model_validate(
        c.get(f"/api/v1/ocr/jobs/{job['id']}/result", headers=keys["readonly"]).json()["data"])
    assert PIL.Image.open(io.BytesIO(img.content)).size == (res.pages[0].width, res.pages[0].height)
    assert len(pypdfium2.PdfDocument(pdf.content)) == len(res.pages)
    assert p0.status_code == 200 and PIL.Image.open(io.BytesIO(p0.content)).size[0] > PIL.Image.open(
        io.BytesIO(p0.content)).size[1]  # second page is landscape
    assert p2.status_code == 404 and p2.json()["error"]["code"] == "not_found"
    audit = c.get("/api/v1/audit", headers=keys["admin"]).json()["data"]
    assert any(a["action"] == "document.export" and a["detail"]["format"] == "pdf" for a in audit)


def test_page_cache_cap_evicts_oldest(tmp_path):
    import os
    import time

    from strataocr.api.storage import Store

    store = Store(tmp_path / "var")
    paths = []
    for i in range(5):
        p = store.page_cache_path("a" * 32, f"{i:032x}", 0, "0123456789abcdef")
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"x" * 1000)
        os.utime(p, (time.time() - 100 + i, time.time() - 100 + i))
        paths.append(p)
    assert store.enforce_page_cache_limit(2500) == 3
    assert [p.exists() for p in paths] == [False, False, False, True, True]


def test_metrics_endpoint_admin_only_prometheus(api, done_job):
    c, s, keys, _ = api
    assert c.get("/api/v1/health/live").status_code == 200
    assert c.get("/api/v1/metrics", headers=keys["readonly"]).status_code == 403
    r = c.get("/api/v1/metrics", headers=keys["admin"])
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/plain")
    body = r.text
    assert 'strataocr_http_requests_total{method="GET",route="/api/v1/health/live"' in body
    assert "strataocr_queue_depth" in body and 'strataocr_jobs{status="succeeded"}' in body
    assert "strataocr_worker_alive" in body
    assert "page.png" not in body  # no document names/content


def test_worker_hot_reloads_after_activation(tiny_models, tmp_path):
    """The worker child compares registry active versions before each job and reloads when they change."""
    import shutil
    import sqlite3

    from strataocr.api.worker import WorkerConfig, _ChildState

    art = tmp_path / "art"
    shutil.copytree(tiny_models["artifacts"], art)
    with sqlite3.connect(art / "registry.sqlite") as c:
        c.execute("UPDATE model_versions SET artifact_dir = replace(artifact_dir, ?, ?)",
                  (str(tiny_models["artifacts"].resolve()), str(art.resolve())))
    from strataocr.preprocessing.input import InputLimits

    state = _ChildState(WorkerConfig(artifacts=str(art), device="cpu", limits=InputLimits(), document_timeout_s=60))
    first = state.get_pipeline()
    assert state.get_pipeline() is first  # unchanged registry: cached
    with sqlite3.connect(art / "registry.sqlite") as c:
        c.execute("UPDATE active_models SET version = version WHERE 1=0")  # no-op keeps fingerprint
    assert state.get_pipeline() is first
    with sqlite3.connect(art / "registry.sqlite") as c:
        c.execute("UPDATE active_models SET updated_at = updated_at")  # still same versions
        fam, ver = c.execute("SELECT family, version FROM active_models LIMIT 1").fetchone()
        c.execute("INSERT INTO model_versions SELECT family, ? , task, status, artifact_dir, checkpoint_sha256, "
                  "provenance_json, registered_at, updated_at FROM model_versions WHERE family=? AND version=?",
                  (ver + ".copy", fam, ver))
        c.execute("UPDATE active_models SET version=? WHERE family=?", (ver + ".copy", fam))
    assert state.get_pipeline() is not first  # activation changed: reloaded


def test_worker_reloads_when_the_active_word_counts_change(tiny_models, tmp_path, monkeypatch):
    """Two workers of one server must not read with different language models (ADR-0047), and an activation while the
    models load must not be missed."""
    import shutil

    from strataocr.api.worker import WorkerConfig, _ChildState
    from strataocr.core.hashing import sha256_file
    from strataocr.pipeline.ocr import OCRPipeline
    from strataocr.preprocessing.input import InputLimits
    from strataocr.recognition.word_counts import FORMAT, activate_counts, counts_dir

    art = tmp_path / "art"
    art.mkdir()
    shutil.copy(tiny_models["artifacts"] / "registry.sqlite", art)
    for name in ("old-v1", "old-v2"):
        out = counts_dir(art, name)
        out.mkdir(parents=True)
        (out / "en.tsv").write_text(f"{name[:3]}\t2\n", encoding="utf-8")
        (out / "counts.json").write_text(json.dumps({"format": FORMAT, "files": {
            "en": {"sha256": sha256_file(out / "en.tsv")}}}), encoding="utf-8")
    state = _ChildState(WorkerConfig(artifacts=str(art), device="cpu", limits=InputLimits(), document_timeout_s=60))
    first = state.get_pipeline()
    assert first.cfg.word_counts == "" and state.get_pipeline() is first
    activate_counts(art, "old-v1")
    second = state.get_pipeline()
    assert second.cfg.word_counts == "old-v1" and state.get_pipeline() is second

    load = OCRPipeline.from_registry

    def slow_load(*args, **kwargs):
        pipe = load(*args, **kwargs)
        activate_counts(art, "old-v2")  # someone activates another set before this worker is ready
        return pipe

    activate_counts(art, None)
    with monkeypatch.context() as m:
        m.setattr(OCRPipeline, "from_registry", slow_load)
        assert state.get_pipeline().cfg.word_counts == ""
    assert state.get_pipeline().cfg.word_counts == "old-v2"


# ----------------------------------------------------------------------------- profiles, partial jobs, retry
FINAL = ("succeeded", "partial", "failed", "cancelled")


def test_partial_job_retry_and_limits(tmp_path, tiny_pages_dataset):
    """REQ-BAT-001: per-page failures make a job ``partial`` (result kept); failed, cancelled and partial jobs can be
    retried up to ``max_job_attempts`` runs; a job whose pages all failed is ``failed`` without a result."""
    from strataocr.core.errors import QueueFull

    s = make_settings(tmp_path / "var", tmp_path / "empty", worker_pipeline_factory="worker_fakes:page_errors")
    app = create_app(s)
    with TestClient(app) as c:
        h, ro = make_key(s, "operator"), make_key(s, "readonly")
        doc = upload(c, h, page_png(tiny_pages_dataset)).json()["data"]
        j = c.post("/api/v1/ocr/jobs", headers=h, json={"document_id": doc["id"]}).json()["data"]
        assert j["profile"] == "balanced" and j["attempts"] == 1
        final = wait_job(c, h, j["id"], until=FINAL)
        assert final["status"] == "partial" and final["result_available"] and final["progress"]["fraction"] == 1.0
        res = c.get(f"/api/v1/ocr/jobs/{j['id']}/result", headers=ro).json()["data"]
        assert [p["error"] is None for p in res["pages"]] == [True, False]
        assert c.get(f"/api/v1/documents/{doc['id']}/export?format=txt", headers=h).status_code == 200
        assert c.post(f"/api/v1/ocr/jobs/{j['id']}/cancel", headers=h).status_code == 409

        assert c.post(f"/api/v1/ocr/jobs/{j['id']}/retry", headers=ro).status_code == 403
        # a full queue leaves the job exactly as it was
        real_submit = app.state.jobs.submit

        def full(*a, **kw):
            raise QueueFull("queue is full")

        app.state.jobs.submit = full
        r = c.post(f"/api/v1/ocr/jobs/{j['id']}/retry", headers=h)
        assert r.status_code == 503 and r.json()["error"]["code"] == "queue_full"
        again = c.get(f"/api/v1/ocr/jobs/{j['id']}", headers=h).json()["data"]
        assert (again["status"], again["attempts"], again["result_available"]) == ("partial", 1, True)
        app.state.jobs.submit = real_submit

        for attempt in (2, 3):
            r = c.post(f"/api/v1/ocr/jobs/{j['id']}/retry", headers=h)
            assert r.status_code == 202, r.text
            assert r.json()["data"]["attempts"] == attempt  # status may already be final: the fake worker is fast
            final = wait_job(c, h, j["id"], until=FINAL)
            assert final["status"] == "partial" and final["attempts"] == attempt
        r = c.post(f"/api/v1/ocr/jobs/{j['id']}/retry", headers=h)
        assert r.status_code == 409 and "limit 3" in r.json()["error"]["message"]
        audit = c.get("/api/v1/audit?action=job.retry", headers=make_key(s, "admin")).json()["data"]
        assert sorted(e["detail"]["attempt"] for e in audit) == [2, 3]

        bad = upload(c, h, page_png(tiny_pages_dataset) + b"ALL-PAGES-FAIL").json()["data"]
        jb = c.post("/api/v1/ocr/jobs", headers=h, json={"document_id": bad["id"]}).json()["data"]
        final = wait_job(c, h, jb["id"], until=FINAL)
        assert final["status"] == "failed" and final["error"]["code"] == "timeout" and not final["result_available"]
        assert "all 2 page(s) failed" in final["error"]["message"]
        assert c.get(f"/api/v1/ocr/jobs/{jb['id']}/result", headers=h).status_code == 409
        assert c.post(f"/api/v1/ocr/jobs/{jb['id']}/retry", headers=h).status_code == 202
        assert c.post("/api/v1/ocr/jobs/" + "0" * 32 + "/retry", headers=h).status_code == 404

        # a profile the worker cannot provide fails the job with a validation error, never a silent fallback
        ja = c.post("/api/v1/ocr/jobs", headers=h, json={"document_id": doc["id"], "profile": "accurate"}).json()
        final = wait_job(c, h, ja["data"]["id"], until=FINAL)
        assert final["status"] == "failed" and final["error"]["code"] == "validation_failed"
        r = c.post("/api/v1/ocr/jobs", headers=h, json={"document_id": doc["id"], "profile": "turbo"})
        assert r.status_code == 422 and r.json()["error"]["code"] == "validation_failed"


def test_profiles_with_real_models(api, done_job, tiny_pages_dataset):
    """Spec v2 §14.2: profiles are listed in /capabilities, recorded on the job and in the result."""
    c, _, keys, _ = api
    h = keys["operator"]
    caps = c.get("/api/v1/capabilities", headers=keys["readonly"]).json()["data"]
    assert [p["name"] for p in caps["profiles"]] == ["fast", "balanced", "accurate"]
    assert [p["name"] for p in caps["profiles"] if p["default"]] == ["balanced"]
    doc, job = done_job
    assert job["profile"] == "balanced"
    assert c.get(f"/api/v1/ocr/jobs/{job['id']}/result", headers=h).json()["data"]["profile"] == "balanced"
    for name in ("fast", "accurate"):
        r = c.post("/api/v1/ocr/jobs", headers=h, json={"document_id": doc["id"], "profile": name})
        assert r.status_code == 202 and r.json()["data"]["profile"] == name
        final = wait_job(c, h, r.json()["data"]["id"])
        assert final["status"] == "succeeded", final
        res = c.get(f"/api/v1/ocr/jobs/{final['id']}/result", headers=h).json()["data"]
        assert res["profile"] == name and res["schema_version"] == "1.7"
    r = c.post("/api/v1/ocr/preview?profile=fast", headers=h, files={"file": ("p.png", page_png(tiny_pages_dataset))})
    assert r.status_code == 200 and r.json()["data"]["profile"] == "fast"
    assert c.post("/api/v1/ocr/preview?profile=x", headers=h,
                  files={"file": ("p.png", page_png(tiny_pages_dataset))}).status_code == 422
