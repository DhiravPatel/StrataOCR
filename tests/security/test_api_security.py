"""API security tests: authentication, roles, workspace isolation, input handling, safe errors."""

from __future__ import annotations

import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from strataocr.api.app import create_app
from strataocr.api.settings import Settings
from strataocr.api.storage import Store
from strataocr.preprocessing.input import InputLimits

ERROR_BODIES: list[str] = []


def page_png(tiny_pages_dataset) -> bytes:
    return sorted((tiny_pages_dataset.parent / "images" / "test").glob("*.png"))[0].read_bytes()


def settings(tmp: Path, artifacts: Path | None = None, **kw) -> Settings:
    kw.setdefault("rate_limit_per_minute", 100_000)
    return Settings(data_dir=tmp / "var", artifacts=artifacts or tmp / "no-artifacts", device="cpu", **kw)


def key(s: Settings, role: str, workspace: str = "ws-a") -> tuple[str, dict]:
    st = Store(s.data_dir)
    raw, meta = st.create_key(st.ensure_workspace(workspace)["id"], f"{role}@{workspace}", role)
    return raw, {"Authorization": f"Bearer {raw}"}


def record(r):
    if r.status_code >= 400:
        ERROR_BODIES.append(r.text)
        body = r.json()
        assert body["data"] is None and set(body["error"]) == {"code", "message"}
        assert body["meta"]["api_version"] == "v1" and body["meta"]["request_id"]
    return r


def upload(c, h, data: bytes, name: str = "p.png"):
    return record(c.post("/api/v1/documents", headers=h, files={"file": (name, data, "application/octet-stream")}))


def wait_done(c, h, job_id, timeout=180):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        d = c.get(f"/api/v1/ocr/jobs/{job_id}", headers=h).json()["data"]
        if d["status"] in ("succeeded", "failed", "cancelled"):
            return d
        time.sleep(0.1)
    raise AssertionError("job did not finish")


@pytest.fixture()
def app_noml(tmp_path):
    s = settings(tmp_path)
    with TestClient(create_app(s)) as c:
        yield c, s


# ----------------------------------------------------------------------------- authentication
def test_missing_and_bad_keys_are_401(app_noml):
    c, s = app_noml
    r = record(c.get("/api/v1/documents"))
    assert r.status_code == 401 and r.json()["error"]["code"] == "unauthorized"
    assert r.headers.get("www-authenticate") == "Bearer"
    for h in ({"Authorization": "Bearer sk_strata_" + "A" * 43}, {"X-API-Key": "nonsense"},
              {"Authorization": "Basic dXNlcjpwYXNz"}, {"Authorization": "Bearer "}):
        r = record(c.get("/api/v1/documents", headers=h))
        assert r.status_code == 401, h
    raw, h = key(s, "readonly")
    assert c.get("/api/v1/documents", headers=h).status_code == 200
    assert c.get("/api/v1/documents", headers={"X-API-Key": raw}).status_code == 200
    tampered = raw[:-1] + ("A" if raw[-1] != "A" else "B")  # same prefix, different secret
    assert record(c.get("/api/v1/documents", headers={"X-API-Key": tampered})).status_code == 401


def test_health_is_public_everything_else_requires_key(app_noml):
    c, _ = app_noml
    assert c.get("/api/v1/health/live").status_code == 200
    for method, path in (("GET", "/capabilities"), ("GET", "/models"), ("GET", "/documents"), ("GET", "/ocr/jobs"),
                         ("POST", "/ocr/jobs"), ("GET", "/system"), ("GET", "/audit"), ("GET", "/admin/keys"),
                         ("GET", "/experiments"), ("GET", "/datasets"), ("POST", "/ocr/preview"),
                         ("POST", "/documents")):
        r = record(c.request(method, "/api/v1" + path))
        assert r.status_code == 401, path


def test_training_and_promotion_not_exposed(app_noml):
    c, s = app_noml
    _, h = key(s, "admin")
    for method, path in (("POST", "/train"), ("POST", "/training/runs"), ("POST", "/models/x/versions/y/promote"),
                         ("POST", "/models/x/activate"), ("POST", "/models/x/rollback"), ("POST", "/models")):
        r = record(c.request(method, "/api/v1" + path, headers=h))
        assert r.status_code in (404, 405), path


def test_revoked_key_is_401(app_noml):
    c, s = app_noml
    _, admin = key(s, "admin")
    raw, h = key(s, "operator")
    assert c.get("/api/v1/documents", headers=h).status_code == 200
    kid = next(k["id"] for k in c.get("/api/v1/admin/keys", headers=admin).json()["data"] if k["role"] == "operator")
    assert c.delete(f"/api/v1/admin/keys/{kid}", headers=admin).status_code == 200
    r = record(c.get("/api/v1/documents", headers=h))
    assert r.status_code == 401 and r.json()["error"]["code"] == "unauthorized"


def test_keys_stored_hashed_only(app_noml):
    c, s = app_noml
    _, admin = key(s, "admin")
    created = c.post("/api/v1/admin/keys", headers=admin, json={"name": "k", "role": "readonly"}).json()["data"]
    raw_cli, _ = key(s, "operator")
    blob = b"".join(p.read_bytes() for p in s.data_dir.glob("metadata.sqlite*"))
    for raw in (created["key"], raw_cli):
        assert raw.encode() not in blob
        assert raw[16:].encode() not in blob  # the secret part beyond the stored prefix
        import hashlib

        assert hashlib.sha256(raw.encode()).hexdigest().encode() in blob


# ----------------------------------------------------------------------------- roles
def test_role_permissions(app_noml, tiny_pages_dataset):
    c, s = app_noml
    _, ro = key(s, "readonly")
    _, rv = key(s, "reviewer")
    _, op = key(s, "operator")
    r = upload(c, ro, page_png(tiny_pages_dataset))
    assert r.status_code == 403 and r.json()["error"]["code"] == "forbidden"
    assert upload(c, rv, page_png(tiny_pages_dataset)).status_code == 403
    doc = upload(c, op, page_png(tiny_pages_dataset)).json()["data"]
    assert record(c.post("/api/v1/ocr/jobs", headers=ro, json={"document_id": doc["id"]})).status_code == 403
    assert record(c.delete(f"/api/v1/documents/{doc['id']}", headers=ro)).status_code == 403
    assert c.get(f"/api/v1/documents/{doc['id']}", headers=ro).status_code == 200
    for h in (ro, rv, op):
        assert record(c.get("/api/v1/admin/keys", headers=h)).status_code == 403
        assert record(c.get("/api/v1/audit", headers=h)).status_code == 403
        assert record(c.post("/api/v1/admin/keys", headers=h, json={"name": "x", "role": "admin"})).status_code == 403


# ----------------------------------------------------------------------------- workspace isolation
def test_cross_workspace_access_is_404(tiny_models, tiny_pages_dataset, tmp_path):
    s = settings(tmp_path, tiny_models["artifacts"])
    with TestClient(create_app(s)) as c:
        _, a = key(s, "admin", "ws-a")
        _, b = key(s, "admin", "ws-b")
        doc = upload(c, a, page_png(tiny_pages_dataset)).json()["data"]
        job = c.post("/api/v1/ocr/jobs", headers=a, json={"document_id": doc["id"]}).json()["data"]
        assert wait_done(c, a, job["id"])["status"] == "succeeded"
        assert c.get(f"/api/v1/documents/{doc['id']}/pages/0/image", headers=a).status_code == 200  # now cached
        for method, path in (("GET", f"/documents/{doc['id']}"), ("GET", f"/ocr/jobs/{job['id']}"),
                             ("GET", f"/ocr/jobs/{job['id']}/result"), ("GET", f"/documents/{doc['id']}/export"),
                             ("GET", f"/documents/{doc['id']}/export?format=pdf"),
                             ("GET", f"/documents/{doc['id']}/pages/0/image"),
                             ("POST", f"/ocr/jobs/{job['id']}/cancel"), ("DELETE", f"/documents/{doc['id']}")):
            r = record(c.request(method, "/api/v1" + path, headers=b))
            assert r.status_code == 404 and r.json()["error"]["code"] == "not_found", path
        r = record(c.post("/api/v1/ocr/jobs", headers=b, json={"document_id": doc["id"]}))
        assert r.status_code == 404
        assert c.get("/api/v1/documents", headers=b).json()["data"] == []
        assert c.get("/api/v1/ocr/jobs", headers=b).json()["data"] == []
        assert all(e["target"] != doc["id"] for e in c.get("/api/v1/audit", headers=b).json()["data"])
        # keys of another workspace cannot be revoked/listed
        a_keys = c.get("/api/v1/admin/keys", headers=a).json()["data"]
        assert record(c.delete(f"/api/v1/admin/keys/{a_keys[0]['id']}", headers=b)).status_code == 404
        assert {k["id"] for k in c.get("/api/v1/admin/keys", headers=b).json()["data"]}.isdisjoint(
            {k["id"] for k in a_keys})
        # same idempotency key in another workspace is independent
        hk = {"Idempotency-Key": "shared-key"}
        ja = c.post("/api/v1/ocr/jobs", headers={**a, **hk}, json={"document_id": doc["id"]})
        doc_b = upload(c, b, page_png(tiny_pages_dataset)).json()["data"]
        jb = c.post("/api/v1/ocr/jobs", headers={**b, **hk}, json={"document_id": doc_b["id"]})
        assert ja.status_code == 202 and jb.status_code == 202 and ja.json()["data"]["id"] != jb.json()["data"]["id"]
        # the owner still has access
        assert c.get(f"/api/v1/ocr/jobs/{job['id']}/result", headers=a).status_code == 200
        wait_done(c, a, ja.json()["data"]["id"])
        wait_done(c, b, jb.json()["data"]["id"])


# ----------------------------------------------------------------------------- input handling
def test_path_traversal_filename_is_basename_only(app_noml, tiny_pages_dataset, tmp_path):
    c, s = app_noml
    _, op = key(s, "operator")
    data = page_png(tiny_pages_dataset)
    for evil, expected in (("../../../../tmp/evil.png", "evil.png"), ("..\\..\\windows\\evil2.png", "evil2.png"),
                           ("/etc/passwd", "passwd"), ("..", "upload"), ("a/b/../../c.png", "c.png")):
        r = upload(c, op, data, evil)
        assert r.status_code == 201, r.text
        doc = r.json()["data"]
        assert doc["filename"] == expected
        stored = Store(s.data_dir).upload_path(Store(s.data_dir).ensure_workspace("ws-a")["id"], doc["id"])
        assert stored.is_file() and stored.name == doc["id"]
    assert not (tmp_path / "tmp" / "evil.png").exists() and not Path("/tmp/evil.png").exists()
    files = [p for p in (s.data_dir / "uploads").rglob("*") if p.is_file()]
    assert len(files) == 5 and all(len(p.name) == 32 and p.parent.parent == s.data_dir / "uploads" for p in files)


def test_non_image_content_rejected(app_noml):
    c, s = app_noml
    _, op = key(s, "operator")
    for name, data in (("page.png", b"<!doctype html><script>alert(1)</script>"),
                       ("setup.png", b"MZ\x90\x00\x03\x00\x00\x00" + b"\x00" * 100),
                       ("x.png", b"#!/bin/sh\nrm -rf /\n"),
                       ("x.svg", b"<svg xmlns='http://www.w3.org/2000/svg'/>")):
        r = upload(c, op, data, name)
        assert r.status_code == 400 and r.json()["error"]["code"] == "input_rejected", name
    r = upload(c, op, b"", "empty.png")
    assert r.status_code == 400
    r = record(c.post("/api/v1/documents", headers=op, json={"file": "x"}))
    assert r.status_code == 400
    r = record(c.post("/api/v1/documents", headers=op, files={"other": ("a.png", b"\x89PNG\r\n\x1a\n")}))
    assert r.status_code == 400
    assert not any(p.is_file() for p in (s.data_dir / "uploads").rglob("*"))  # nothing rejected was stored


def test_oversized_upload_413(tmp_path):
    s = settings(tmp_path, limits=InputLimits(max_bytes=2000), preview_max_bytes=1000)
    with TestClient(create_app(s)) as c:
        _, op = key(s, "operator")
        png = b"\x89PNG\r\n\x1a\n" + b"\x00" * 4000
        r = upload(c, op, png)
        assert r.status_code == 413 and r.json()["error"]["code"] == "limit_exceeded"
        # declared Content-Length far beyond the limit is rejected before reading the body
        big = b"\x89PNG\r\n\x1a\n" + b"\x00" * 200_000
        r = upload(c, op, big)
        assert r.status_code == 413
        # chunked body without Content-Length: enforced while streaming

        def body():
            yield b"--BOUNDARY\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.png\"\r\n"
            yield b"Content-Type: image/png\r\n\r\n\x89PNG\r\n\x1a\n"
            for _ in range(50):
                yield b"\x00" * 8192
            yield b"\r\n--BOUNDARY--\r\n"

        r = record(c.post("/api/v1/documents", headers={**op, "Content-Type": "multipart/form-data; boundary=BOUNDARY"},
                          content=body()))
        assert r.status_code == 413
        big_preview = {"file": ("p.png", b"\x89PNG\r\n\x1a\n" + b"\0" * 1500)}
        r = record(c.post("/api/v1/ocr/preview", headers=op, files=big_preview))
        assert r.status_code == 413
        assert not any(p.is_file() for p in (s.data_dir / "uploads").rglob("*"))


def test_malformed_image_job_fails_safely(tiny_models, tmp_path):
    s = settings(tmp_path, tiny_models["artifacts"])
    with TestClient(create_app(s)) as c:
        _, op = key(s, "operator")
        doc = upload(c, op, b"\x89PNG\r\n\x1a\n" + b"garbage" * 50).json()["data"]
        job = c.post("/api/v1/ocr/jobs", headers=op, json={"document_id": doc["id"]}).json()["data"]
        final = wait_done(c, op, job["id"])
        assert final["status"] == "failed" and final["error"]["code"] == "input_rejected"


# ----------------------------------------------------------------------------- rate limiting
def test_rate_limit_429(tmp_path):
    s = settings(tmp_path, rate_limit_per_minute=5)
    with TestClient(create_app(s)) as c:
        _, h = key(s, "readonly")
        _, h2 = key(s, "readonly", "ws-b")
        codes = [c.get("/api/v1/documents", headers=h).status_code for _ in range(5)]
        assert codes == [200] * 5
        r = record(c.get("/api/v1/documents", headers=h))
        assert r.status_code == 429 and r.json()["error"]["code"] == "rate_limited"
        assert int(r.headers["retry-after"]) >= 1
        assert c.get("/api/v1/documents", headers=h2).status_code == 200  # buckets are per key
        # repeated failed authentication is throttled too
        bad = {"X-API-Key": "sk_strata_" + "Z" * 43}
        statuses = [c.get("/api/v1/documents", headers=bad).status_code for _ in range(7)]
        assert statuses[:5] == [401] * 5 and statuses[-1] == 429


# ----------------------------------------------------------------------------- safe errors
def test_internal_errors_are_generic(app_noml):
    c, s = app_noml
    _, h = key(s, "readonly")
    store = c.app.state.store

    def boom(*a, **kw):
        raise RuntimeError("secret detail at /Users/someone/private/file.py")

    store.list_documents = boom
    r = record(c.get("/api/v1/documents", headers=h))
    assert r.status_code == 500
    assert r.json()["error"] == {"code": "internal_error", "message": "internal server error"}
    assert "secret" not in r.text and r.headers["x-request-id"] == r.json()["meta"]["request_id"]


def test_strata_error_details_and_paths_never_exposed(app_noml):
    c, s = app_noml
    _, h = key(s, "readonly")
    from strataocr.core.errors import InputRejected

    def leak(*a, **kw):
        raise InputRejected("bad thing in /Users/someone/secret.png", details={"path": "/Users/someone/secret.png"})

    c.app.state.store.get_document = leak
    r = record(c.get("/api/v1/documents/" + "a" * 32, headers=h))
    assert r.status_code == 400 and "/Users/" not in r.text and "details" not in r.text


def test_unknown_routes_and_bad_ids(app_noml):
    c, s = app_noml
    _, h = key(s, "admin")
    for path in ("/api/v1/documents/..%2F..%2Fetc%2Fpasswd", "/api/v1/documents/%2e%2e", "/api/v1/nope",
                 "/api/v1/ocr/jobs/zzz/result", "/api/v1/documents/" + "A" * 32):
        r = record(c.get(path, headers=h))
        assert r.status_code == 404, path
    assert record(c.put("/api/v1/documents", headers=h)).status_code == 405
    assert record(c.get("/api/v1/documents", headers=h, params={"limit": 10_000})).status_code == 422


def test_structured_logs_have_no_filenames_keys_or_text(app_noml, tiny_pages_dataset, caplog):
    import json
    import logging

    c, s = app_noml
    raw, op = key(s, "operator")
    with caplog.at_level(logging.INFO, logger="strataocr.api"):
        r = upload(c, op, page_png(tiny_pages_dataset), "../private/very-secret-name.png")
        assert r.status_code == 201
        c.get("/api/v1/documents", headers={"X-API-Key": "sk_strata_" + "Q" * 43})
    lines = [rec.getMessage() for rec in caplog.records if rec.name.startswith("strataocr.api")]
    reqs = [json.loads(m) for m in lines if m.startswith("{")]
    assert any(e.get("event") == "request" and e.get("route") == "/api/v1/documents" and e.get("status") == 201
               and e.get("request_id") and "duration_ms" in e for e in reqs)
    blob = "\n".join(lines)
    assert "very-secret-name" not in blob and raw not in blob and "sk_strata_" not in blob


def test_cli_refuses_public_bind_without_flag():
    from strataocr.cli.main import main

    assert main(["serve", "--host", "0.0.0.0"]) == 2


def test_no_error_body_leaks_paths_or_tracebacks():
    """Runs last in this module: checks every error body recorded above."""
    assert ERROR_BODIES, "no error responses were recorded"
    for body in ERROR_BODIES:
        assert "/Users/" not in body and "Traceback" not in body and "/home/" not in body, body
        assert "sk_strata_" not in body


# ----------------------------------------------------------------------------- render children (T-041)
def test_render_errors_are_structured_and_path_free(tmp_path, tiny_pages_dataset):
    """Malformed/oversized uploads fail in the render child with the job error codes; nothing is cached."""
    s = settings(tmp_path, limits=InputLimits(max_side=16))
    app = create_app(s)
    with TestClient(app) as c:
        _, h = key(s, "operator")
        big = upload(c, h, page_png(tiny_pages_dataset)).json()["data"]
        r = record(c.get(f"/api/v1/documents/{big['id']}/pages/0/image", headers=h))
        assert r.status_code == 413 and r.json()["error"]["code"] == "limit_exceeded"
        broken = upload(c, h, b"\x89PNG\r\n\x1a\n" + b"\x00garbage" * 64).json()["data"]
        r = record(c.get(f"/api/v1/documents/{broken['id']}/pages/0/image", headers=h))
        assert r.status_code == 400 and r.json()["error"]["code"] == "input_rejected"
        for d in (big, broken):
            r = record(c.get(f"/api/v1/documents/{d['id']}/pages/999999999/image", headers=h))
            assert r.status_code == 404 and r.json()["error"]["code"] == "not_found"
            r = record(c.get(f"/api/v1/documents/{d['id']}/pages/-1/image", headers=h))
            assert r.status_code == 404
        assert not (s.data_dir / "cache" / "pages").exists() or not any((s.data_dir / "cache" / "pages").rglob("*.png"))
        assert all(w.restarts == 0 for w in app.state.jobs.render_workers)  # structured errors, not crashes
    for body in ERROR_BODIES:
        assert str(tmp_path) not in body and "/Users/" not in body


def test_render_test_hook_and_settings_not_request_or_env_controlled(monkeypatch, tmp_path):
    monkeypatch.setenv("STRATAOCR_WORKER_RENDER_HOOK", "os:_exit")
    monkeypatch.setenv("STRATAOCR_WORKER_PIPELINE_FACTORY", "os:_exit")
    monkeypatch.setenv("STRATAOCR_RENDER_CONCURRENCY", "3")
    monkeypatch.setenv("STRATAOCR_RENDER_TIMEOUT_S", "7.5")
    s = Settings.from_env(artifacts=tmp_path / "a", data_dir=tmp_path / "d")
    assert s.worker_render_hook is None and s.worker_pipeline_factory is None
    assert (s.render_concurrency, s.render_timeout_s) == (3, 7.5)
    for bad in ({"render_concurrency": 0}, {"render_timeout_s": 0}):
        with pytest.raises(ValueError):
            Settings(data_dir=tmp_path, artifacts=tmp_path, **bad)
