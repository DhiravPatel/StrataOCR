"""SDK end-to-end through the real FastAPI app (TestClient as the injected httpx client)."""

from __future__ import annotations

import io
import time

import httpx
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from strataocr.api.app import create_app
from strataocr.api.settings import Settings
from strataocr.api.storage import Store
from strataocr.pipeline.schema import OCRResult
from strataocr.sdk import (
    AuthenticationError,
    ConflictError,
    NotFoundError,
    PermissionDeniedError,
    RateLimitError,
    ServerError,
    StrataOCRClient,
    StrataOCRError,
    TimeoutError,
    ValidationError,
)

BASE = "http://testserver"


def _pages(tiny_pages_dataset):
    return sorted((tiny_pages_dataset.parent / "images" / "test").glob("*.png"))


def _key(s: Settings, role: str, ws: str = "sdk-ws") -> str:
    st = Store(s.data_dir)
    return st.create_key(st.ensure_workspace(ws)["id"], role, role)[0]


@pytest.fixture(scope="module")
def env(tiny_models, tmp_path_factory):
    s = Settings(data_dir=tmp_path_factory.mktemp("sdk") / "var", artifacts=tiny_models["artifacts"], device="cpu",
                 rate_limit_per_minute=100_000)
    app = create_app(s)
    with TestClient(app) as tc:
        keys = {r: _key(s, r) for r in ("admin", "operator", "reviewer", "readonly")}
        yield tc, s, keys


def client(env, role="operator") -> StrataOCRClient:
    tc, _, keys = env
    return StrataOCRClient(BASE, keys[role], http_client=tc)


def test_health_capabilities_models(env):
    c = client(env, "readonly")
    h = c.health()
    assert h.live and h.ready and h.ready_error is None
    cap = c.capabilities()
    assert "csv" in cap.export_formats and cap.features["training_api"] is False
    assert all(lang["status"].startswith("experimental") for lang in cap.languages)
    fams = {m.family: m for m in c.list_models()}
    assert fams["strataocr-recognition-ctc"].active_version and fams["strataocr-detection-seg"].active_version


def test_ocr_image_end_to_end(env, tiny_pages_dataset):
    c = client(env)
    res = c.ocr_image(_pages(tiny_pages_dataset)[0], poll_interval=0.1, timeout=180)
    assert isinstance(res, OCRResult) and len(res.pages) == 1
    assert "smoke_test_model" in {w.code for w in res.warnings}
    assert res.source["filename"] == _pages(tiny_pages_dataset)[0].name


def test_ocr_pdf_end_to_end(env, tiny_pages_dataset):
    imgs = [Image.open(p).convert("L") for p in _pages(tiny_pages_dataset)[:2]]
    buf = io.BytesIO()
    imgs[0].save(buf, format="PDF", save_all=True, append_images=imgs[1:], resolution=100)
    c = client(env)
    doc = c.upload_document(buf.getvalue(), filename="two.pdf")
    assert doc.mime == "application/pdf" and doc.pages is None
    job = c.wait_for_job(c.create_job(doc.id).id, poll_interval=0.1, timeout=300)
    assert job.status == "succeeded", job
    res = c.get_result(job.id)
    assert len(res.pages) == 2 and c.get_document(doc.id).pages == 2


def test_ocr_pdf_from_path(env, tiny_pages_dataset, tmp_path):
    img = Image.open(_pages(tiny_pages_dataset)[1]).convert("L")
    pdf = tmp_path / "one.pdf"
    img.save(pdf, format="PDF", resolution=100)
    res = client(env).ocr_pdf(pdf, poll_interval=0.1, timeout=300)
    assert len(res.pages) == 1 and res.source["mime"] == "application/pdf"


def test_jobs_idempotency_export_delete(env, tiny_pages_dataset):
    c = client(env)
    data = _pages(tiny_pages_dataset)[0].read_bytes()
    d1 = c.upload_document(data, filename="a.png")
    d2 = c.upload_document(data, filename="b.png")
    j1 = c.create_job(d1.id, idempotency_key="sdk-idem-1")
    j1b = c.create_job(d1.id, idempotency_key="sdk-idem-1")  # caller retry: same job
    assert j1.id == j1b.id and j1.idempotency_key == "sdk-idem-1"
    with pytest.raises(ConflictError) as ei:
        c.create_job(d2.id, idempotency_key="sdk-idem-1")
    assert ei.value.status == 409 and ei.value.code == "conflict"
    auto = c.create_job(d2.id)
    assert auto.idempotency_key and auto.idempotency_key.startswith("sdk-")
    assert c.wait_for_job(j1.id, poll_interval=0.1, timeout=180).status == "succeeded"
    c.wait_for_job(auto.id, poll_interval=0.1, timeout=180)
    rev = client(env, "reviewer")
    for fmt in ("json", "txt", "md", "csv"):
        assert rev.export(d1.id, fmt)
    OCRResult.model_validate_json(rev.export(d1.id, "json"))
    with pytest.raises(PermissionDeniedError):
        client(env, "readonly").export(d1.id, "txt")
    with pytest.raises(ValidationError) as ei:
        rev.export(d1.id, "docx")
    assert ei.value.code == "validation_failed"
    c.delete_document(d1.id)
    with pytest.raises(NotFoundError) as ei:
        c.get_document(d1.id)
    assert ei.value.code == "not_found" and ei.value.request_id
    with pytest.raises(NotFoundError):
        c.get_result(j1.id)


def test_preview(env, tiny_pages_dataset):
    res = client(env).preview(_pages(tiny_pages_dataset)[0])
    assert isinstance(res, OCRResult) and res.document_id is None


def test_error_mapping(env, tiny_pages_dataset):
    tc, s, _ = env
    with pytest.raises(AuthenticationError) as ei:
        StrataOCRClient(BASE, "sk_strata_" + "x" * 43, http_client=tc).list_models()
    e = ei.value
    assert e.status == 401 and e.code == "unauthorized" and e.request_id and isinstance(e, StrataOCRError)
    with pytest.raises(PermissionDeniedError) as ei:
        client(env, "readonly").upload_document(_pages(tiny_pages_dataset)[0])
    assert ei.value.code == "forbidden"
    with pytest.raises(ValidationError) as ei:
        client(env).upload_document(b"<html>not an image</html>", filename="x.png")
    assert ei.value.code == "input_rejected" and ei.value.status == 400
    with pytest.raises(NotFoundError):
        client(env).get_job("f" * 32)
    doc = client(env).upload_document(_pages(tiny_pages_dataset)[0])
    st = tc.app.state.store
    ws = st.ensure_workspace("sdk-ws")["id"]
    job, _ = st.create_job(ws, doc.id, None, None)  # never enqueued -> stays queued
    with pytest.raises(ConflictError) as ei:
        client(env).get_result(job["id"])
    assert ei.value.code == "result_not_ready"
    with pytest.raises(TimeoutError) as ei:
        client(env).wait_for_job(job["id"], poll_interval=0.05, timeout=0.2)
    assert isinstance(ei.value, StrataOCRError)
    cancelled = client(env).cancel_job(job["id"])
    assert cancelled.status == "cancelled"


def test_rate_limit_error(tmp_path):
    s = Settings(data_dir=tmp_path / "var", artifacts=tmp_path / "none", device="cpu", rate_limit_per_minute=2)
    with TestClient(create_app(s)) as tc:
        c = StrataOCRClient(BASE, _key(s, "readonly"), http_client=tc)
        c.list_models()
        c.list_models()
        with pytest.raises(RateLimitError) as ei:
            c.list_models()
        assert ei.value.status == 429 and ei.value.retry_after and ei.value.retry_after >= 1


def _wait_running(c, job_id: str, timeout: float = 10.0) -> None:
    deadline = time.monotonic() + timeout
    while c.get_job(job_id).status != "running":
        assert time.monotonic() < deadline, "job never started running"
        time.sleep(0.05)


def test_server_errors_and_cancel_running_job(tmp_path, tiny_pages_dataset):
    # the test-only blocking fake (tests/integration/worker_fakes.py) holds the worker child; no results
    s = Settings(data_dir=tmp_path / "var", artifacts=tmp_path / "none", device="cpu", rate_limit_per_minute=10_000,
                 max_queue=1, shutdown_grace_s=0.5, worker_pipeline_factory="worker_fakes:blocking")
    app = create_app(s)
    with TestClient(app) as tc:
        c = StrataOCRClient(BASE, _key(s, "operator"), http_client=tc)
        doc = c.upload_document(_pages(tiny_pages_dataset)[0])
        j1 = c.create_job(doc.id)
        _wait_running(c, j1.id)
        c.create_job(doc.id)
        with pytest.raises(ServerError) as ei:
            c.create_job(doc.id)
        assert ei.value.code == "queue_full" and ei.value.status == 503
        c.cancel_job(j1.id)
        assert c.wait_for_job(j1.id, poll_interval=0.05, timeout=10).status == "cancelled"
        health = c.health()
        assert health.live and not health.ready and health.ready_error["code"] == "model_unavailable"


def test_no_hidden_retries_on_post():
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append((request.method, request.url.path, request.headers.get("idempotency-key")))
        return httpx.Response(503, json={"data": None, "meta": {"request_id": "r1", "api_version": "v1"},
                                         "error": {"code": "queue_full", "message": "busy"}})

    c = StrataOCRClient("http://api.local", "sk_strata_" + "k" * 43,
                        http_client=httpx.Client(transport=httpx.MockTransport(handler)))
    with pytest.raises(ServerError) as ei:
        c.create_job("a" * 32)
    assert ei.value.request_id == "r1" and ei.value.code == "queue_full"
    with pytest.raises(ServerError):
        c.upload_document(b"\x89PNG\r\n\x1a\n", filename="a.png")
    assert [m for m, _, _ in calls] == ["POST", "POST"]  # exactly one attempt each
    assert calls[0][2] and calls[0][2].startswith("sdk-")  # auto idempotency key sent
    assert calls[0][1] == "/api/v1/ocr/jobs"


def test_client_timeout_maps_to_sdk_timeout():
    def handler(request):
        raise httpx.ReadTimeout("slow", request=request)

    c = StrataOCRClient("http://api.local", "sk_strata_" + "k" * 43,
                        http_client=httpx.Client(transport=httpx.MockTransport(handler)))
    with pytest.raises(TimeoutError) as ei:
        c.get_job("a" * 32)
    assert ei.value.code == "client_timeout"


def test_profiles_partial_results_and_retry(tmp_path, tiny_pages_dataset):
    """REQ-BAT-001 through the SDK: partial jobs return their result (or raise with allow_partial=False); retry."""
    from strataocr.sdk.client import JobFailedError

    s = Settings(data_dir=tmp_path / "var", artifacts=tmp_path / "none", device="cpu", rate_limit_per_minute=10_000,
                 worker_pipeline_factory="worker_fakes:page_errors")
    with TestClient(create_app(s)) as tc:
        c = StrataOCRClient(BASE, _key(s, "operator"), http_client=tc)
        res = c.ocr_image(_pages(tiny_pages_dataset)[0], poll_interval=0.05, timeout=20)
        assert [p.error is None for p in res.pages] == [True, False]
        with pytest.raises(JobFailedError) as ei:
            c.ocr_image(_pages(tiny_pages_dataset)[0], poll_interval=0.05, timeout=20, allow_partial=False)
        assert ei.value.code == "partial"
        doc = c.upload_document(_pages(tiny_pages_dataset)[0])
        job = c.wait_for_job(c.create_job(doc.id).id, poll_interval=0.05, timeout=20)
        assert (job.status, job.profile, job.attempts) == ("partial", "balanced", 1)
        again = c.retry_job(job.id)
        # the fake worker may finish the retry before the response is built: only the attempt count is certain
        assert again.attempts == 2 and again.status in ("queued", "running", "partial")
        assert c.wait_for_job(job.id, poll_interval=0.05, timeout=20).status == "partial"
        with pytest.raises(ValidationError):
            c.create_job(doc.id, profile="turbo")
