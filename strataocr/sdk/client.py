"""Typed Python client for the StrataOCR REST API (``/api/v1``).

- No automatic retries. ``create_job`` always sends an ``Idempotency-Key`` (generated when not given),
  so a caller may safely retry it with the same key.
- Errors raise :class:`StrataOCRError` subclasses carrying ``code``, ``status`` and ``request_id``.
- Pass ``http_client`` (any ``httpx.Client``, e.g. ``fastapi.testclient.TestClient(app)``) to inject
  a transport; otherwise the client owns an ``httpx.Client`` and closes it in :meth:`close`.
"""

from __future__ import annotations

import builtins
import contextlib
import time
import uuid
from pathlib import Path
from typing import Any

import httpx
from pydantic import BaseModel, ConfigDict

from strataocr.pipeline.schema import OCRResult

API_PREFIX = "/api/v1"
TERMINAL_STATUSES = ("succeeded", "partial", "failed", "cancelled")


# ============================================================================ exceptions
class StrataOCRError(Exception):
    def __init__(self, message: str, *, code: str = "error", status: int | None = None,
                 request_id: str | None = None):
        super().__init__(message)
        self.message = message
        self.code = code
        self.status = status
        self.request_id = request_id

    def __str__(self) -> str:
        bits = [f"[{self.code}] {self.message}"]
        if self.status is not None:
            bits.append(f"(HTTP {self.status}")
            bits[-1] += f", request_id={self.request_id})" if self.request_id else ")"
        return " ".join(bits)


class AuthenticationError(StrataOCRError):
    """401: missing, invalid or revoked API key."""


class PermissionDeniedError(StrataOCRError):
    """403: the key's role does not allow the action."""


class NotFoundError(StrataOCRError):
    """404: missing, or not in this key's workspace."""


class ConflictError(StrataOCRError):
    """409: e.g. idempotency key reused with a different body, or result not ready."""


class RateLimitError(StrataOCRError):
    """429. ``retry_after`` is the server's suggested wait in seconds (if sent)."""

    def __init__(self, *args, retry_after: float | None = None, **kw):
        super().__init__(*args, **kw)
        self.retry_after = retry_after


class ValidationError(StrataOCRError):
    """400/413/422: input rejected, limit exceeded or invalid request."""


class ServerError(StrataOCRError):
    """5xx: includes ``queue_full`` and ``model_unavailable`` (503)."""


class TimeoutError(StrataOCRError, builtins.TimeoutError):  # noqa: A001 - intentional, also a builtin TimeoutError
    """Client-side timeout (HTTP or ``wait_for_job``) or server ``timeout`` (504)."""


class JobFailedError(StrataOCRError):
    """Raised by the ``ocr_*`` conveniences when the job ends ``failed`` or ``cancelled``."""


# ============================================================================ response models
class _Model(BaseModel):
    model_config = ConfigDict(extra="allow")


class Health(_Model):
    live: bool
    ready: bool
    ready_error: dict | None = None
    detail: dict | None = None


class Capabilities(_Model):
    api_version: str
    export_formats: list[str]
    input_mime_types: list[str]
    limits: dict[str, Any]
    languages: list[dict[str, Any]]
    backend: dict[str, Any]
    features: dict[str, bool]


class ModelFamily(_Model):
    family: str
    task: str
    active_version: str | None = None
    active_status: str | None = None
    version_count: int


class Document(_Model):
    id: str
    filename: str
    mime: str
    bytes: int
    sha256: str
    pages: int | None = None
    created_at: str
    status: str


class JobError(_Model):
    code: str
    message: str | None = None


class Job(_Model):
    id: str
    document_id: str
    status: str
    error: JobError | None = None
    created_at: str
    started_at: str | None = None
    finished_at: str | None = None
    progress: dict[str, Any] = {}
    cancel_requested: bool = False
    result_available: bool = False
    idempotency_key: str | None = None
    profile: str = "balanced"
    attempts: int = 1

    @property
    def done(self) -> bool:
        return self.status in TERMINAL_STATUSES


_STATUS_ERRORS: dict[int, type[StrataOCRError]] = {
    400: ValidationError, 401: AuthenticationError, 403: PermissionDeniedError, 404: NotFoundError,
    409: ConflictError, 413: ValidationError, 422: ValidationError, 429: RateLimitError, 504: TimeoutError,
}


# ============================================================================ client
class StrataOCRClient:
    def __init__(self, base_url: str, api_key: str, timeout: float = 30.0, *,
                 http_client: httpx.Client | None = None):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._headers = {"Authorization": f"Bearer {api_key}", "Accept": "application/json"}
        self._owns_client = http_client is None
        self._http = http_client or httpx.Client(timeout=timeout, follow_redirects=False)

    # ------------------------------------------------------------------ plumbing
    def close(self) -> None:
        if self._owns_client:
            self._http.close()

    def __enter__(self) -> StrataOCRClient:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def _url(self, path: str) -> str:
        return f"{self.base_url}{API_PREFIX}{path}"

    def _send(self, method: str, path: str, *, headers: dict | None = None, **kw) -> httpx.Response:
        try:
            # timeout comes from the owned client (or the injected client's own configuration)
            return self._http.request(method, self._url(path), headers={**self._headers, **(headers or {})}, **kw)
        except httpx.TimeoutException as exc:
            raise TimeoutError(f"request timed out: {method} {path}", code="client_timeout") from exc
        except httpx.TransportError as exc:
            raise StrataOCRError(f"transport error: {type(exc).__name__}", code="transport_error") from exc

    @staticmethod
    def _raise_for(resp: httpx.Response) -> None:
        if resp.status_code < 400:
            return
        rid = resp.headers.get("x-request-id")
        code, message = "http_error", f"HTTP {resp.status_code}"
        try:
            body = resp.json()
            err = body.get("error") or {}
            code = err.get("code") or code
            message = err.get("message") or message
            rid = (body.get("meta") or {}).get("request_id") or rid
        except ValueError:
            pass
        cls = _STATUS_ERRORS.get(resp.status_code)
        if cls is None:
            cls = ServerError if resp.status_code >= 500 else StrataOCRError
        if cls is RateLimitError:
            ra = resp.headers.get("retry-after")
            raise RateLimitError(message, code=code, status=resp.status_code, request_id=rid,
                                 retry_after=float(ra) if ra and ra.replace(".", "", 1).isdigit() else None)
        raise cls(message, code=code, status=resp.status_code, request_id=rid)

    def _json(self, method: str, path: str, **kw) -> Any:
        resp = self._send(method, path, **kw)
        self._raise_for(resp)
        return resp.json()["data"]

    @staticmethod
    def _file_payload(path_or_bytes: str | Path | bytes, filename: str | None) -> tuple[str, bytes]:
        if isinstance(path_or_bytes, (bytes, bytearray, memoryview)):
            return filename or "upload", bytes(path_or_bytes)
        p = Path(path_or_bytes)
        return filename or p.name, p.read_bytes()

    # ------------------------------------------------------------------ health / metadata
    def health(self) -> Health:
        live = self._send("GET", "/health/live")
        ready = self._send("GET", "/health/ready")
        rbody: dict = {}
        with contextlib.suppress(ValueError):
            rbody = ready.json()
        return Health(live=live.status_code == 200, ready=ready.status_code == 200,
                      ready_error=rbody.get("error"), detail=rbody.get("data"))

    def capabilities(self) -> Capabilities:
        return Capabilities.model_validate(self._json("GET", "/capabilities"))

    def list_models(self) -> list[ModelFamily]:
        return [ModelFamily.model_validate(m) for m in self._json("GET", "/models")]

    # ------------------------------------------------------------------ documents
    def upload_document(self, path_or_bytes: str | Path | bytes, filename: str | None = None) -> Document:
        name, data = self._file_payload(path_or_bytes, filename)
        files = {"file": (name, data, "application/octet-stream")}
        return Document.model_validate(self._json("POST", "/documents", files=files))

    def get_document(self, document_id: str) -> Document:
        return Document.model_validate(self._json("GET", f"/documents/{document_id}"))

    def list_documents(self, limit: int = 50, offset: int = 0, status: str | None = None) -> list[Document]:
        params: dict[str, Any] = {"limit": limit, "offset": offset}
        if status:
            params["status"] = status
        return [Document.model_validate(d) for d in self._json("GET", "/documents", params=params)]

    def delete_document(self, document_id: str) -> None:
        self._json("DELETE", f"/documents/{document_id}")

    def export(self, document_id: str, fmt: str = "json") -> bytes:
        resp = self._send("GET", f"/documents/{document_id}/export", params={"format": fmt})
        self._raise_for(resp)
        return resp.content

    # ------------------------------------------------------------------ jobs
    def create_job(self, document_id: str, idempotency_key: str | None = None, profile: str = "balanced") -> Job:
        """Queue an OCR job. ``profile`` is ``fast``, ``balanced`` (default) or ``accurate`` (see ``/capabilities``)."""
        key = idempotency_key or f"sdk-{uuid.uuid4().hex}"
        data = self._json("POST", "/ocr/jobs", json={"document_id": document_id, "profile": profile},
                          headers={"Idempotency-Key": key})
        return Job.model_validate(data)

    def retry_job(self, job_id: str) -> Job:
        """Run a failed, cancelled or partial job again (same document and profile; the server limits attempts)."""
        return Job.model_validate(self._json("POST", f"/ocr/jobs/{job_id}/retry"))

    def get_job(self, job_id: str) -> Job:
        return Job.model_validate(self._json("GET", f"/ocr/jobs/{job_id}"))

    def wait_for_job(self, job_id: str, poll_interval: float = 0.5, timeout: float = 300.0) -> Job:
        deadline = time.monotonic() + timeout
        while True:
            job = self.get_job(job_id)
            if job.done:
                return job
            if time.monotonic() >= deadline:
                raise TimeoutError(f"job {job_id} still {job.status} after {timeout:g}s", code="wait_timeout")
            time.sleep(min(poll_interval, max(0.0, deadline - time.monotonic())))

    def cancel_job(self, job_id: str) -> Job:
        return Job.model_validate(self._json("POST", f"/ocr/jobs/{job_id}/cancel"))

    def get_result(self, job_id: str) -> OCRResult:
        return OCRResult.model_validate(self._json("GET", f"/ocr/jobs/{job_id}/result"))

    # ------------------------------------------------------------------ conveniences
    def _ocr_file(self, path: str | Path, poll_interval: float, timeout: float, profile: str,
                  allow_partial: bool) -> OCRResult:
        doc = self.upload_document(path)
        job = self.wait_for_job(self.create_job(doc.id, profile=profile).id, poll_interval=poll_interval,
                                timeout=timeout)
        if job.status != "succeeded" and not (allow_partial and job.status == "partial"):
            err = job.error or JobError(code=job.status, message=None)
            raise JobFailedError(err.message or f"job {job.status}", code=err.code)
        return self.get_result(job.id)

    def ocr_image(self, path: str | Path, *, poll_interval: float = 0.5, timeout: float = 300.0,
                  profile: str = "balanced", allow_partial: bool = True) -> OCRResult:
        """Upload an image, run an OCR job, wait for it and return the result."""
        return self._ocr_file(path, poll_interval, timeout, profile, allow_partial)

    def ocr_pdf(self, path: str | Path, *, poll_interval: float = 1.0, timeout: float = 900.0,
                profile: str = "balanced", allow_partial: bool = True) -> OCRResult:
        """Upload a PDF, run an OCR job, wait for it and return the result. A ``partial`` job (some pages failed)
        returns its result, whose failed pages carry ``error``; with ``allow_partial=False`` it raises instead."""
        return self._ocr_file(path, poll_interval, timeout, profile, allow_partial)

    def preview(self, path_or_bytes: str | Path | bytes, filename: str | None = None,
                profile: str = "balanced") -> OCRResult:
        """Synchronous single-image OCR (strict size limits; nothing is stored server-side)."""
        name, data = self._file_payload(path_or_bytes, filename)
        files = {"file": (name, data, "application/octet-stream")}
        return OCRResult.model_validate(self._json("POST", "/ocr/preview", files=files, params={"profile": profile}))
