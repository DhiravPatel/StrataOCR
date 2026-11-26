"""StrataOCR REST API (``/api/v1``), see docs/api/README.md and ADR-0010.

Not exposed over HTTP by design: training, model registration/promotion/activation/rollback
(CLI-only), arbitrary filesystem paths, model loading from client-supplied locations.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
import re
import sqlite3
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import anyio
from fastapi import APIRouter, Depends, FastAPI, Header, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, ConfigDict, Field
from starlette.datastructures import MutableHeaders, UploadFile
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.middleware.cors import CORSMiddleware

from strataocr import __version__
from strataocr.api.jobs import JobManager, safe_message
from strataocr.api.metrics import Metrics
from strataocr.api.security import Conflict, MethodNotAllowed, Principal, ResultNotReady, TokenBucket
from strataocr.api.settings import Settings
from strataocr.api.storage import JOB_STATUSES, ROLES, Store
from strataocr.core.errors import (
    Forbidden,
    InputRejected,
    LimitExceeded,
    ModelUnavailable,
    NotFound,
    QueueFull,
    RateLimited,
    StrataError,
    Unauthorized,
    ValidationFailed,
)
from strataocr.core.io import atomic_write_bytes
from strataocr.preprocessing.input import sniff_mime

API_VERSION = "v1"
PREFIX = "/api/v1"
REC_FAMILY = "strataocr-recognition-ctc"
DET_FAMILY = "strataocr-detection-seg"
LANGUAGE_STATUS = "experimental: synthetic-only evaluation"
_REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9-]{1,64}$")
_IDEMPOTENCY_RE = re.compile(r"^[A-Za-z0-9_.:-]{1,128}$")
_MULTIPART_OVERHEAD = 64 * 1024
SECURITY_HEADERS = {
    "x-content-type-options": "nosniff",
    "content-security-policy": "default-src 'none'; frame-ancestors 'none'",
    "referrer-policy": "no-referrer",
    "x-frame-options": "DENY",
    "cache-control": "no-store",
}

log = logging.getLogger("strataocr.api")


def _log(level: int, **fields: Any) -> None:
    log.log(level, json.dumps(fields, default=str, sort_keys=True))


class NotReady(StrataError):
    code = "not_ready"
    http_status = 503


# ============================================================================ envelope helpers
def _meta(request: Request, **extra: Any) -> dict:
    rid = getattr(request.state, "request_id", None)
    return {"request_id": rid, "api_version": API_VERSION, **extra}


def ok(request: Request, data: Any, status: int = 200, **meta: Any) -> JSONResponse:
    return JSONResponse({"data": data, "meta": _meta(request, **meta), "error": None}, status_code=status)


def _error_body(request_id: str | None, code: str, message: str) -> dict:
    return {"data": None, "meta": {"request_id": request_id, "api_version": API_VERSION},
            "error": {"code": code, "message": message}}


def error_response(request: Request, code: str, message: str, status: int,
                   headers: dict | None = None) -> JSONResponse:
    rid = getattr(request.state, "request_id", None)
    return JSONResponse(_error_body(rid, code, safe_message(message)), status_code=status, headers=headers)


_PATH_LIKE = re.compile(r"^(?:/|~|[A-Za-z]:[\\/])")


def redact_paths(obj: Any) -> Any:
    """Replace absolute filesystem paths with their basename (provenance and run metadata)."""
    if isinstance(obj, dict):
        return {k: redact_paths(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [redact_paths(v) for v in obj]
    if isinstance(obj, str) and _PATH_LIKE.match(obj):
        return "<redacted>/" + Path(obj.replace("\\", "/")).name
    return obj


# ============================================================================ middleware
class RequestContextMiddleware:
    metrics = None  # set per app in create_app

    """Request id, security headers, structured access log and a last-resort safe 500 handler."""

    def __init__(self, app, metrics=None):
        self.metrics = metrics
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        client_rid = None
        for k, v in scope.get("headers", []):
            if k == b"x-request-id":
                client_rid = v.decode("latin-1")
                break
        rid = client_rid if client_rid and _REQUEST_ID_RE.match(client_rid) else uuid.uuid4().hex
        state = scope.setdefault("state", {})
        state["request_id"] = rid
        t0 = time.perf_counter()
        info = {"status": 500, "started": False}

        async def send_wrapper(message):
            if message["type"] == "http.response.start":
                info["started"] = True
                info["status"] = message["status"]
                headers = MutableHeaders(scope=message)
                headers["x-request-id"] = rid
                for hk, hv in SECURITY_HEADERS.items():
                    if hk not in headers:
                        headers[hk] = hv
            await send(message)

        try:
            await self.app(scope, receive, send_wrapper)
        except Exception as exc:  # noqa: BLE001 - never leak tracebacks/paths to clients
            _log(logging.ERROR, event="unhandled_exception", request_id=rid, error_type=type(exc).__name__)
            log.debug("unhandled exception detail", exc_info=True)
            if not info["started"]:
                resp = JSONResponse(_error_body(rid, "internal_error", "internal server error"), status_code=500)
                await resp(scope, receive, send_wrapper)
        finally:
            route = scope.get("route")
            if self.metrics is not None:
                self.metrics.observe(scope.get("method") or "", getattr(route, "path", None) or "<unmatched>",
                                     info["status"], (time.perf_counter() - t0) * 1000)
            _log(logging.INFO, event="request", request_id=rid, method=scope.get("method"),
                 route=getattr(route, "path", None) or "<unmatched>", status=info["status"],
                 duration_ms=round((time.perf_counter() - t0) * 1000, 2), key_id=state.get("key_id"))


# ============================================================================ request bodies
class JobCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    document_id: str = Field(min_length=1, max_length=64)


class KeyCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(min_length=1, max_length=100)
    role: str


# ============================================================================ serializers
def doc_out(d: dict) -> dict:
    return {"id": d["id"], "filename": d["original_filename"], "mime": d["mime"], "bytes": d["bytes"],
            "sha256": d["sha256"], "pages": d["pages"], "created_at": d["created_at"],
            "status": d.get("latest_job_status") or "uploaded"}


def job_out(j: dict, cancel_requested: bool = False) -> dict:
    status = j["status"]
    fraction = {"queued": 0.0, "running": None, "succeeded": 1.0}.get(status)
    return {
        "id": j["id"], "document_id": j["document_id"], "status": status,
        "error": {"code": j["error_code"], "message": j["error_message"]} if j["error_code"] else None,
        "created_at": j["created_at"], "started_at": j["started_at"], "finished_at": j["finished_at"],
        "progress": {"stage": status, "fraction": fraction},
        "cancel_requested": cancel_requested or status == "cancelled",
        "result_available": status == "succeeded" and bool(j.get("result_path")),
        "idempotency_key": j.get("idempotency_key"),
    }


def key_out(k: dict) -> dict:
    return {"id": k["id"], "name": k["name"], "role": k["role"], "prefix": k["key_prefix"],
            "created_at": k["created_at"], "revoked_at": k["revoked_at"], "last_used_at": k["last_used_at"]}


# ============================================================================ upload reading
async def read_upload(request: Request, max_bytes: int) -> tuple[bytes, str | None]:
    """Read the single multipart ``file`` field, enforcing ``max_bytes`` while the body streams in."""
    ctype = request.headers.get("content-type", "")
    if not ctype.lower().startswith("multipart/form-data"):
        raise InputRejected("expected multipart/form-data with a 'file' field")
    budget = max_bytes + _MULTIPART_OVERHEAD
    cl = request.headers.get("content-length")
    if cl is not None:
        try:
            declared = int(cl)
        except ValueError:
            raise InputRejected("invalid Content-Length") from None
        if declared > budget:
            raise LimitExceeded(f"upload exceeds {max_bytes} bytes")
    received = 0
    upstream = request.receive

    async def capped_receive():
        nonlocal received
        message = await upstream()
        if message["type"] == "http.request":
            received += len(message.get("body", b""))
            if received > budget:
                raise LimitExceeded(f"upload exceeds {max_bytes} bytes")
        return message

    sub = Request(request.scope, capped_receive)
    form = await sub.form(max_files=1, max_fields=4, max_part_size=64 * 1024)
    try:
        file = form.get("file")
        if not isinstance(file, UploadFile):
            raise InputRejected("multipart field 'file' is required")
        data = await file.read(max_bytes + 1)
        if len(data) > max_bytes:
            raise LimitExceeded(f"upload exceeds {max_bytes} bytes")
        if not data:
            raise InputRejected("empty file")
        return data, file.filename
    finally:
        await form.close()


# ============================================================================ app factory
def _ensure_log_handler() -> None:
    """If nothing configured logging (e.g. under `strataocr serve`), emit JSON lines to stderr."""
    if not log.handlers and not logging.getLogger().handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(message)s"))
        log.addHandler(handler)
        log.setLevel(logging.INFO)


def create_app(settings: Settings) -> FastAPI:
    _ensure_log_handler()
    store = Store(settings.data_dir)
    manager = JobManager(settings, store)
    bucket = TokenBucket(settings.rate_limit_per_minute)
    auth_fail_bucket = TokenBucket(settings.rate_limit_per_minute)
    preview_sem = threading.BoundedSemaphore(settings.preview_concurrency)
    backend_cache: dict = {}

    def purge_expired() -> int:
        if settings.retention_days <= 0:
            return 0
        n = 0
        for ws, doc_id in store.expired_documents(settings.retention_days):
            try:
                manager.signal_document_deleted(store.delete_document(ws, doc_id))
                store.audit(ws, None, "document.retention_delete", doc_id, None,
                            {"retention_days": settings.retention_days})
                n += 1
            except NotFound:
                pass
        return n

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        manager.start()
        purged = purge_expired()
        stop_maintenance = threading.Event()

        def maintenance() -> None:
            # Periodic retention purge + cache cap; failures are logged, never fatal to the server.
            while not stop_maintenance.wait(settings.maintenance_interval_s):
                try:
                    n = purge_expired()
                    evicted = store.enforce_page_cache_limit(settings.page_cache_max_bytes) \
                        if settings.page_cache_max_bytes > 0 else 0
                    _log(logging.INFO, event="maintenance", purged_documents=n, evicted_cache_files=evicted)
                except Exception as exc:  # noqa: BLE001
                    _log(logging.ERROR, event="maintenance_failed", error=type(exc).__name__)

        maint = threading.Thread(target=maintenance, name="strataocr-maintenance", daemon=True)
        maint.start()
        _log(logging.INFO, event="startup", workers=settings.workers, max_queue=settings.max_queue,
             device=settings.device, purged_documents=purged, version=__version__)
        try:
            yield
        finally:
            stop_maintenance.set()
            maint.join(timeout=5)
            await anyio.to_thread.run_sync(manager.shutdown)
            _log(logging.INFO, event="shutdown")

    metrics = Metrics()
    app = FastAPI(title="StrataOCR API", version=__version__, lifespan=lifespan,
                  openapi_url=f"{PREFIX}/openapi.json", docs_url=None, redoc_url=None)
    app.state.settings = settings
    app.state.store = store
    app.state.jobs = manager
    app.state.purge_expired = purge_expired

    # ------------------------------------------------------------------ error handlers
    @app.exception_handler(StrataError)
    async def _strata_error(request: Request, exc: StrataError):
        if exc.http_status >= 500 and exc.code == "internal_error":
            _log(logging.ERROR, event="internal_error", request_id=getattr(request.state, "request_id", None))
            return error_response(request, "internal_error", "internal server error", 500)
        headers = getattr(exc, "headers", None)
        return error_response(request, exc.code, exc.message, exc.http_status, headers)  # details never exposed

    @app.exception_handler(RequestValidationError)
    async def _validation_error(request: Request, exc: RequestValidationError):
        parts = []
        for e in exc.errors()[:5]:
            loc = ".".join(str(x) for x in e.get("loc", ()) if x not in ("body",))
            parts.append(f"{loc}: {e.get('msg', 'invalid')}" if loc else str(e.get("msg", "invalid")))
        return error_response(request, "validation_failed", "; ".join(parts) or "invalid request", 422)

    @app.exception_handler(StarletteHTTPException)
    async def _http_error(request: Request, exc: StarletteHTTPException):
        codes = {400: "input_rejected", 401: Unauthorized.code, 403: Forbidden.code, 404: NotFound.code,
                 405: MethodNotAllowed.code, 413: LimitExceeded.code, 429: RateLimited.code}
        code = codes.get(exc.status_code, "internal_error" if exc.status_code >= 500 else "http_error")
        msg = str(exc.detail) if exc.status_code < 500 else "internal server error"
        if exc.status_code == 404:
            msg = "not found"
        return error_response(request, code, msg, exc.status_code)

    # ------------------------------------------------------------------ auth
    def authorize(request: Request, permission: str) -> Principal:
        raw = None
        auth = request.headers.get("authorization")
        if auth:
            scheme, _, token = auth.partition(" ")
            if scheme.lower() == "bearer":
                raw = token.strip()
        if not raw:
            raw = request.headers.get("x-api-key", "").strip() or None
        client = request.client.host if request.client else "unknown"
        if not raw:
            exc = Unauthorized("missing API key; send 'Authorization: Bearer <key>' or 'X-API-Key: <key>'")
            exc.headers = {"WWW-Authenticate": "Bearer"}  # type: ignore[attr-defined]
            raise exc
        row = store.authenticate(raw)
        if row is None:
            _log(logging.WARNING, event="auth_failed", request_id=getattr(request.state, "request_id", None))
            wait = auth_fail_bucket.take(f"ip:{client}")
            if wait > 0:
                rl = RateLimited("too many failed authentication attempts")
                rl.headers = {"Retry-After": str(max(1, int(wait + 0.999)))}  # type: ignore[attr-defined]
                raise rl
            exc = Unauthorized("invalid or revoked API key")
            exc.headers = {"WWW-Authenticate": "Bearer"}  # type: ignore[attr-defined]
            raise exc
        principal = Principal(key_id=row["id"], workspace_id=row["workspace_id"], role=row["role"], name=row["name"])
        request.state.key_id = principal.key_id
        wait = bucket.take(principal.key_id)
        if wait > 0:
            rl = RateLimited(f"rate limit of {settings.rate_limit_per_minute} requests/minute exceeded")
            rl.headers = {"Retry-After": str(max(1, int(wait + 0.999)))}  # type: ignore[attr-defined]
            raise rl
        if not principal.can(permission):
            raise Forbidden(f"role '{principal.role}' is not allowed to perform this action")
        return principal

    def require(permission: str):
        def dep(request: Request) -> Principal:
            return authorize(request, permission)

        return Depends(dep)

    def rid(request: Request) -> str | None:
        return getattr(request.state, "request_id", None)

    router = APIRouter(prefix=PREFIX)

    # ------------------------------------------------------------------ health (unauthenticated)
    @router.get("/health/live")
    def health_live(request: Request):
        return ok(request, {"status": "live", "version": __version__})

    def model_readiness() -> tuple[dict, list[str]]:
        found: dict = {}
        missing: list[str] = []
        if not (settings.artifacts / "registry.sqlite").is_file():
            return found, [REC_FAMILY, DET_FAMILY]
        from strataocr.registry.registry import ModelRegistry

        reg = ModelRegistry(settings.artifacts)
        for fam in (REC_FAMILY, DET_FAMILY):
            e = reg.active(fam)
            if e is None or not Path(e["artifact_dir"]).is_dir():
                missing.append(fam)
            else:
                found[fam] = {"version": e["version"], "status": e["status"]}
        return found, missing

    @router.get("/health/ready")
    def health_ready(request: Request):
        found, missing = model_readiness()
        if missing:
            raise ModelUnavailable(f"no active model resolves for: {', '.join(missing)}")
        if manager.alive_workers() == 0 or not manager.accepting:
            raise NotReady("job workers are not running")
        return ok(request, {"status": "ready", "models": found, "workers": manager.alive_workers(),
                            "queue_depth": manager.queue.qsize(), "max_queue": settings.max_queue})

    # ------------------------------------------------------------------ caller identity
    @router.get("/me")
    def me(request: Request, p: Principal = require("capabilities:read")):
        """Identity of the calling key (no secrets): lets clients such as Studio show the role."""
        from strataocr.api.security import PERMISSIONS

        return ok(request, {"key_id": p.key_id, "name": p.name, "role": p.role,
                            "permissions": sorted(PERMISSIONS.get(p.role, frozenset()))})

    # ------------------------------------------------------------------ capabilities / system
    def backend() -> dict:
        if not backend_cache:
            try:
                from strataocr.core.device import detect_device

                d = detect_device(settings.device)
                backend_cache.update({"requested": d.requested, "selected": d.selected, "reason": d.reason})
            except Exception as exc:  # noqa: BLE001
                backend_cache.update({"requested": settings.device, "selected": None,
                                      "reason": f"unavailable ({type(exc).__name__})"})
        return dict(backend_cache)

    @router.get("/capabilities")
    def capabilities(request: Request, p: Principal = require("capabilities:read")):
        from strataocr.core.unicode import LANGUAGE_SCRIPTS
        from strataocr.pipeline.export import FORMATS
        from strataocr.preprocessing.input import SIGNATURES

        lim = settings.limits
        return ok(request, {
            "api_version": API_VERSION,
            "export_formats": [*FORMATS, "pdf"],
            "input_mime_types": sorted(set(SIGNATURES.values()) | {"image/webp"}),
            "limits": {"max_upload_bytes": lim.max_bytes, "max_pixels": lim.max_pixels, "max_side": lim.max_side,
                       "min_side": lim.min_side, "max_pdf_pages": lim.max_pdf_pages, "pdf_dpi": lim.pdf_dpi,
                       "preview_max_bytes": settings.preview_limits.max_bytes, "preview_max_pages": 1,
                       "max_queue": settings.max_queue, "job_timeout_s": settings.job_timeout_s,
                       "rate_limit_per_minute": settings.rate_limit_per_minute},
            "languages": [{"code": code, "script": script, "status": LANGUAGE_STATUS}
                          for code, script in LANGUAGE_SCRIPTS.items()],
            "backend": backend(),
            "features": {"async_jobs": True, "preview": True, "searchable_pdf_export": True, "tables": False,
                         "training_api": False, "model_promotion_api": False},
        })

    @router.get("/system")
    def system(request: Request, p: Principal = require("system:read")):
        import shutil

        import psutil

        vm = psutil.virtual_memory()
        disk = shutil.disk_usage(settings.data_dir)
        try:
            from strataocr.core.device import detect_device

            dev = detect_device(settings.device).to_dict()
        except Exception as exc:  # noqa: BLE001
            dev = {"requested": settings.device, "selected": None, "reason": f"unavailable ({type(exc).__name__})"}
        return ok(request, {
            "version": __version__,
            "cpu": {"count": psutil.cpu_count(), "percent": psutil.cpu_percent(interval=None)},
            "memory": {"total_bytes": vm.total, "available_bytes": vm.available, "percent": vm.percent},
            "disk": {"data_dir_free_bytes": disk.free, "data_dir_total_bytes": disk.total},
            "backend": dev,
            "jobs": {"workers": settings.workers, "alive_workers": manager.alive_workers(),
                     "queue_depth": manager.queue.qsize(), "max_queue": settings.max_queue,
                     "worker_processes": manager.worker_processes()},
            "metadata_schema_version": store.schema_version(),
        })

    # ------------------------------------------------------------------ models (read-only)
    def registry_rows(family: str | None = None) -> list[dict]:
        if not (settings.artifacts / "registry.sqlite").is_file():
            return []
        from strataocr.registry.registry import ModelRegistry

        rows = ModelRegistry(settings.artifacts).list(family)
        return [{k: v for k, v in r.items() if k != "artifact_dir"} for r in rows]

    @router.get("/models")
    def list_models(request: Request, p: Principal = require("models:read")):
        fams: dict[str, dict] = {}
        for r in registry_rows():
            f = fams.setdefault(r["family"], {"family": r["family"], "task": r["task"], "active_version": None,
                                              "active_status": None, "version_count": 0})
            f["version_count"] += 1
            if r["active"]:
                f["active_version"], f["active_status"] = r["version"], r["status"]
        return ok(request, sorted(fams.values(), key=lambda f: f["family"]))

    @router.get("/models/{family}/versions")
    def list_model_versions(family: str, request: Request, p: Principal = require("models:read")):
        rows = registry_rows(family)
        if not rows:
            raise NotFound("model family not found")
        return ok(request, rows)

    @router.get("/models/{family}/versions/{version}")
    def get_model_version(family: str, version: str, request: Request,
                          p: Principal = require("models:provenance")):
        if not (settings.artifacts / "registry.sqlite").is_file():
            raise NotFound("model version not found")
        from strataocr.registry.registry import ModelRegistry

        e = ModelRegistry(settings.artifacts).get(family, version)
        e.pop("artifact_dir", None)
        return ok(request, redact_paths(e))

    # ------------------------------------------------------------------ documents
    @router.post("/documents")
    async def upload_document(request: Request, p: Principal = require("documents:write")):
        data, filename = await read_upload(request, settings.limits.max_bytes)
        mime = sniff_mime(data)  # by content; raises input_rejected
        pages = None if mime == "application/pdf" else 1
        doc = await anyio.to_thread.run_sync(lambda: store.create_document(p.workspace_id, filename, mime, data, pages))
        await anyio.to_thread.run_sync(lambda: store.audit(
            p.workspace_id, p.key_id, "document.upload", doc["id"], rid(request),
            {"mime": mime, "bytes": len(data), "sha256": doc["sha256"]}))
        return ok(request, doc_out(doc), 201)

    @router.get("/documents")
    def list_documents(request: Request, limit: int = Query(50, ge=1, le=200), offset: int = Query(0, ge=0),
                       status: str | None = Query(None), p: Principal = require("documents:read")):
        if status is not None and status not in ("uploaded", *JOB_STATUSES):
            raise ValidationFailed(f"status must be one of uploaded, {', '.join(JOB_STATUSES)}")
        rows, total = store.list_documents(p.workspace_id, limit, offset, status)
        return ok(request, [doc_out(d) for d in rows], pagination={"limit": limit, "offset": offset, "total": total})

    @router.get("/documents/{document_id}")
    def get_document(document_id: str, request: Request, p: Principal = require("documents:read")):
        return ok(request, doc_out(store.get_document(p.workspace_id, document_id)))

    @router.delete("/documents/{document_id}")
    def delete_document(document_id: str, request: Request, p: Principal = require("documents:delete")):
        job_ids = store.delete_document(p.workspace_id, document_id)
        manager.signal_document_deleted(job_ids)
        store.audit(p.workspace_id, p.key_id, "document.delete", document_id, rid(request), {"jobs": len(job_ids)})
        return ok(request, {"id": document_id, "deleted": True})

    # Untrusted uploads are decoded (and searchable PDFs built) only in render worker children (T-041).
    render_variant = hashlib.sha256(json.dumps(dataclasses.asdict(settings.limits), sort_keys=True)
                                    .encode()).hexdigest()[:16]  # cache key part: decode limits

    def render_page_png(workspace_id: str, document_id: str, page_index: int) -> bytes:
        """PNG of one page from the on-disk cache or a render child; geometry matches OCR results."""
        cache = store.page_cache_path(workspace_id, document_id, page_index, render_variant)
        use_cache = settings.page_cache_max_bytes > 0
        if use_cache:
            try:
                return cache.read_bytes()
            except FileNotFoundError:
                pass
        png = manager.run_render("page_image", str(store.upload_path(workspace_id, document_id)),
                                 page_index=page_index)
        if not use_cache:
            return png
        atomic_write_bytes(cache, png)
        if len(png) > settings.page_cache_max_bytes // 4:  # one huge page: enforce the cap right away
            store.enforce_page_cache_limit(settings.page_cache_max_bytes)
        try:  # deleted while rendering: delete_document marks first, then drops the cache
            store.get_document(workspace_id, document_id)
        except NotFound:
            store.drop_page_cache(workspace_id, document_id)
            raise
        return png

    @router.get("/documents/{document_id}/pages/{page_index}/image")
    def page_image(document_id: str, page_index: int, request: Request, p: Principal = require("documents:read")):
        store.get_document(p.workspace_id, document_id)  # workspace-scoped existence check (404 otherwise)
        if not 0 <= page_index < 1_000_000:
            raise NotFound("page not found")
        png = render_page_png(p.workspace_id, document_id, page_index)
        return Response(png, media_type="image/png", headers={"Cache-Control": "private, max-age=300"})

    @router.get("/metrics")
    def metrics_endpoint(request: Request, p: Principal = require("system:read")):
        """Prometheus text format (admin only). Contains no document content or per-workspace data."""
        wp = manager.worker_processes()
        gauges = {
            "strataocr_queue_depth": [({}, manager.queue.qsize())],
            "strataocr_queue_capacity": [({}, settings.max_queue)],
            "strataocr_jobs": [({"status": s}, n) for s, n in sorted(store.job_status_counts().items())],
            "strataocr_worker_alive": [({"pool": pool, "slot": str(i)}, int(w["alive"]))
                                       for pool, ws in wp.items() for i, w in enumerate(ws)],
            "strataocr_worker_restarts": [({"pool": pool, "slot": str(i)}, w["restarts"])
                                          for pool, ws in wp.items() for i, w in enumerate(ws)],
        }
        return Response(metrics.render(gauges), media_type="text/plain; version=0.0.4; charset=utf-8")

    @router.get("/documents/{document_id}/export")
    def export_document(document_id: str, request: Request, format: str = Query("json", max_length=16),
                        table: int = Query(0, ge=0, le=10_000),
                        p: Principal = require("results:export")):
        from strataocr.pipeline.export import export_result
        from strataocr.pipeline.schema import OCRResult

        store.get_document(p.workspace_id, document_id)
        job = store.latest_succeeded_job(p.workspace_id, document_id)
        if job is None:
            raise ResultNotReady("document has no succeeded OCR job")
        result = OCRResult.model_validate(store.read_result(p.workspace_id, job))
        if format == "pdf":
            content = manager.run_render("searchable_pdf", str(store.upload_path(p.workspace_id, document_id)),
                                         result_json=result.model_dump_json())
            media = "application/pdf"
        else:
            content, media = export_result(result, format, table_index=table)
        store.audit(p.workspace_id, p.key_id, "document.export", document_id, rid(request),
                    {"format": format, "job_id": job["id"]})
        ext = {"table_csv": f"table{table}.csv"}.get(format, format)
        return Response(content, media_type=media, headers={
            "Content-Disposition": f'attachment; filename="{document_id}.{ext}"'})

    # ------------------------------------------------------------------ jobs
    @router.post("/ocr/jobs")
    def create_job(body: JobCreate, request: Request, idempotency_key: str | None = Header(None),
                   p: Principal = require("jobs:write")):
        if idempotency_key is not None and not _IDEMPOTENCY_RE.match(idempotency_key):
            raise ValidationFailed("Idempotency-Key must match [A-Za-z0-9_.:-]{1,128}")
        try:
            job, created = store.create_job(p.workspace_id, body.document_id, idempotency_key, rid(request))
        except sqlite3.IntegrityError:  # concurrent request with the same Idempotency-Key won the insert
            job, created = store.create_job(p.workspace_id, body.document_id, idempotency_key, rid(request))
        if not created:
            if job["document_id"] != body.document_id:
                raise Conflict("Idempotency-Key was already used with a different request body")
            return ok(request, job_out(job, manager.cancel_requested(job["id"])), 200, idempotent_replay=True)
        try:
            manager.submit(p.workspace_id, job["id"])
        except QueueFull:
            store.discard_job(p.workspace_id, job["id"])
            raise
        store.audit(p.workspace_id, p.key_id, "job.create", job["id"], rid(request),
                    {"document_id": body.document_id})
        return ok(request, job_out(store.get_job(p.workspace_id, job["id"])), 202)

    @router.get("/ocr/jobs")
    def list_jobs(request: Request, limit: int = Query(50, ge=1, le=200), offset: int = Query(0, ge=0),
                  status: str | None = Query(None), document_id: str | None = Query(None, max_length=64),
                  p: Principal = require("jobs:read")):
        if status is not None and status not in JOB_STATUSES:
            raise ValidationFailed(f"status must be one of {', '.join(JOB_STATUSES)}")
        rows, total = store.list_jobs(p.workspace_id, limit, offset, status, document_id)
        return ok(request, [job_out(j, manager.cancel_requested(j["id"])) for j in rows],
                  pagination={"limit": limit, "offset": offset, "total": total})

    @router.get("/ocr/jobs/{job_id}")
    def get_job(job_id: str, request: Request, p: Principal = require("jobs:read")):
        return ok(request, job_out(store.get_job(p.workspace_id, job_id), manager.cancel_requested(job_id)))

    @router.post("/ocr/jobs/{job_id}/cancel")
    def cancel_job(job_id: str, request: Request, p: Principal = require("jobs:write")):
        job = store.get_job(p.workspace_id, job_id)
        if job["status"] in ("succeeded", "failed"):
            raise Conflict(f"job already finished with status {job['status']}")
        if job["status"] != "cancelled":
            job = manager.cancel(p.workspace_id, job_id)
            store.audit(p.workspace_id, p.key_id, "job.cancel", job_id, rid(request), {"status": job["status"]})
        return ok(request, job_out(job, True))

    @router.get("/ocr/jobs/{job_id}/result")
    def job_result(job_id: str, request: Request, p: Principal = require("results:read")):
        job = store.get_job(p.workspace_id, job_id)
        if job["status"] != "succeeded":
            raise ResultNotReady(f"job status is {job['status']}; a result exists only for succeeded jobs")
        return ok(request, store.read_result(p.workspace_id, job))

    # ------------------------------------------------------------------ synchronous preview
    @router.post("/ocr/preview")
    async def preview(request: Request, p: Principal = require("preview:run")):
        lim = settings.preview_limits
        data, filename = await read_upload(request, lim.max_bytes)
        if sniff_mime(data) == "application/pdf":
            raise InputRejected("preview accepts a single image only; submit PDFs via /documents and /ocr/jobs")
        if not manager.accepting:
            raise NotReady("server is not accepting preview requests (shutting down)")
        if not preview_sem.acquire(blocking=False):
            raise QueueFull("preview capacity is busy; retry later or use /ocr/jobs")
        request_id = rid(request)
        try:
            # decoding and inference happen in a preview worker child process with a hard timeout
            result = await anyio.to_thread.run_sync(
                lambda: manager.run_preview(data, filename=filename, request_id=request_id))
        finally:
            preview_sem.release()
        return ok(request, result)

    # ------------------------------------------------------------------ admin: experiments / datasets
    def tracking_db() -> Path:
        return settings.artifacts / "tracking.sqlite"

    def run_out(r: dict) -> dict:
        r = {k: v for k, v in r.items() if k != "run_dir"}
        if isinstance(r.get("summary_json"), str):
            try:
                r["summary"] = json.loads(r.pop("summary_json"))
            except ValueError:
                r["summary"] = None
                r.pop("summary_json", None)
        return redact_paths(r)

    @router.get("/experiments")
    def experiments(request: Request, p: Principal = require("experiments:read")):
        from strataocr.training.tracker import list_runs

        return ok(request, [run_out(r) for r in list_runs(tracking_db())])

    @router.get("/experiments/{run_id}/metrics")
    def experiment_metrics(run_id: str, request: Request, p: Principal = require("experiments:read")):
        from strataocr.training.tracker import list_runs, run_metrics

        if not any(r["run_id"] == run_id for r in list_runs(tracking_db())):
            raise NotFound("experiment run not found")
        return ok(request, run_metrics(tracking_db(), run_id))

    @router.get("/datasets")
    def datasets(request: Request, p: Principal = require("datasets:read")):
        import yaml

        root = settings.datasets_root
        out: list[dict] = []
        if root is None or not root.is_dir():
            return ok(request, out)
        root_r = root.resolve()
        for mpath in sorted(root.rglob("manifest.yaml")):
            try:
                resolved = mpath.resolve()
                if mpath.is_symlink() or root_r not in resolved.parents or resolved.stat().st_size > 2_000_000:
                    continue
                m = yaml.safe_load(resolved.read_text(encoding="utf-8")) or {}
                ds = m.get("dataset") or {}
                lic = m.get("license") or {}
                out.append({
                    "id": ds.get("id"), "name": ds.get("name"), "version": ds.get("version"),
                    "origin": (m.get("origin") or {}).get("type"),
                    "license": {"spdx": lic.get("spdx"), "commercial_use": lic.get("commercial_use"),
                                "redistribution": lic.get("redistribution"), "verified": lic.get("verified")},
                    "tasks": m.get("tasks") or [], "languages": m.get("languages") or [],
                    "splits": {k: (v or {}).get("count") for k, v in (m.get("splits") or {}).items()},
                })
            except (OSError, ValueError, yaml.YAMLError, AttributeError):
                continue
        return ok(request, out)

    # ------------------------------------------------------------------ admin: keys / audit
    @router.post("/admin/keys")
    def create_key(body: KeyCreate, request: Request, p: Principal = require("keys:manage")):
        if body.role not in ROLES:
            raise ValidationFailed(f"role must be one of {', '.join(ROLES)}")
        raw, meta = store.create_key(p.workspace_id, body.name, body.role)
        store.audit(p.workspace_id, p.key_id, "key.create", meta["id"], rid(request), {"role": body.role})
        return ok(request, {**key_out(meta), "key": raw,
                            "warning": "store this key now; it is shown only once and cannot be recovered"}, 201)

    @router.get("/admin/keys")
    def list_keys(request: Request, p: Principal = require("keys:manage")):
        return ok(request, [key_out(k) for k in store.list_keys(p.workspace_id)])

    @router.delete("/admin/keys/{key_id}")
    def revoke_key(key_id: str, request: Request, p: Principal = require("keys:manage")):
        meta = store.revoke_key(p.workspace_id, key_id)
        store.audit(p.workspace_id, p.key_id, "key.revoke", key_id, rid(request), {})
        return ok(request, key_out(meta))

    @router.get("/audit")
    def audit(request: Request, limit: int = Query(100, ge=1, le=500), offset: int = Query(0, ge=0),
              p: Principal = require("audit:read")):
        return ok(request, store.list_audit(p.workspace_id, limit, offset),
                  pagination={"limit": limit, "offset": offset})

    app.include_router(router)
    app.add_middleware(RequestContextMiddleware, metrics=metrics)
    if settings.cors_origins:
        app.add_middleware(CORSMiddleware, allow_origins=list(settings.cors_origins), allow_credentials=False,
                           allow_methods=["GET", "POST", "DELETE"],
                           allow_headers=["Authorization", "X-API-Key", "Content-Type", "Idempotency-Key",
                                          "X-Request-ID"],
                           expose_headers=["X-Request-ID", "Retry-After"])
    return app
