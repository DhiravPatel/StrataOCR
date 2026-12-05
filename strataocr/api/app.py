"""StrataOCR REST API (``/api/v1``), see docs/api/README.md and ADR-0010.

Not exposed over HTTP by design: training, model registration/promotion/activation/rollback
(CLI-only), arbitrary filesystem paths, model loading from client-supplied locations.
"""

from __future__ import annotations

import dataclasses
import hashlib
import hmac
import json
import logging
import re
import sqlite3
import threading
import time
import uuid
from contextlib import asynccontextmanager
from datetime import timedelta
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import anyio
from fastapi import APIRouter, Depends, FastAPI, Header, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, ConfigDict, Field
from starlette.datastructures import MutableHeaders, UploadFile
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.middleware.cors import CORSMiddleware

from strataocr import __version__
from strataocr.api import accounts, mfa, totp
from strataocr.api.jobs import JobManager, safe_message
from strataocr.api.metrics import Metrics
from strataocr.api.secretbox import SecretBox, SecretCorrupt, SecretKeyMismatch, load_or_create_key
from strataocr.api.security import (
    Conflict,
    CsrfFailed,
    MethodNotAllowed,
    MfaUnavailable,
    Principal,
    ResultNotReady,
    TokenBucket,
)
from strataocr.api.settings import Settings
from strataocr.api.storage import JOB_STATUSES, MFA_POLICIES, ROLES, WITH_RESULT, Store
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
from strataocr.pipeline.profiles import DEFAULT_PROFILE, PROFILES
from strataocr.preprocessing.input import sniff_mime

API_VERSION = "v1"
PREFIX = "/api/v1"
REC_FAMILY = "strataocr-recognition-ctc"
DET_FAMILY = "strataocr-detection-seg"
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
    profile: str = Field(DEFAULT_PROFILE, description=f"pipeline profile: {', '.join(PROFILES)} (spec v2 §14.2)")


class KeyCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(min_length=1, max_length=100)
    role: str


class Login(BaseModel):
    model_config = ConfigDict(extra="forbid")
    username: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=1024)


class PasswordChange(BaseModel):
    model_config = ConfigDict(extra="forbid")
    current_password: str = Field(min_length=1, max_length=1024)
    new_password: str = Field(min_length=1, max_length=1024)


class UserCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    username: str = Field(min_length=1, max_length=64)
    display_name: str | None = Field(None, max_length=100)
    role: str
    # Omit to have the server generate a strong one-time password (returned once).
    password: str | None = Field(None, max_length=1024)


class UserUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    role: str | None = None
    disabled: bool | None = None
    display_name: str | None = Field(None, max_length=100)


class PasswordReset(BaseModel):
    model_config = ConfigDict(extra="forbid")
    password: str | None = Field(None, max_length=1024)


class MfaCode(BaseModel):
    """Second step of sign-in (``challenge`` from /auth/login) or a signed-in MFA action (no ``challenge``)."""
    model_config = ConfigDict(extra="forbid")
    challenge: str | None = Field(None, min_length=1, max_length=128)
    code: str = Field(min_length=1, max_length=64)


class MfaStart(BaseModel):
    model_config = ConfigDict(extra="forbid")
    challenge: str | None = Field(None, min_length=1, max_length=128)


class MfaDisable(BaseModel):
    model_config = ConfigDict(extra="forbid")
    current_password: str = Field(min_length=1, max_length=1024)
    code: str = Field(min_length=1, max_length=64)


class MfaPolicy(BaseModel):
    model_config = ConfigDict(extra="forbid")
    require_mfa_for: str


def user_out(u: dict) -> dict:
    out = {k: u.get(k) for k in ("id", "username", "display_name", "role", "created_at", "password_changed_at",
                                 "disabled_at", "last_login_at", "locked_until")}
    return out | {"active": u.get("disabled_at") is None, "mfa_enabled": bool(u.get("mfa_enabled"))}


# ============================================================================ serializers
def doc_out(d: dict) -> dict:
    return {"id": d["id"], "filename": d["original_filename"], "mime": d["mime"], "bytes": d["bytes"],
            "sha256": d["sha256"], "pages": d["pages"], "created_at": d["created_at"],
            "status": d.get("latest_job_status") or "uploaded"}


def job_out(j: dict, cancel_requested: bool = False) -> dict:
    status = j["status"]
    fraction = {"queued": 0.0, "running": None, "succeeded": 1.0, "partial": 1.0}.get(status)
    return {
        "id": j["id"], "document_id": j["document_id"], "status": status,
        "error": {"code": j["error_code"], "message": j["error_message"]} if j["error_code"] else None,
        "created_at": j["created_at"], "started_at": j["started_at"], "finished_at": j["finished_at"],
        "progress": {"stage": status, "fraction": fraction},
        "cancel_requested": cancel_requested or status == "cancelled",
        "result_available": status in WITH_RESULT and bool(j.get("result_path")),
        "idempotency_key": j.get("idempotency_key"),
        "profile": j.get("profile") or DEFAULT_PROFILE,
        "attempts": j.get("attempts") or 1,
    }


def key_out(k: dict) -> dict:
    return {"id": k["id"], "name": k["name"], "role": k["role"], "prefix": k["key_prefix"],
            "created_at": k["created_at"], "revoked_at": k["revoked_at"], "last_used_at": k["last_used_at"]}


# ============================================================================ capped JSON bodies
async def read_json_body(request: Request, max_bytes: int) -> Any:
    """Parse a JSON body, refusing more than ``max_bytes`` while it streams in (annotation payloads)."""
    if not request.headers.get("content-type", "").lower().startswith("application/json"):
        raise InputRejected("expected application/json")
    cl = request.headers.get("content-length")
    if cl is not None:
        try:
            if int(cl) > max_bytes:
                raise LimitExceeded(f"request body exceeds {max_bytes} bytes")
        except ValueError:
            raise InputRejected("invalid Content-Length") from None
    chunks, total = [], 0
    async for chunk in request.stream():
        total += len(chunk)
        if total > max_bytes:
            raise LimitExceeded(f"request body exceeds {max_bytes} bytes")
        chunks.append(chunk)
    try:
        return json.loads(b"".join(chunks))
    except (ValueError, UnicodeDecodeError):
        raise ValidationFailed("request body is not valid JSON") from None


class AnnotationCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    document_id: str = Field(min_length=32, max_length=32)
    page_index: int = Field(ge=0, le=100_000)
    prefill: str = Field("result", pattern=r"^(result|empty)$")


class AnnotationTransition(BaseModel):
    model_config = ConfigDict(extra="forbid")
    revision: int = Field(ge=1)
    comment: str | None = Field(None, max_length=2000)


class AnnotationRevert(BaseModel):
    model_config = ConfigDict(extra="forbid")
    base_revision: int = Field(ge=1)
    restore_revision: int = Field(ge=1)


class ExportCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    dataset_id: str = Field(pattern=r"^[a-z0-9][a-z0-9._-]{2,79}$")
    version: str = Field("0.1.0", pattern=r"^\d+\.\d+\.\d+$")
    split: str = Field("test", pattern=r"^(train|validation|test)$")
    description: str = Field("Human-corrected OCR annotations exported from StrataOCR.", min_length=3, max_length=500)


def annotation_out(a: dict) -> dict:
    return {k: a.get(k) for k in ("id", "document_id", "page_index", "status", "current_revision", "source_job_id",
                                  "created_at", "updated_at", "reviewed_by", "reviewed_at", "review_comment",
                                  "author_id", "author_kind", "filename")}


def export_out(e: dict) -> dict:
    out = {k: e.get(k) for k in ("id", "status", "dataset_id", "dataset_version", "split", "created_by", "created_at",
                                 "finished_at", "error", "pages", "archive_sha256", "archive_bytes", "validation")}
    return out | {"annotations": len(e.get("annotation_ids") or []), "documents": len(e.get("documents") or [])}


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

    from concurrent.futures import ThreadPoolExecutor

    export_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="strataocr-export")

    bundle_check: dict = {}
    if settings.trusted_keys is not None:
        # ADR-0025: verify before anything is served or any worker loads a model. A failure aborts startup.
        from strataocr.registry.bundle import verify_bundle

        bundle_check.update(verify_bundle(settings.artifacts, settings.trusted_keys))
        _log(logging.INFO, event="bundle_verified", signed_by=bundle_check["signed_by"],
             models=[f"{m['family']}@{m['version']}" for m in bundle_check["models"]])

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        manager.start()
        store.interrupt_stale_exports()
        purged = purge_expired()
        stop_maintenance = threading.Event()

        def maintenance() -> None:
            # Periodic retention purge + cache cap; failures are logged, never fatal to the server.
            while not stop_maintenance.wait(settings.maintenance_interval_s):
                try:
                    n = purge_expired()
                    evicted = store.enforce_page_cache_limit(settings.page_cache_max_bytes) \
                        if settings.page_cache_max_bytes > 0 else 0
                    sessions = store.purge_sessions(timedelta(minutes=settings.session_idle_minutes))
                    challenges = store.purge_mfa_challenges()
                    _log(logging.INFO, event="maintenance", purged_documents=n, evicted_cache_files=evicted,
                         purged_sessions=sessions, purged_mfa_challenges=challenges)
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
            export_pool.shutdown(wait=False, cancel_futures=True)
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
    SAFE_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})
    idle = timedelta(minutes=settings.session_idle_minutes)
    max_age = timedelta(hours=settings.session_max_hours)

    def client_ip(request: Request) -> str:
        return request.client.host if request.client else "unknown"

    def check_same_origin(request: Request) -> None:
        """Cookie-authenticated state changes (and login) must come from Studio's own origin: defence in depth on top
        of the synchronizer token and SameSite=Strict."""
        site = request.headers.get("sec-fetch-site")
        if site is not None and site not in ("same-origin", "none"):
            raise CsrfFailed("cross-site request refused")
        origin = request.headers.get("origin")
        if origin is None:
            return  # non-browser clients omit it; the CSRF token is still required for cookie auth
        netloc = urlsplit(origin).netloc
        allowed = {urlsplit(o).netloc for o in (*settings.cors_origins, *settings.trusted_origins)}
        if not netloc or (netloc != request.headers.get("host") and netloc not in allowed):
            raise CsrfFailed("request origin is not allowed")

    def auth_failure(request: Request, exc: StrataError) -> StrataError:
        _log(logging.WARNING, event="auth_failed", request_id=getattr(request.state, "request_id", None))
        wait = auth_fail_bucket.take(f"ip:{client_ip(request)}")
        if wait > 0:
            rl = RateLimited("too many failed authentication attempts")
            rl.headers = {"Retry-After": str(max(1, int(wait + 0.999)))}  # type: ignore[attr-defined]
            return rl
        return exc

    def key_principal(request: Request) -> Principal:
        raw = None
        auth = request.headers.get("authorization")
        if auth:
            scheme, _, token = auth.partition(" ")
            if scheme.lower() == "bearer":
                raw = token.strip()
        if not raw:
            raw = request.headers.get("x-api-key", "").strip() or None
        if not raw:
            exc = Unauthorized("missing API key; send 'Authorization: Bearer <key>' or 'X-API-Key: <key>', or sign in")
            exc.headers = {"WWW-Authenticate": "Bearer"}  # type: ignore[attr-defined]
            raise exc
        row = store.authenticate(raw)
        if row is None:
            exc = Unauthorized("invalid or revoked API key")
            exc.headers = {"WWW-Authenticate": "Bearer"}  # type: ignore[attr-defined]
            raise auth_failure(request, exc)
        return Principal(key_id=row["id"], workspace_id=row["workspace_id"], role=row["role"], name=row["name"])

    def session_principal(request: Request, token: str) -> tuple[Principal, dict]:
        row = store.session_for_token(accounts.token_hash(token), idle)
        if row is None:
            raise auth_failure(request, Unauthorized("session expired or signed out; sign in again"))
        if request.method not in SAFE_METHODS:
            check_same_origin(request)
            sent = request.headers.get(accounts.CSRF_HEADER, "")
            if not sent or not hmac.compare_digest(sent.encode(), row["csrf_token"].encode()):
                raise CsrfFailed("missing or invalid CSRF token (send the X-CSRF-Token header)")
        return Principal(key_id=None, workspace_id=row["workspace_id"], role=row["role"], name=row["display_name"],
                         user_id=row["user_id"], session_id=row["session_id"]), row

    def authenticate_request(request: Request) -> tuple[Principal, dict | None]:
        # Header credentials win: browsers never attach them automatically, so API clients are not exposed to CSRF.
        has_header = bool(request.headers.get("authorization") or request.headers.get("x-api-key"))
        token = request.cookies.get(accounts.SESSION_COOKIE)
        if not has_header and token:
            return session_principal(request, token)
        return key_principal(request), None

    def authorize(request: Request, permission: str | None) -> Principal:
        principal, session = authenticate_request(request)
        request.state.key_id = principal.key_id
        request.state.user_id = principal.user_id
        request.state.session = session
        wait = bucket.take(principal.actor_id)
        if wait > 0:
            rl = RateLimited(f"rate limit of {settings.rate_limit_per_minute} requests/minute exceeded")
            rl.headers = {"Retry-After": str(max(1, int(wait + 0.999)))}  # type: ignore[attr-defined]
            raise rl
        if permission is not None and not principal.can(permission):
            raise Forbidden(f"role '{principal.role}' is not allowed to perform this action")
        return principal

    def audit(p: Principal, action: str, target: str | None, request: Request, detail: dict | None = None) -> None:
        store.audit(p.workspace_id, p.key_id, action, target, rid(request), detail, user_id=p.user_id)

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
                            "bundle_signed_by": bundle_check.get("signed_by"),
                            "queue_depth": manager.queue.qsize(), "max_queue": settings.max_queue})

    # ------------------------------------------------------------------ caller identity
    @router.get("/me")
    def me(request: Request, p: Principal = require("capabilities:read")):
        """Identity of the calling key (no secrets): lets clients such as Studio show the role."""
        from strataocr.api.security import PERMISSIONS

        return ok(request, {"key_id": p.key_id, "user_id": p.user_id, "name": p.name, "role": p.role,
                            "auth": p.auth, "permissions": sorted(PERMISSIONS.get(p.role, frozenset()))})

    # ------------------------------------------------------------------ browser sessions (T-025, ADR-0021)
    def set_session_cookie(resp: Response, token: str) -> None:
        resp.set_cookie(accounts.SESSION_COOKIE, token, max_age=int(max_age.total_seconds()), path=PREFIX,
                        httponly=True, secure=settings.cookie_secure, samesite="strict")

    def clear_session_cookie(resp: Response) -> None:
        resp.delete_cookie(accounts.SESSION_COOKIE, path=PREFIX, httponly=True, secure=settings.cookie_secure,
                           samesite="strict")

    def start_session(request: Request, user: dict, status: int = 200, extra: dict | None = None) -> JSONResponse:
        user = store.get_user(user["workspace_id"], user["id"])  # current state (role, MFA) for the response
        token, csrf = accounts.new_token(), accounts.new_token()
        sess = store.create_session(user, accounts.token_hash(token), csrf, max_age)
        resp = ok(request, {"user": user_out(user), "csrf_token": csrf, "expires_at": sess["expires_at"],
                            "idle_timeout_s": int(idle.total_seconds())} | (extra or {}), status)
        set_session_cookie(resp, token)
        return resp

    @router.post("/auth/login")
    def login(body: Login, request: Request):
        """Password sign-in for Studio. Sets an HttpOnly session cookie and returns the CSRF token for the page.
        Unknown user, wrong password, disabled and locked accounts all get the same answer (no enumeration)."""
        check_same_origin(request)  # login CSRF: an attacker must not sign the victim into the attacker's account
        try:
            username = accounts.normalize_username(body.username)
        except ValidationFailed:
            username = None
        user = store.user_for_login(username) if username else None
        fail = Unauthorized("invalid username or password")
        if user is None:
            accounts.verify_password(body.password, accounts.DUMMY_HASH)  # same cost as a real check
            _log(logging.WARNING, event="login_failed", reason="unknown_user", request_id=rid(request))
            raise auth_failure(request, fail)
        from datetime import UTC, datetime

        locked = user["locked_until"] and datetime.fromisoformat(user["locked_until"]) > datetime.now(UTC)
        good = accounts.verify_password(body.password, user["password_hash"])
        if locked or user["disabled_at"] or not good:
            reason = "locked" if locked else "disabled" if user["disabled_at"] else "bad_password"
            now_locked = False
            if not good and not locked and not user["disabled_at"]:
                now_locked = store.record_login_failure(user["id"], settings.login_max_failures,
                                                        timedelta(minutes=settings.login_lockout_minutes))
            store.audit(user["workspace_id"], None, "auth.login_failed", user["id"], rid(request),
                        {"reason": reason, **({"locked": True} if now_locked else {})}, user_id=user["id"])
            raise auth_failure(request, fail)
        state = store.mfa_state(user["id"])
        enabled = bool(state and state["enabled_at"])
        if enabled or mfa.required_for(store.mfa_policy(user["workspace_id"]), user["role"]):
            # Correct password, second factor still owed: a single-use challenge, never a session (ADR-0024).
            purpose = "verify" if enabled else "enroll"
            token = accounts.new_token()
            ch = store.create_mfa_challenge(user, accounts.token_hash(token), purpose, mfa_ttl)
            store.audit(user["workspace_id"], None, "auth.mfa_challenge", user["id"], rid(request),
                        {"purpose": purpose}, user_id=user["id"])
            return ok(request, {"mfa_required": True, "next": "mfa_verify" if enabled else "mfa_enroll",
                                "challenge": token, "expires_at": ch["expires_at"]})
        return finish_login(request, user, {})

    def finish_login(request: Request, user: dict, detail: dict, extra: dict | None = None) -> JSONResponse:
        store.record_login_success(user["id"])
        previous = request.cookies.get(accounts.SESSION_COOKIE)
        if previous:  # signing in again in this browser ends the session it presented
            store.revoke_session_by_token(accounts.token_hash(previous))
        store.audit(user["workspace_id"], None, "auth.login", user["id"], rid(request), detail, user_id=user["id"])
        return start_session(request, user, extra=extra)

    # ------------------------------------------------------------------ MFA (T-049, ADR-0024)
    mfa_ttl = timedelta(seconds=settings.mfa_challenge_ttl_s)
    secret_cache: dict = {}

    def secret_box() -> tuple[SecretBox, bytes]:
        if "box" not in secret_cache:
            key = load_or_create_key(settings.data_dir)
            secret_cache.update(box=SecretBox(key), key=key)
        return secret_cache["box"], secret_cache["key"]

    def mfa_unavailable(user_id: str, exc: Exception) -> MfaUnavailable:
        _log(logging.ERROR, event="mfa_seed_unreadable", user_id=user_id, error=type(exc).__name__)
        return MfaUnavailable("MFA cannot be verified on this server (secret key missing or changed); an admin "
                              "must restore the key or reset this user's MFA")

    def check_second_factor(user: dict, code: str, *, pending: bool = False) -> tuple[str, int | None] | None:
        """('totp', step) or ('recovery', None) when ``code`` is valid, else None. Fails closed when the sealed seed
        cannot be opened. A pending enrollment accepts only TOTP and does not advance the step here."""
        state = store.mfa_state(user["id"])
        if state is None or (state["enabled_at"] is None) != pending:
            return None
        box, key = secret_box()
        try:
            seed = mfa.open_seed(box, user["id"], state["secret_sealed"])
        except (SecretKeyMismatch, SecretCorrupt) as exc:
            raise mfa_unavailable(user["id"], exc) from exc
        if mfa.looks_like_totp(code):
            step = totp.verify(seed, code, last_used_step=state["last_step"])
            if step is None:
                return None
            if pending:
                return "totp", step
            return ("totp", step) if store.mfa_advance_step(user["id"], step) else None
        if not pending and store.mfa_use_recovery_code(user["id"], mfa.recovery_hash(key, user["id"], code)):
            return "recovery", None
        return None

    def challenge_user(request: Request, raw: str, purpose: str) -> tuple[dict, dict]:
        check_same_origin(request)
        ch = store.mfa_challenge(accounts.token_hash(raw), settings.mfa_max_attempts)
        if ch is None or ch["purpose"] != purpose:
            raise auth_failure(request, Unauthorized("sign-in challenge is invalid or expired; sign in again"))
        user = store.user_for_login_by_id(ch["user_id"])
        from datetime import UTC, datetime

        locked = user and user["locked_until"] and datetime.fromisoformat(user["locked_until"]) > datetime.now(UTC)
        if user is None or user["disabled_at"] or locked:
            raise auth_failure(request, Unauthorized("sign-in challenge is invalid or expired; sign in again"))
        return ch, user

    def mfa_failed(request: Request, user: dict, action: str) -> StrataError:
        locked = store.record_login_failure(user["id"], settings.login_max_failures,
                                            timedelta(minutes=settings.login_lockout_minutes))
        store.audit(user["workspace_id"], None, action, user["id"], rid(request),
                    {"locked": True} if locked else {}, user_id=user["id"])
        return auth_failure(request, Unauthorized("invalid authentication code"))

    def session_user(request: Request) -> tuple[Principal, dict]:
        p = authorize(request, None)
        if not p.user_id or not p.session_id:
            raise ValidationFailed("MFA belongs to user accounts; sign in as a user, not with an API key")
        return p, store.get_user(p.workspace_id, p.user_id)

    def issue_recovery_codes(user_id: str) -> tuple[list[str], list[str]]:
        _, key = secret_box()
        codes = mfa.new_recovery_codes()
        return codes, [mfa.recovery_hash(key, user_id, c) for c in codes]

    @router.post("/auth/mfa/verify")
    def mfa_verify(body: MfaCode, request: Request):
        """Second sign-in step: a current authenticator code or an unused recovery code."""
        if not body.challenge:
            raise ValidationFailed("challenge is required")
        ch, user = challenge_user(request, body.challenge, "verify")
        res = check_second_factor(user, body.code)
        if res is None:
            raise mfa_failed(request, user, "auth.mfa_verify_failed")
        if not store.consume_mfa_challenge(ch["id"]):
            raise auth_failure(request, Unauthorized("sign-in challenge is invalid or expired; sign in again"))
        if res[0] == "recovery":
            left = (store.mfa_state(user["id"]) or {}).get("recovery_codes_left", 0)
            store.audit(user["workspace_id"], None, "auth.mfa_recovery_used", user["id"], rid(request),
                        {"recovery_codes_left": left}, user_id=user["id"])
        return finish_login(request, user, {"mfa": res[0]})

    @router.get("/auth/mfa")
    def mfa_status(request: Request):
        p, user = session_user(request)
        state = store.mfa_state(user["id"])
        return ok(request, {"enabled": bool(state and state["enabled_at"]),
                            "enabled_at": state["enabled_at"] if state else None,
                            "recovery_codes_left": state["recovery_codes_left"] if state else 0,
                            "required_by_policy": mfa.required_for(store.mfa_policy(p.workspace_id), user["role"])})

    @router.post("/auth/mfa/enroll/start")
    def mfa_enroll_start(body: MfaStart, request: Request):
        """Create a new pending seed. Signed in, or with the enrollment challenge that /auth/login returns when the
        workspace policy requires MFA. The seed is shown only in this response."""
        if body.challenge:
            _, user = challenge_user(request, body.challenge, "enroll")
        else:
            _, user = session_user(request)
        seed = totp.new_secret()
        box, _ = secret_box()
        store.mfa_begin_enrollment(user["workspace_id"], user["id"], mfa.seal_seed(box, user["id"], seed))
        store.audit(user["workspace_id"], None, "auth.mfa_enroll_started", user["id"], rid(request), {},
                    user_id=user["id"])
        return ok(request, {"secret": totp.b32(seed), "otpauth_uri": totp.provisioning_uri(seed, user["username"]),
                            "digits": totp.DIGITS, "period": totp.PERIOD,
                            "warning": "shown once; add it to an authenticator app, then confirm with a code"})

    @router.post("/auth/mfa/enroll/confirm")
    def mfa_enroll_confirm(body: MfaCode, request: Request):
        """Activate the pending seed with one valid code. Returns ten single-use recovery codes (shown once) and a
        fresh session; every other session of the user is signed out."""
        ch = None
        if body.challenge:
            ch, user = challenge_user(request, body.challenge, "enroll")
        else:
            _, user = session_user(request)
        res = check_second_factor(user, body.code, pending=True)
        if res is None:
            raise mfa_failed(request, user, "auth.mfa_enroll_failed")
        codes, hashes = issue_recovery_codes(user["id"])
        store.mfa_enable(user["id"], int(res[1] or 0), hashes)
        if ch is not None and not store.consume_mfa_challenge(ch["id"]):
            raise auth_failure(request, Unauthorized("sign-in challenge is invalid or expired; sign in again"))
        revoked = store.revoke_user_sessions(user["id"])
        store.audit(user["workspace_id"], None, "auth.mfa_enroll", user["id"], rid(request),
                    {"sessions_revoked": revoked}, user_id=user["id"])
        extra = {"recovery_codes": codes, "warning": "store these recovery codes safely; they are shown only once"}
        if ch is not None:
            return finish_login(request, user, {"mfa": "enroll"}, extra)
        return start_session(request, user, extra=extra)

    @router.post("/auth/mfa/recovery-codes")
    def mfa_new_recovery_codes(body: MfaCode, request: Request):
        """Replace all recovery codes; needs a current authenticator code."""
        if body.challenge:
            raise ValidationFailed("sign in first")
        p, user = session_user(request)
        res = check_second_factor(user, body.code)
        if res is None or res[0] != "totp":
            raise mfa_failed(request, user, "auth.mfa_verify_failed")
        codes, hashes = issue_recovery_codes(user["id"])
        store.mfa_replace_recovery_codes(user["id"], hashes)
        audit(p, "auth.mfa_recovery_regenerated", user["id"], request)
        return ok(request, {"recovery_codes": codes,
                            "warning": "the previous codes no longer work; these are shown only once"})

    @router.post("/auth/mfa/disable")
    def mfa_disable(body: MfaDisable, request: Request):
        """Turn off your own MFA (password and a second factor). Refused when the workspace policy requires it."""
        p, user = session_user(request)
        if mfa.required_for(store.mfa_policy(p.workspace_id), user["role"]):
            raise Forbidden("the workspace policy requires MFA for your role")
        if not accounts.verify_password(body.current_password, store.password_hash(p.workspace_id, user["id"])):
            raise mfa_failed(request, user, "auth.mfa_verify_failed")
        if check_second_factor(user, body.code) is None:
            raise mfa_failed(request, user, "auth.mfa_verify_failed")
        revoked = store.mfa_remove(p.workspace_id, user["id"])
        audit(p, "auth.mfa_disable", user["id"], request, {"sessions_revoked": revoked})
        return start_session(request, store.get_user(p.workspace_id, user["id"]))

    @router.post("/auth/logout")
    def logout(request: Request):
        resp = ok(request, {"signed_out": True})
        token = request.cookies.get(accounts.SESSION_COOKIE)
        if token and not (request.headers.get("authorization") or request.headers.get("x-api-key")):
            p = authorize(request, None)  # requires a valid session and CSRF token
            if p.session_id:
                store.revoke_session(p.session_id)
                audit(p, "auth.logout", p.user_id, request)
        clear_session_cookie(resp)
        return resp

    @router.get("/auth/session")
    def current_session(request: Request):
        """The signed-in user and the page's CSRF token (same-origin readable only; useless without the cookie)."""
        p = authorize(request, None)
        sess = getattr(request.state, "session", None)
        if not p.session_id or sess is None:
            raise ValidationFailed("this request is authenticated with an API key, not a browser session")
        user = store.get_user(p.workspace_id, p.user_id or "")
        return ok(request, {"user": user_out(user), "csrf_token": sess["csrf_token"],
                            "expires_at": sess["expires_at"], "idle_timeout_s": int(idle.total_seconds())})

    @router.post("/auth/password")
    def change_password(body: PasswordChange, request: Request):
        """Change your own password. Signs out every session of this user and starts a fresh one here."""
        p = authorize(request, None)
        if not p.user_id:
            raise ValidationFailed("API keys have no password; sign in as a user")
        if not accounts.verify_password(body.current_password, store.password_hash(p.workspace_id, p.user_id)):
            # Counts toward the account lockout: a stolen session must not become a password-guessing oracle.
            locked = store.record_login_failure(p.user_id, settings.login_max_failures,
                                                timedelta(minutes=settings.login_lockout_minutes))
            audit(p, "auth.password_change_failed", p.user_id, request, {"locked": True} if locked else {})
            raise auth_failure(request, Forbidden("current password is incorrect"))
        user = store.get_user(p.workspace_id, p.user_id)
        new = accounts.check_password_policy(body.new_password, user["username"])
        revoked = store.set_password(p.workspace_id, p.user_id, accounts.hash_password(new))
        audit(p, "auth.password_change", p.user_id, request, {"sessions_revoked": revoked})
        return start_session(request, store.get_user(p.workspace_id, p.user_id))

    # ------------------------------------------------------------------ admin: users (T-025)
    @router.get("/admin/users")
    def list_users(request: Request, p: Principal = require("users:manage")):
        return ok(request, [user_out(u) for u in store.list_users(p.workspace_id)])

    @router.post("/admin/users")
    def create_user(body: UserCreate, request: Request, p: Principal = require("users:manage")):
        if body.role not in ROLES:
            raise ValidationFailed(f"role must be one of {', '.join(ROLES)}")
        username = accounts.normalize_username(body.username)
        generated = body.password is None
        raw = accounts.new_token()[:24] if generated else (body.password or "")
        pw = accounts.check_password_policy(raw, username)
        user = store.create_user(p.workspace_id, username, body.display_name or username, body.role,
                                 accounts.hash_password(pw))
        audit(p, "user.create", user["id"], request, {"username": username, "role": body.role,
                                                       "generated_password": generated})
        out = user_out(user)
        if generated:
            out |= {"password": pw, "warning": "share this one-time password securely; it is shown only once"}
        return ok(request, out, 201)

    @router.patch("/admin/users/{user_id}")
    def update_user(user_id: str, body: UserUpdate, request: Request, p: Principal = require("users:manage")):
        if p.user_id == user_id and (body.role is not None or body.disabled):
            raise Forbidden("you cannot change your own role or disable yourself")
        user, changes = store.update_user(p.workspace_id, user_id, role=body.role, disabled=body.disabled,
                                          display_name=body.display_name)
        if changes:
            audit(p, "user.update", user_id, request, changes)
        return ok(request, user_out(user))

    @router.post("/admin/users/{user_id}/password")
    def reset_password(user_id: str, body: PasswordReset, request: Request, p: Principal = require("users:manage")):
        user = store.get_user(p.workspace_id, user_id)
        generated = body.password is None
        pw = accounts.check_password_policy(accounts.new_token()[:24] if generated else (body.password or ""),
                                            user["username"])
        revoked = store.set_password(p.workspace_id, user_id, accounts.hash_password(pw))
        audit(p, "user.password_reset", user_id, request, {"sessions_revoked": revoked,
                                                            "generated_password": generated})
        out = user_out(store.get_user(p.workspace_id, user_id)) | {"sessions_revoked": revoked}
        if generated:
            out |= {"password": pw, "warning": "share this one-time password securely; it is shown only once"}
        return ok(request, out)

    @router.post("/admin/users/{user_id}/mfa/reset")
    def reset_user_mfa(user_id: str, request: Request, p: Principal = require("users:manage")):
        """Remove another user's MFA (lost device). Signs them out; they enroll again at their next sign-in if the
        policy requires it. Admins cannot reset their own MFA here (ADR-0024); use the local CLI break-glass."""
        if p.user_id == user_id:
            raise Forbidden("you cannot reset your own MFA through the API")
        revoked = store.mfa_remove(p.workspace_id, user_id)
        audit(p, "user.mfa_reset", user_id, request, {"sessions_revoked": revoked})
        return ok(request, user_out(store.get_user(p.workspace_id, user_id)) | {"sessions_revoked": revoked})

    @router.get("/admin/security/mfa-policy")
    def get_mfa_policy(request: Request, p: Principal = require("users:manage")):
        return ok(request, {"require_mfa_for": store.mfa_policy(p.workspace_id), "choices": list(MFA_POLICIES)})

    @router.put("/admin/security/mfa-policy")
    def put_mfa_policy(body: MfaPolicy, request: Request, p: Principal = require("users:manage")):
        """Users the policy covers must enroll at their next sign-in. Existing sessions run until they expire
        (at most ``session_max_hours``)."""
        before = store.set_mfa_policy(p.workspace_id, body.require_mfa_for)
        if before != body.require_mfa_for:
            audit(p, "workspace.mfa_policy", p.workspace_id, request, {"from": before, "to": body.require_mfa_for})
        return ok(request, {"require_mfa_for": body.require_mfa_for, "choices": list(MFA_POLICIES)})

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

    def language_status() -> list[dict]:
        """Per-language maturity and status from real evaluation evidence (spec v2 §24; release.gates)."""
        from strataocr.core.unicode import LANGUAGE_SCRIPTS

        fallback = [{"code": c, "script": s, "maturity": "experimental", "status": "experimental",
                     "real_test": None, "quality_target_max_page_cer": None} for c, s in LANGUAGE_SCRIPTS.items()]
        if not (settings.artifacts / "registry.sqlite").is_file():
            return fallback
        from strataocr.registry.registry import ModelRegistry
        from strataocr.release.gates import language_status as status_from_evidence

        try:
            return list(status_from_evidence(ModelRegistry(settings.artifacts), Path.cwd()).values())
        except Exception as exc:  # noqa: BLE001 - capabilities must answer; evidence problems mean "experimental"
            _log(logging.WARNING, event="language_status_failed", error=type(exc).__name__)
            return fallback

    @router.get("/capabilities")
    def capabilities(request: Request, p: Principal = require("capabilities:read")):
        from strataocr.pipeline.export import FORMATS
        from strataocr.pipeline.profiles import describe as profiles_describe
        from strataocr.preprocessing.input import SIGNATURES

        lim = settings.limits
        return ok(request, {
            "api_version": API_VERSION,
            "export_formats": [*FORMATS, "pdf"],
            "input_mime_types": sorted(set(SIGNATURES.values()) | {"image/webp"}),
            "limits": {"max_upload_bytes": lim.max_bytes, "max_pixels": lim.max_pixels, "max_side": lim.max_side,
                       "min_side": lim.min_side, "max_pdf_pages": lim.max_pdf_pages,
                       "max_document_pages": lim.max_pdf_pages, "max_total_pixels": lim.max_total_pixels,
                       "pdf_dpi": lim.pdf_dpi,
                       "preview_max_bytes": settings.preview_limits.max_bytes, "preview_max_pages": 1,
                       "max_queue": settings.max_queue, "job_timeout_s": settings.job_timeout_s,
                       "rate_limit_per_minute": settings.rate_limit_per_minute},
            "languages": language_status(),
            "profiles": profiles_describe(),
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

    # ------------------------------------------------------------------ held-out evaluation & comparison (T-021)
    def artifact_of(family: str, version: str) -> Path:
        if not (settings.artifacts / "registry.sqlite").is_file():
            raise NotFound("model version not found")
        from strataocr.registry.registry import ModelRegistry

        e = ModelRegistry(settings.artifacts).get(family, version)  # NotFound for unknown family/version
        return Path(e["artifact_dir"])

    @router.get("/models/{family}/versions/{version}/evaluations")
    def model_evaluations(family: str, version: str, request: Request, p: Principal = require("models:read")):
        """Held-out evaluation reports of one version (summaries only: no samples or error examples)."""
        from strataocr.evaluation.compare import load_reports, report_summary

        return ok(request, [report_summary(r) for r in load_reports(artifact_of(family, version))])

    @router.get("/models/{family}/compare")
    def compare_versions(family: str, request: Request, a: str = Query(..., min_length=1, max_length=200),
                         b: str = Query(..., min_length=1, max_length=200), p: Principal = require("models:read")):
        """Compare version ``b`` against ``a`` on every held-out split both were evaluated on (same annotations)."""
        from strataocr.evaluation.compare import compare_artifacts

        if a == b:
            raise ValidationFailed("choose two different versions")
        out = compare_artifacts(artifact_of(family, a), artifact_of(family, b))
        return ok(request, {"family": family, "a": a, "b": b, **out})

    # ------------------------------------------------------------------ documents
    @router.post("/documents")
    async def upload_document(request: Request, p: Principal = require("documents:write")):
        data, filename = await read_upload(request, settings.limits.max_bytes)
        mime = sniff_mime(data)  # by content; raises input_rejected
        pages = None if mime == "application/pdf" else 1
        doc = await anyio.to_thread.run_sync(lambda: store.create_document(p.workspace_id, filename, mime, data, pages))
        await anyio.to_thread.run_sync(lambda: store.audit(
            p.workspace_id, p.key_id, "document.upload", doc["id"], rid(request),
            {"mime": mime, "bytes": len(data), "sha256": doc["sha256"]}, user_id=p.user_id))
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
        audit(p, "document.delete", document_id, request, {"jobs": len(job_ids)})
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

    # ------------------------------------------------------------------ annotations (T-035, ADR-0022)
    from strataocr.api import annotations as ann_mod

    def page_dims(workspace_id: str, document_id: str, page_index: int) -> tuple[int, int]:
        png = render_page_png(workspace_id, document_id, page_index)
        if len(png) < 24 or png[:8] != b"\x89PNG\r\n\x1a\n":
            raise ValidationFailed("could not read page dimensions")
        return int.from_bytes(png[16:20], "big"), int.from_bytes(png[20:24], "big")

    def load_content(workspace_id: str, annotation_id: str, revision: int | None = None):
        return ann_mod.parse_annotation(json.loads(store.read_annotation(workspace_id, annotation_id, revision)))

    def annotation_view(workspace_id: str, a: dict, revision: int | None = None) -> dict:
        content = load_content(workspace_id, a["id"], revision)
        return annotation_out(a) | {"revision": revision or a["current_revision"],
                                    "content": content.model_dump(mode="json")}

    @router.get("/annotations")
    def list_annotations(request: Request, limit: int = Query(50, ge=1, le=200), offset: int = Query(0, ge=0),
                         status: str | None = Query(None, pattern=r"^(draft|submitted|approved|rejected)$"),
                         document_id: str | None = Query(None, pattern=r"^[0-9a-f]{32}$"),
                         p: Principal = require("annotations:read")):
        rows, total = store.list_annotations(p.workspace_id, limit, offset, status, document_id)
        return ok(request, [annotation_out(r) for r in rows], pagination={"limit": limit, "offset": offset,
                                                                          "total": total})

    @router.post("/annotations")
    def create_annotation(body: AnnotationCreate, request: Request, p: Principal = require("annotations:write")):
        """Start correcting one page: seeded from the latest succeeded OCR result (``prefill=result``) or empty."""
        doc = store.get_document(p.workspace_id, body.document_id)
        job = store.latest_succeeded_job(p.workspace_id, doc["id"])
        source_job = None
        if body.prefill == "result":
            if job is None:
                raise ResultNotReady("document has no succeeded OCR job to start from; use prefill=empty")
            pages = store.read_result(p.workspace_id, job).get("pages") or []
            if body.page_index >= len(pages):
                raise NotFound("page not found")
            content = ann_mod.prefill_from_result(pages[body.page_index])
            source_job = job["id"]
        else:
            w, h = page_dims(p.workspace_id, doc["id"], body.page_index)
            content = ann_mod.PageAnnotation(width=w, height=h, regions=[])
        a = store.create_annotation(p.workspace_id, doc["id"], body.page_index, ann_mod.canonical_json(content),
                                    p.actor_id, p.auth, source_job, ann_mod.diff_stats(None, content))
        audit(p, "annotation.create", a["id"], request, {"document_id": doc["id"], "page_index": body.page_index,
                                                          "prefill": body.prefill})
        return ok(request, annotation_view(p.workspace_id, a), 201)

    @router.get("/annotations/exports")
    def list_exports(request: Request, p: Principal = require("annotations:export")):
        return ok(request, [export_out(e) for e in store.list_exports(p.workspace_id)])

    def build_export(workspace_id: str, export_id: str, description: str) -> None:
        """Background: approved annotations + page images -> validated strata-pages-jsonl dataset archive."""
        import shutil
        import tarfile

        from strataocr.core.hashing import sha256_file
        from strataocr.data.manifest import DatasetManifest, dump_manifest
        from strataocr.data.validate import validate_dataset

        if not store.mark_export_running(workspace_id, export_id):
            return
        exp = store.get_export(workspace_id, export_id)
        build = store.data_dir / "exports" / workspace_id / f"{export_id}.build"
        try:
            shutil.rmtree(build, ignore_errors=True)
            split = exp["split"]
            (build / "images" / split).mkdir(parents=True)
            records, contents, prov = [], [], []
            for n, (aid, rev) in enumerate(exp["annotation_ids"]):
                a = store.get_annotation(workspace_id, aid)
                if a["status"] != "approved" or a["current_revision"] != rev:
                    raise ValidationFailed("an annotation changed after the export was requested; export again")
                content = load_content(workspace_id, aid, rev)
                png = render_page_png(workspace_id, a["document_id"], a["page_index"])
                if (int.from_bytes(png[16:20], "big"), int.from_bytes(png[20:24], "big")) != (content.width,
                                                                                               content.height):
                    raise ValidationFailed("page image size differs from the annotation")
                name = f"images/{split}/{n:05d}.png"
                atomic_write_bytes(build / name, png)
                contents.append(content)
                meta = {"annotation_id": aid, "revision": rev, "document_id": a["document_id"],
                        "page_index": a["page_index"], "approved_by": a["reviewed_by"],
                        "approved_at": a["reviewed_at"], "source_job_id": a["source_job_id"]}
                records.append(ann_mod.page_record(content, f"{export_id[:8]}-{n:05d}", name,
                                                   hashlib.sha256(png).hexdigest(), meta))
                prov.append(meta | {"content_sha256": a["sha256"],
                                    "revisions": store.list_revisions(workspace_id, aid)})
            jsonl = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in records)
            atomic_write_bytes(build / f"{split}.jsonl", jsonl.encode("utf-8"))
            manifest = ann_mod.export_manifest(exp["dataset_id"], exp["dataset_version"], description, split,
                                               len(records), f"{split}.jsonl", sha256_file(build / f"{split}.jsonl"),
                                               contents, "StrataOCR server export")
            m = DatasetManifest.model_validate(manifest)
            atomic_write_bytes(build / "manifest.yaml", dump_manifest(m).encode("utf-8"))
            atomic_write_bytes(build / "PROVENANCE.json", json.dumps({
                "export_id": export_id, "created_by": exp["created_by"], "created_at": exp["created_at"],
                "server_version": __version__, "workspace_id": workspace_id, "annotations": prov,
                "policy": "Human corrections; never used for training automatically. License UNVERIFIED until a "
                          "human records evidence in manifest.yaml (ADR-0007, ADR-0022)."},
                indent=2, sort_keys=True).encode("utf-8"))
            rep = validate_dataset(build / "manifest.yaml", purpose="evaluation", verify_images=True)
            structural = [i for i in rep.errors if i.code != "license_rejected"]
            validation = {"structure_ok": not structural, "license_blocked": any(
                i.code == "license_rejected" for i in rep.errors),
                "errors": [{"code": i.code, "message": i.message} for i in structural[:20]],
                "stats": rep.stats}
            if structural:
                raise ValidationFailed(f"exported dataset failed validation: {structural[0].code}")
            out = store.export_path(workspace_id, export_id)
            out.parent.mkdir(parents=True, exist_ok=True)
            tmp = out.with_suffix(".tmp")
            with tarfile.open(tmp, "w:gz") as tar:  # deterministic member order and metadata
                for f in sorted(x for x in build.rglob("*") if x.is_file()):
                    info = tar.gettarinfo(str(f), arcname=f"{exp['dataset_id']}/{f.relative_to(build).as_posix()}")
                    info.mtime, info.uid, info.gid, info.uname, info.gname, info.mode = 0, 0, 0, "", "", 0o644
                    with f.open("rb") as fh:
                        tar.addfile(info, fh)
            tmp.replace(out)
            if not store.finish_export(workspace_id, export_id, status="succeeded", pages=len(records),
                                       sha256=sha256_file(out), size=out.stat().st_size, validation=validation):
                out.unlink(missing_ok=True)  # deleted meanwhile (one of its documents was deleted)
        except Exception as exc:  # noqa: BLE001 - recorded on the export; never crashes the server
            msg = exc.message if isinstance(exc, StrataError) else f"export failed ({type(exc).__name__})"
            store.finish_export(workspace_id, export_id, status="failed", error=safe_message(msg))
            _log(logging.ERROR, event="export_failed", export_id=export_id, error=type(exc).__name__)
        finally:
            shutil.rmtree(build, ignore_errors=True)

    @router.post("/annotations/exports")
    def create_export(body: ExportCreate, request: Request, p: Principal = require("annotations:export")):
        """Explicit export of APPROVED annotations as a dataset archive. Never feeds training by itself: the
        manifest's license is UNVERIFIED, so `strataocr dataset validate` blocks it until a human records rights."""
        rows, total = store.list_annotations(p.workspace_id, ann_mod.MAX_EXPORT_PAGES + 1, 0, "approved")
        if not rows:
            raise ValidationFailed("no approved annotations to export")
        if total > ann_mod.MAX_EXPORT_PAGES:
            raise LimitExceeded(f"more than {ann_mod.MAX_EXPORT_PAGES} approved pages; export in batches")
        rows.sort(key=lambda r: (r["document_id"], r["page_index"]))
        exp = store.create_export(p.workspace_id, body.dataset_id, body.version, body.split, p.actor_id,
                                  [[r["id"], r["current_revision"]] for r in rows], [r["document_id"] for r in rows])
        audit(p, "annotation.export", exp["id"], request, {"dataset_id": body.dataset_id, "version": body.version,
                                                           "split": body.split, "pages": len(rows)})
        export_pool.submit(build_export, p.workspace_id, exp["id"], body.description)
        return ok(request, export_out(exp), 202)

    @router.get("/annotations/exports/{export_id}")
    def get_export(export_id: str, request: Request, p: Principal = require("annotations:export")):
        return ok(request, export_out(store.get_export(p.workspace_id, export_id)))

    @router.get("/annotations/exports/{export_id}/download")
    def download_export(export_id: str, request: Request, p: Principal = require("annotations:export")):
        e = store.get_export(p.workspace_id, export_id)
        if e["status"] != "succeeded":
            raise ResultNotReady(f"export is {e['status']}")
        from starlette.responses import FileResponse

        from strataocr.core.errors import IntegrityError
        from strataocr.core.hashing import sha256_file

        path = store.export_path(p.workspace_id, export_id)
        if sha256_file(path) != e["archive_sha256"]:  # streamed: archives can be large
            raise IntegrityError("export archive does not match its recorded checksum")
        audit(p, "annotation.export_download", export_id, request, {"bytes": e["archive_bytes"]})
        name = f"{e['dataset_id']}-{e['dataset_version']}.tar.gz"
        return FileResponse(path, media_type="application/gzip", filename=name,
                            headers={"X-Content-SHA256": e["archive_sha256"]})

    @router.delete("/annotations/exports/{export_id}")
    def delete_export(export_id: str, request: Request, p: Principal = require("annotations:export")):
        store.delete_export(p.workspace_id, export_id)
        audit(p, "annotation.export_delete", export_id, request)
        return ok(request, export_out(store.get_export(p.workspace_id, export_id)))

    @router.get("/annotations/{annotation_id}")
    def get_annotation(annotation_id: str, request: Request, revision: int | None = Query(None, ge=1),
                       p: Principal = require("annotations:read")):
        return ok(request, annotation_view(p.workspace_id, store.get_annotation(p.workspace_id, annotation_id),
                                           revision))

    @router.get("/annotations/{annotation_id}/revisions")
    def annotation_revisions(annotation_id: str, request: Request, p: Principal = require("annotations:read")):
        return ok(request, store.list_revisions(p.workspace_id, annotation_id))

    @router.put("/annotations/{annotation_id}")
    async def update_annotation(annotation_id: str, request: Request, p: Principal = require("annotations:write")):
        """Save a new revision. Body: ``{"base_revision": n, "content": {...}, "comment": "..."}``."""
        body = await read_json_body(request, ann_mod.MAX_BODY_BYTES)
        if not isinstance(body, dict) or set(body) - {"base_revision", "content", "comment"}:
            raise ValidationFailed("body must be {base_revision, content, comment?}")
        base, comment = body.get("base_revision"), body.get("comment")
        if not isinstance(base, int) or isinstance(base, bool) or base < 1:
            raise ValidationFailed("base_revision must be a positive integer")
        if comment is not None and (not isinstance(comment, str) or len(comment) > 2000):
            raise ValidationFailed("comment must be a string of at most 2000 characters")

        def save() -> dict:
            a = store.get_annotation(p.workspace_id, annotation_id)
            new = ann_mod.parse_annotation(body.get("content"))
            old = load_content(p.workspace_id, annotation_id)
            if (new.width, new.height) != (old.width, old.height):
                raise ValidationFailed("width/height must match the page")
            payload = ann_mod.canonical_json(new)
            if a["current_revision"] == base and ann_mod.sha256_bytes(payload) == a["sha256"]:
                return a  # no-op save: no new revision
            return store.add_revision(p.workspace_id, annotation_id, base, payload, p.actor_id, p.auth, comment,
                                      ann_mod.diff_stats(old, new))

        a = await anyio.to_thread.run_sync(save)
        if a["current_revision"] != base:
            audit(p, "annotation.update", annotation_id, request, {"revision": a["current_revision"]})
        return ok(request, annotation_view(p.workspace_id, a))

    @router.post("/annotations/{annotation_id}/revert")
    def revert_annotation(annotation_id: str, body: AnnotationRevert, request: Request,
                          p: Principal = require("annotations:write")):
        """Restore an earlier revision as a NEW revision (history is append-only)."""
        old = load_content(p.workspace_id, annotation_id, body.restore_revision)
        cur = load_content(p.workspace_id, annotation_id)
        a = store.add_revision(p.workspace_id, annotation_id, body.base_revision, ann_mod.canonical_json(old),
                               p.actor_id, p.auth, f"revert to revision {body.restore_revision}",
                               ann_mod.diff_stats(cur, old))
        audit(p, "annotation.revert", annotation_id, request, {"restored": body.restore_revision,
                                                                "revision": a["current_revision"]})
        return ok(request, annotation_view(p.workspace_id, a))

    @router.post("/annotations/{annotation_id}/submit")
    def submit_annotation(annotation_id: str, body: AnnotationTransition, request: Request,
                          p: Principal = require("annotations:write")):
        a = store.set_annotation_status(p.workspace_id, annotation_id, expect=("draft", "rejected"),
                                        status="submitted", revision=body.revision)
        audit(p, "annotation.submit", annotation_id, request, {"revision": body.revision})
        return ok(request, annotation_out(a))

    @router.post("/annotations/{annotation_id}/approve")
    def approve_annotation(annotation_id: str, body: AnnotationTransition, request: Request,
                           p: Principal = require("annotations:review")):
        a = store.get_annotation(p.workspace_id, annotation_id)
        if a["author_id"] == p.actor_id:
            raise Forbidden("you cannot approve your own revision (four-eyes rule)")
        a = store.set_annotation_status(p.workspace_id, annotation_id, expect=("submitted",), status="approved",
                                        revision=body.revision, reviewer=p.actor_id, comment=body.comment)
        audit(p, "annotation.approve", annotation_id, request, {"revision": body.revision})
        return ok(request, annotation_out(a))

    @router.post("/annotations/{annotation_id}/reject")
    def reject_annotation(annotation_id: str, body: AnnotationTransition, request: Request,
                          p: Principal = require("annotations:review")):
        if not (body.comment or "").strip():
            raise ValidationFailed("a rejection needs a comment explaining what to fix")
        a = store.set_annotation_status(p.workspace_id, annotation_id, expect=("submitted",), status="rejected",
                                        revision=body.revision, reviewer=p.actor_id, comment=body.comment)
        audit(p, "annotation.reject", annotation_id, request, {"revision": body.revision})
        return ok(request, annotation_out(a))

    @router.get("/metrics")
    def metrics_endpoint(request: Request, p: Principal = require("system:read")):
        """Prometheus text format (admin only). Contains no document content or per-workspace data."""
        wp = manager.worker_processes()
        gauges: dict[str, list[tuple[dict, float]]] = {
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
        audit(p, "document.export", document_id, request,
                    {"format": format, "job_id": job["id"]})
        from strataocr.pipeline.formats import EXTENSIONS

        ext = f"table{table}.csv" if format == "table_csv" else EXTENSIONS.get(format, format)
        return Response(content, media_type=media, headers={
            "Content-Disposition": f'attachment; filename="{document_id}.{ext}"'})

    # ------------------------------------------------------------------ jobs
    @router.post("/ocr/jobs")
    def create_job(body: JobCreate, request: Request, idempotency_key: str | None = Header(None),
                   p: Principal = require("jobs:write")):
        if idempotency_key is not None and not _IDEMPOTENCY_RE.match(idempotency_key):
            raise ValidationFailed("Idempotency-Key must match [A-Za-z0-9_.:-]{1,128}")
        if body.profile not in PROFILES:
            raise ValidationFailed(f"profile must be one of {', '.join(PROFILES)}")
        try:
            job, created = store.create_job(p.workspace_id, body.document_id, idempotency_key, rid(request),
                                            body.profile)
        except sqlite3.IntegrityError:  # concurrent request with the same Idempotency-Key won the insert
            job, created = store.create_job(p.workspace_id, body.document_id, idempotency_key, rid(request),
                                            body.profile)
        if not created:
            if job["document_id"] != body.document_id or (job.get("profile") or DEFAULT_PROFILE) != body.profile:
                raise Conflict("Idempotency-Key was already used with a different request body")
            return ok(request, job_out(job, manager.cancel_requested(job["id"])), 200, idempotent_replay=True)
        try:
            manager.submit(p.workspace_id, job["id"])
        except QueueFull:
            store.discard_job(p.workspace_id, job["id"])
            raise
        audit(p, "job.create", job["id"], request,
                    {"document_id": body.document_id, "profile": body.profile})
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
        if job["status"] in ("succeeded", "partial", "failed"):
            raise Conflict(f"job already finished with status {job['status']}")
        if job["status"] != "cancelled":
            job = manager.cancel(p.workspace_id, job_id)
            audit(p, "job.cancel", job_id, request, {"status": job["status"]})
        return ok(request, job_out(job, True))

    @router.get("/ocr/jobs/{job_id}/result")
    def job_result(job_id: str, request: Request, p: Principal = require("results:read")):
        job = store.get_job(p.workspace_id, job_id)
        if job["status"] not in WITH_RESULT:
            raise ResultNotReady(f"job status is {job['status']}; a result exists only for succeeded or partial jobs")
        return ok(request, store.read_result(p.workspace_id, job))

    @router.post("/ocr/jobs/{job_id}/retry")
    def retry_job(job_id: str, request: Request, p: Principal = require("jobs:write")):
        """Run a failed, cancelled or partial job again (REQ-BAT-001): same document, same profile, whole document.
        Limited to ``max_job_attempts`` runs in total."""
        store.get_job(p.workspace_id, job_id)  # 404 for unknown ids and other workspaces
        previous = store.requeue_job(p.workspace_id, job_id, settings.max_job_attempts)
        try:
            manager.submit(p.workspace_id, job_id)
        except QueueFull:
            store.restore_job(previous)
            raise
        audit(p, "job.retry", job_id, request, {"previous_status": previous["status"],
                                                "attempt": previous["attempts"] + 1})
        return ok(request, job_out(store.get_job(p.workspace_id, job_id)), 202)

    # ------------------------------------------------------------------ synchronous preview
    @router.post("/ocr/preview")
    async def preview(request: Request, profile: str = Query(DEFAULT_PROFILE, max_length=32),
                      p: Principal = require("preview:run")):
        if profile not in PROFILES:
            raise ValidationFailed(f"profile must be one of {', '.join(PROFILES)}")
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
                lambda: manager.run_preview(data, filename=filename, request_id=request_id, profile=profile))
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
        audit(p, "key.create", meta["id"], request, {"role": body.role})
        return ok(request, {**key_out(meta), "key": raw,
                            "warning": "store this key now; it is shown only once and cannot be recovered"}, 201)

    @router.get("/admin/keys")
    def list_keys(request: Request, p: Principal = require("keys:manage")):
        return ok(request, [key_out(k) for k in store.list_keys(p.workspace_id)])

    @router.delete("/admin/keys/{key_id}")
    def revoke_key(key_id: str, request: Request, p: Principal = require("keys:manage")):
        meta = store.revoke_key(p.workspace_id, key_id)
        audit(p, "key.revoke", key_id, request, {})
        return ok(request, key_out(meta))

    @router.get("/audit")
    def list_audit(request: Request, limit: int = Query(100, ge=1, le=500), offset: int = Query(0, ge=0),
                   action: str | None = Query(None, max_length=64, pattern=r"^[a-z_.]+$"),
                   actor: str | None = Query(None, max_length=64, pattern=r"^[0-9a-f]{32}$"),
                   since: str | None = Query(None, max_length=40), until: str | None = Query(None, max_length=40),
                   p: Principal = require("audit:read")):
        rows, total = store.list_audit(p.workspace_id, limit, offset, action=action, actor=actor, since=since,
                                       until=until)
        return ok(request, rows, pagination={"limit": limit, "offset": offset, "total": total})

    app.include_router(router)
    app.add_middleware(RequestContextMiddleware, metrics=metrics)
    if settings.cors_origins:
        app.add_middleware(CORSMiddleware, allow_origins=list(settings.cors_origins), allow_credentials=False,
                           allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE"],
                           allow_headers=["Authorization", "X-API-Key", "Content-Type", "Idempotency-Key",
                                          "X-Request-ID"],
                           expose_headers=["X-Request-ID", "Retry-After"])
    return app
