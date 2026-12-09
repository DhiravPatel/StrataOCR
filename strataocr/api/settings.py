"""API server settings. No telemetry and no outbound network access are configured anywhere."""

from __future__ import annotations

import os
from dataclasses import dataclass, field, replace
from pathlib import Path

from strataocr.preprocessing.input import InputLimits

ENV_PREFIX = "STRATAOCR_"


def _env(name: str, default: str | None = None) -> str | None:
    v = os.environ.get(ENV_PREFIX + name)
    return v if v not in (None, "") else default


def _env_int(name: str, default: int) -> int:
    v = _env(name)
    return int(v) if v is not None else default


def _env_float(name: str, default: float) -> float:
    v = _env(name)
    return float(v) if v is not None else default


@dataclass
class Settings:
    data_dir: Path
    artifacts: Path
    device: str = "cpu"
    limits: InputLimits = field(default_factory=InputLimits)
    preview_max_bytes: int = 10 * 1024 * 1024
    preview_timeout_s: float = 60.0
    preview_concurrency: int = 1
    # Render children (T-041): page images and searchable-PDF export decode uploads here, never in the API
    # process. Bounded pool, lazily started; a request waits up to render_timeout_s for a free child.
    render_concurrency: int = 2
    render_timeout_s: float = 120.0
    max_queue: int = 16
    max_job_attempts: int = 3  # first run plus retries (POST /ocr/jobs/{id}/retry)
    workers: int = 1
    job_timeout_s: float = 300.0
    rate_limit_per_minute: int = 120
    cors_origins: tuple[str, ...] = ()
    retention_days: int = 0  # 0 = keep until explicitly deleted
    page_cache_max_bytes: int = 2_000_000_000  # rendered-page cache cap; oldest files evicted first; 0 = no cache
    maintenance_interval_s: float = 3600.0  # periodic retention purge + cache cap enforcement
    datasets_root: Path | None = None
    # ADR-0025: directory of trusted Ed25519 *.pub keys. When set, the server refuses to start unless ``artifacts`` is
    # a model bundle whose signature verifies against one of them (and whose files and registry verify).
    trusted_keys: Path | None = None
    shutdown_grace_s: float = 10.0
    # Browser sessions (T-025, ADR-0021). Secure cookies by default; set COOKIE_SECURE=0 only for plain-HTTP
    # development on a non-localhost name (browsers already accept Secure cookies on http://localhost).
    session_idle_minutes: int = 30
    session_max_hours: int = 12
    cookie_secure: bool = True
    login_max_failures: int = 5
    login_lockout_minutes: int = 15
    # MFA (T-049, ADR-0024): lifetime and attempt budget of the sign-in challenge issued after a correct password.
    mfa_challenge_ttl_s: int = 300
    mfa_max_attempts: int = 5
    # Extra origins (scheme://host[:port]) allowed to send cookie-authenticated state-changing requests, e.g. a
    # TLS reverse proxy name. The API's own Host is always allowed; CORS origins are allowed too.
    trusted_origins: tuple[str, ...] = ()
    # Worker processes (ADR-0011): cooperative-cancel grace before SIGKILL, and the per-job RLIMIT_CPU
    # budget in CPU seconds (None = auto: timeout x CPU count + 30 s; 0 = disabled; POSIX only).
    cancel_grace_s: float = 2.0
    worker_cpu_limit_s: float | None = None
    # TEST-ONLY hook: "module:callable" building a fake pipeline inside the worker child. Deliberately not
    # read from the environment or any request, so it cannot be enabled in a deployed server.
    worker_pipeline_factory: str | None = None
    # TEST-ONLY hook: "module:callable(task, payload, data)" run inside the render child before rendering
    # (used to crash/hang it in tests). Same rules: never read from the environment or any request.
    worker_render_hook: str | None = None

    def __post_init__(self) -> None:
        self.data_dir = Path(self.data_dir)
        self.artifacts = Path(self.artifacts)
        if self.datasets_root is not None:
            self.datasets_root = Path(self.datasets_root)
        if self.trusted_keys is not None:
            self.trusted_keys = Path(self.trusted_keys)
        self.cors_origins = tuple(self.cors_origins)
        self.trusted_origins = tuple(self.trusted_origins)
        if self.max_queue < 1:
            raise ValueError("max_queue must be >= 1")
        if not 1 <= self.max_job_attempts <= 20:
            raise ValueError("max_job_attempts must be 1-20")
        if self.workers < 1:
            raise ValueError("workers must be >= 1")
        if self.preview_concurrency < 1:
            raise ValueError("preview_concurrency must be >= 1")
        if self.render_concurrency < 1:
            raise ValueError("render_concurrency must be >= 1")
        if self.render_timeout_s <= 0:
            raise ValueError("render_timeout_s must be > 0")
        if self.cancel_grace_s < 0:
            raise ValueError("cancel_grace_s must be >= 0")
        if self.rate_limit_per_minute < 1:
            raise ValueError("rate_limit_per_minute must be >= 1")
        if self.session_idle_minutes < 1 or self.session_max_hours < 1:
            raise ValueError("session_idle_minutes and session_max_hours must be >= 1")
        if self.session_idle_minutes > self.session_max_hours * 60:
            raise ValueError("session_idle_minutes must not exceed session_max_hours")
        if self.login_max_failures < 1 or self.login_lockout_minutes < 1:
            raise ValueError("login_max_failures and login_lockout_minutes must be >= 1")
        if not 30 <= self.mfa_challenge_ttl_s <= 900 or not 1 <= self.mfa_max_attempts <= 10:
            raise ValueError("mfa_challenge_ttl_s must be 30-900 and mfa_max_attempts 1-10")
        if "*" in self.cors_origins:
            raise ValueError("wildcard CORS origin is not allowed; list explicit origins")

    @property
    def db_path(self) -> Path:
        return self.data_dir / "metadata.sqlite"

    @property
    def uploads_dir(self) -> Path:
        return self.data_dir / "uploads"

    @property
    def results_dir(self) -> Path:
        return self.data_dir / "results"

    @property
    def render_cache_dir(self) -> Path:
        return self.data_dir / "cache" / "pages"

    @property
    def preview_limits(self) -> InputLimits:
        return replace(self.limits, max_bytes=min(self.preview_max_bytes, self.limits.max_bytes), max_pdf_pages=1)

    @classmethod
    def from_env(cls, *, artifacts: str | Path | None = None, data_dir: str | Path | None = None) -> Settings:
        """Read ``STRATAOCR_*`` environment variables; explicit arguments win over the environment."""
        base = InputLimits()
        limits = InputLimits(
            max_bytes=_env_int("MAX_UPLOAD_BYTES", base.max_bytes),
            max_pixels=_env_int("MAX_PIXELS", base.max_pixels),
            max_side=_env_int("MAX_SIDE", base.max_side),
            min_side=base.min_side,
            max_pdf_pages=_env_int("MAX_PDF_PAGES", base.max_pdf_pages),
            max_total_pixels=_env_int("MAX_TOTAL_PIXELS", base.max_total_pixels),
            pdf_dpi=_env_int("PDF_DPI", base.pdf_dpi),
            pdf_timeout_s=_env_float("PDF_TIMEOUT_S", base.pdf_timeout_s),
            pdf_text_timeout_s=_env_float("PDF_TEXT_TIMEOUT_S", base.pdf_text_timeout_s),
        )
        cors = tuple(o.strip() for o in (_env("CORS_ORIGINS", "") or "").split(",") if o.strip())
        ds = _env("DATASETS_ROOT", "datasets")
        return cls(
            data_dir=Path(data_dir or _env("DATA_DIR", "var") or "var"),
            artifacts=Path(artifacts or _env("ARTIFACTS", "artifacts") or "artifacts"),
            device=_env("DEVICE", "auto") or "auto",
            limits=limits,
            preview_max_bytes=_env_int("PREVIEW_MAX_BYTES", 10 * 1024 * 1024),
            preview_timeout_s=_env_float("PREVIEW_TIMEOUT_S", 60.0),
            render_concurrency=_env_int("RENDER_CONCURRENCY", 2),
            render_timeout_s=_env_float("RENDER_TIMEOUT_S", 120.0),
            max_queue=_env_int("MAX_QUEUE", 16),
            max_job_attempts=_env_int("MAX_JOB_ATTEMPTS", 3),
            workers=_env_int("WORKERS", 1),
            job_timeout_s=_env_float("JOB_TIMEOUT_S", 300.0),
            cancel_grace_s=_env_float("CANCEL_GRACE_S", 2.0),
            rate_limit_per_minute=_env_int("RATE_LIMIT_PER_MINUTE", 120),
            cors_origins=cors,
            retention_days=_env_int("RETENTION_DAYS", 0),
            page_cache_max_bytes=_env_int("PAGE_CACHE_MAX_BYTES", 2_000_000_000),
            maintenance_interval_s=_env_float("MAINTENANCE_INTERVAL_S", 3600.0),
            datasets_root=Path(ds) if ds else None,
            trusted_keys=Path(tk) if (tk := _env("TRUSTED_KEYS")) else None,
            session_idle_minutes=_env_int("SESSION_IDLE_MINUTES", 30),
            session_max_hours=_env_int("SESSION_MAX_HOURS", 12),
            cookie_secure=(_env("COOKIE_SECURE", "1") or "1").strip().lower() not in ("0", "false", "no", "off"),
            login_max_failures=_env_int("LOGIN_MAX_FAILURES", 5),
            login_lockout_minutes=_env_int("LOGIN_LOCKOUT_MINUTES", 15),
            mfa_challenge_ttl_s=_env_int("MFA_CHALLENGE_TTL_S", 300),
            mfa_max_attempts=_env_int("MFA_MAX_ATTEMPTS", 5),
            trusted_origins=tuple(o.strip() for o in (_env("TRUSTED_ORIGINS", "") or "").split(",") if o.strip()),
        )
