"""Roles, permissions, rate limiting and API-specific error types."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass

from strataocr.core.errors import StrataError

READONLY = frozenset({"documents:read", "jobs:read", "results:read", "models:read", "capabilities:read",
                      "annotations:read"})
# Reviewers correct text and approve other people's corrections (four-eyes: never their own revision).
REVIEWER = READONLY | {"results:export", "annotations:write", "annotations:review"}
OPERATOR = (READONLY | {"results:export", "annotations:write"}
            | {"documents:write", "documents:delete", "jobs:write", "preview:run"})
ADMIN = OPERATOR | {"annotations:review", "annotations:export", "keys:manage", "users:manage", "audit:read",
                    "models:provenance", "datasets:read", "experiments:read", "system:read"}

PERMISSIONS: dict[str, frozenset[str]] = {
    "readonly": READONLY,
    "reviewer": frozenset(REVIEWER),
    "operator": frozenset(OPERATOR),
    "admin": frozenset(ADMIN),
}


class Conflict(StrataError):
    code = "conflict"
    http_status = 409


class ResultNotReady(StrataError):
    code = "result_not_ready"
    http_status = 409


class MethodNotAllowed(StrataError):
    code = "method_not_allowed"
    http_status = 405


class MfaUnavailable(StrataError):
    """The server cannot open a user's sealed TOTP seed (secret key missing or replaced). Fails closed."""
    code = "mfa_unavailable"
    http_status = 503


class CsrfFailed(StrataError):
    code = "csrf_failed"
    http_status = 403


@dataclass(frozen=True)
class Principal:
    """The caller: an API key (header auth) or a signed-in user (session cookie auth)."""

    key_id: str | None
    workspace_id: str
    role: str
    name: str
    user_id: str | None = None
    session_id: str | None = None

    @property
    def auth(self) -> str:
        return "session" if self.session_id else "api_key"

    @property
    def actor_id(self) -> str:
        return self.user_id or self.key_id or "unknown"

    def can(self, permission: str) -> bool:
        return permission in PERMISSIONS.get(self.role, frozenset())


class TokenBucket:
    """Per-identity token bucket: ``capacity`` tokens, refilled at ``capacity`` per minute."""

    def __init__(self, per_minute: int, max_identities: int = 10_000):
        self.capacity = float(per_minute)
        self.rate = per_minute / 60.0
        self.max_identities = max_identities
        self._state: dict[str, tuple[float, float]] = {}
        self._lock = threading.Lock()

    def take(self, identity: str) -> float:
        """Consume a token. Returns 0.0 if allowed, else seconds until a token is available."""
        now = time.monotonic()
        with self._lock:
            tokens, last = self._state.get(identity, (self.capacity, now))
            tokens = min(self.capacity, tokens + (now - last) * self.rate)
            if tokens >= 1.0:
                self._state[identity] = (tokens - 1.0, now)
                allowed = 0.0
            else:
                self._state[identity] = (tokens, now)
                allowed = (1.0 - tokens) / self.rate
            if len(self._state) > self.max_identities:  # bound memory: drop the stalest identities
                for k, _ in sorted(self._state.items(), key=lambda kv: kv[1][1])[: len(self._state) // 10]:
                    self._state.pop(k, None)
            return allowed
