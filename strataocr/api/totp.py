"""TOTP (RFC 6238 / RFC 4226) for Studio MFA (T-049, ADR-0024 - Proposed). Standard library only.

Only the algorithm lives here. Storing TOTP seeds needs authenticated encryption at rest (seeds cannot be hashed:
the server must recompute codes). That storage layer is deliberately NOT implemented until the dependency decision
in ADR-0024 is made; nothing here is wired into login yet.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import secrets
import struct
import time
from urllib.parse import quote, urlencode

DIGITS = 6
PERIOD = 30
SKEW_STEPS = 1  # accept the previous/next 30 s step for clock drift (RFC 6238 §5.2 recommends at most one)
_DIGESTS = {"SHA1": hashlib.sha1, "SHA256": hashlib.sha256, "SHA512": hashlib.sha512}


def new_secret(nbytes: int = 20) -> bytes:
    """A random 160-bit seed (RFC 4226 §4 recommends at least 128 bits; authenticator apps expect 160)."""
    return secrets.token_bytes(nbytes)


def b32(secret: bytes) -> str:
    return base64.b32encode(secret).decode("ascii").rstrip("=")


def hotp(secret: bytes, counter: int, *, digits: int = DIGITS, algorithm: str = "SHA1") -> str:
    """RFC 4226 HOTP with dynamic truncation."""
    if counter < 0:
        raise ValueError("counter must be non-negative")
    mac = hmac.new(secret, struct.pack(">Q", counter), _DIGESTS[algorithm]).digest()
    offset = mac[-1] & 0x0F
    code = (struct.unpack(">I", mac[offset:offset + 4])[0] & 0x7FFFFFFF) % (10 ** digits)
    return str(code).zfill(digits)


def time_step(now: float | None = None, period: int = PERIOD) -> int:
    return int((time.time() if now is None else now) // period)


def totp(secret: bytes, now: float | None = None, *, digits: int = DIGITS, period: int = PERIOD,
         algorithm: str = "SHA1") -> str:
    return hotp(secret, time_step(now, period), digits=digits, algorithm=algorithm)


def verify(secret: bytes, code: str, *, now: float | None = None, last_used_step: int | None = None,
           skew: int = SKEW_STEPS) -> int | None:
    """Return the matched time step, or None. Constant-time comparison; a step at or before ``last_used_step`` is
    refused so a code cannot be replayed (the caller stores the returned step)."""
    code = (code or "").strip().replace(" ", "")
    if len(code) != DIGITS or not code.isdigit():
        return None
    step = time_step(now)
    matched = None
    for s in range(step - skew, step + skew + 1):  # check every candidate: no early exit on match
        if s >= 0 and hmac.compare_digest(hotp(secret, s), code):
            matched = s
    if matched is None or (last_used_step is not None and matched <= last_used_step):
        return None
    return matched


def provisioning_uri(secret: bytes, account: str, issuer: str = "StrataOCR") -> str:
    """otpauth:// URI for authenticator apps (shown once at enrollment; never logged)."""
    label = quote(f"{issuer}:{account}")
    return f"otpauth://totp/{label}?" + urlencode({"secret": b32(secret), "issuer": issuer, "algorithm": "SHA1",
                                                  "digits": DIGITS, "period": PERIOD})
