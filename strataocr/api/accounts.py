"""User credentials and browser sessions (T-025, ADR-0021). Standard library only.

- Passwords: scrypt (RFC 7914) with a per-password random salt; the encoded hash carries its parameters so they can
  be raised later without breaking existing users. Verification is constant-time.
- Session and CSRF tokens: 256-bit random, URL-safe. Only their SHA-256 is stored; the raw session token lives in an
  HttpOnly cookie, the raw CSRF token is handed to the page (synchronizer-token pattern).
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import re
import secrets
import unicodedata

from strataocr.core.errors import ValidationFailed

SCRYPT_N, SCRYPT_R, SCRYPT_P = 2**14, 8, 1  # ~16 MB, ~50 ms per hash on the dev machine
_SCRYPT_MAXMEM = 64 * 1024 * 1024
PASSWORD_MIN, PASSWORD_MAX = 12, 256  # NIST SP 800-63B: length over composition rules; no truncation
USERNAME_RE = re.compile(r"^[a-z0-9][a-z0-9_.@-]{1,63}$")
SESSION_COOKIE = "strataocr_session"
CSRF_HEADER = "x-csrf-token"


def _b64(b: bytes) -> str:
    return base64.urlsafe_b64encode(b).decode("ascii").rstrip("=")


def _unb64(s: str) -> bytes:
    return base64.urlsafe_b64decode(s + "=" * (-len(s) % 4))


def normalize_username(name: str) -> str:
    u = unicodedata.normalize("NFKC", (name or "").strip()).lower()
    if not USERNAME_RE.match(u):
        raise ValidationFailed("username must be 2-64 characters: lowercase letters, digits and _ . @ -")
    return u


def check_password_policy(password: str, username: str | None = None) -> str:
    """Return the NFKC-normalized password or raise. Length-based policy (no composition rules)."""
    if not isinstance(password, str):
        raise ValidationFailed("password must be a string")
    pw = unicodedata.normalize("NFKC", password)
    if len(pw) < PASSWORD_MIN:
        raise ValidationFailed(f"password must be at least {PASSWORD_MIN} characters")
    if len(pw) > PASSWORD_MAX:
        raise ValidationFailed(f"password must be at most {PASSWORD_MAX} characters")
    if not pw.isprintable():
        raise ValidationFailed("password must not contain control characters")
    if username and pw.lower() == username.lower():
        raise ValidationFailed("password must not equal the username")
    if len(set(pw)) < 4:
        raise ValidationFailed("password is too repetitive")
    return pw


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    dk = hashlib.scrypt(password.encode("utf-8"), salt=salt, n=SCRYPT_N, r=SCRYPT_R, p=SCRYPT_P,
                        maxmem=_SCRYPT_MAXMEM, dklen=32)
    return f"scrypt${SCRYPT_N}${SCRYPT_R}${SCRYPT_P}${_b64(salt)}${_b64(dk)}"


def verify_password(password: str, encoded: str) -> bool:
    try:
        algo, n, r, p, salt, dk = encoded.split("$")
        if algo != "scrypt":
            return False
        want = _unb64(dk)
        got = hashlib.scrypt(unicodedata.normalize("NFKC", password).encode("utf-8"), salt=_unb64(salt), n=int(n),
                             r=int(r), p=int(p), maxmem=_SCRYPT_MAXMEM, dklen=len(want))
    except (ValueError, TypeError):
        return False
    return hmac.compare_digest(got, want)


# A fixed hash used to spend the same time on unknown usernames as on known ones (no user enumeration by timing).
DUMMY_HASH = hash_password(secrets.token_urlsafe(16))


def new_token() -> str:
    return secrets.token_urlsafe(32)


def token_hash(raw: str) -> str:
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()
