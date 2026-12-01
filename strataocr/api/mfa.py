"""Multi-factor authentication for Studio users (T-049, ADR-0024): TOTP plus single-use recovery codes.

- Seeds are sealed with AES-256-GCM (:mod:`strataocr.api.secretbox`), with the user id as associated data.
- Recovery codes: ten 80-bit random codes, shown once. Only HMAC-SHA256(server key, user id + code) is stored, so a
  stolen database without the key cannot be brute-forced offline. The codes are high-entropy, so unlike passwords
  they do not need a slow hash.
- A TOTP step is accepted once: the last used step is advanced with an atomic compare-and-set, so a replayed code
  (including two concurrent requests carrying the same code) is refused.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import secrets

from strataocr.api import totp
from strataocr.api.secretbox import SecretBox

RECOVERY_CODES = 10
_RECOVERY_BYTES = 10  # 80 bits -> 16 base32 characters


def required_for(policy: str, role: str) -> bool:
    return policy == "all" or (policy == "admin" and role == "admin")


def new_recovery_codes(n: int = RECOVERY_CODES) -> list[str]:
    out = []
    for _ in range(n):
        raw = base64.b32encode(secrets.token_bytes(_RECOVERY_BYTES)).decode("ascii").lower()
        out.append("-".join(raw[i:i + 4] for i in range(0, 16, 4)))
    return out


def normalize_recovery_code(code: str) -> str:
    return "".join(ch for ch in (code or "").lower() if ch.isalnum())


def recovery_hash(key: bytes, user_id: str, code: str) -> str:
    msg = f"{user_id}:{normalize_recovery_code(code)}".encode()
    return hmac.new(key, msg, hashlib.sha256).hexdigest()


def looks_like_totp(code: str) -> bool:
    c = (code or "").strip().replace(" ", "")
    return len(c) == totp.DIGITS and c.isdigit()


def seal_seed(box: SecretBox, user_id: str, seed: bytes) -> str:
    return box.seal(seed, aad=f"totp:{user_id}")


def open_seed(box: SecretBox, user_id: str, sealed: str) -> bytes:
    return box.open(sealed, aad=f"totp:{user_id}")
