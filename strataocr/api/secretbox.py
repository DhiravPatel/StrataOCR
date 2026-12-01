"""Authenticated encryption at rest for server-side secrets such as TOTP seeds (T-049, ADR-0024).

AES-256-GCM from pyca/cryptography. Ciphertexts are bound to their row through associated data (for example the
user id), so a seed copied onto another user's row does not decrypt.

Key resolution, in order:
1. ``STRATAOCR_SECRET_KEY``: 32 random bytes, base64url (``strataocr users mfa-keygen`` prints one). Recommended for
   deployments, because the key then lives with the other secrets and never in the data directory.
2. ``<data_dir>/keys/secret.key``: generated on first use with mode 0600. The ``keys/`` directory is excluded from
   ``strataocr backup``, so a stolen backup cannot decrypt seeds. The key must be backed up separately, or enrolled
   users have to enroll again after a restore.

Format: ``v1.<key id>.<base64url(nonce || ciphertext+tag)>``, where the key id is the first 8 hex digits of
SHA-256(key). A ciphertext made with another key fails with :class:`SecretKeyMismatch` rather than a generic error.
Decryption failures never fall back to anything: callers fail closed.
"""

from __future__ import annotations

import base64
import hashlib
import os
import secrets
from collections.abc import Mapping
from pathlib import Path

ENV_KEY = "STRATAOCR_SECRET_KEY"
KEY_DIR = "keys"
KEY_FILE = "secret.key"
_VERSION = "v1"


class SecretKeyMismatch(RuntimeError):
    """The ciphertext was produced with a different server key."""


class SecretCorrupt(RuntimeError):
    """The ciphertext is malformed or fails authentication."""


def _b64e(b: bytes) -> str:
    return base64.urlsafe_b64encode(b).decode("ascii").rstrip("=")


def _b64d(s: str) -> bytes:
    return base64.urlsafe_b64decode(s + "=" * (-len(s) % 4))


def generate_key() -> str:
    return _b64e(secrets.token_bytes(32))


def _parse_key(raw: str, source: str) -> bytes:
    try:
        key = _b64d(raw.strip())
    except ValueError as exc:
        raise ValueError(f"{source} is not valid base64url") from exc
    if len(key) != 32:
        raise ValueError(f"{source} must decode to exactly 32 bytes (got {len(key)})")
    return key


def load_or_create_key(data_dir: Path, env: Mapping[str, str] | None = None) -> bytes:
    raw = (os.environ if env is None else env).get(ENV_KEY)
    if raw:
        return _parse_key(raw, ENV_KEY)
    kdir = Path(data_dir) / KEY_DIR
    path = kdir / KEY_FILE
    if path.is_file():
        if path.stat().st_mode & 0o077:
            os.chmod(path, 0o600)  # tighten: the key must never be group/world readable
        return _parse_key(path.read_text(encoding="ascii"), str(path))
    kdir.mkdir(parents=True, exist_ok=True)
    os.chmod(kdir, 0o700)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)  # O_EXCL: never clobber a concurrent writer
    with os.fdopen(fd, "w", encoding="ascii") as f:
        f.write(generate_key() + "\n")
    return _parse_key(path.read_text(encoding="ascii"), str(path))


class SecretBox:
    def __init__(self, key: bytes):
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM

        if len(key) != 32:
            raise ValueError("key must be 32 bytes")
        self._aead = AESGCM(key)
        self.key_id = hashlib.sha256(key).hexdigest()[:8]

    def seal(self, plaintext: bytes, aad: str) -> str:
        nonce = secrets.token_bytes(12)  # random 96-bit nonce; seeds are few, far below the 2^32 message bound
        ct = self._aead.encrypt(nonce, plaintext, aad.encode("utf-8"))
        return f"{_VERSION}.{self.key_id}.{_b64e(nonce + ct)}"

    def open(self, token: str, aad: str) -> bytes:
        from cryptography.exceptions import InvalidTag

        try:
            version, key_id, body = token.split(".")
        except (ValueError, AttributeError) as exc:
            raise SecretCorrupt("malformed sealed secret") from exc
        if version != _VERSION:
            raise SecretCorrupt(f"unsupported sealed secret version {version!r}")
        if key_id != self.key_id:
            raise SecretKeyMismatch(f"sealed with key {key_id}, server key is {self.key_id}")
        try:
            raw = _b64d(body)
        except ValueError as exc:
            raise SecretCorrupt("malformed sealed secret") from exc
        if len(raw) < 12 + 16:
            raise SecretCorrupt("sealed secret too short")
        try:
            return self._aead.decrypt(raw[:12], raw[12:], aad.encode("utf-8"))
        except InvalidTag as exc:
            raise SecretCorrupt("sealed secret failed authentication") from exc
