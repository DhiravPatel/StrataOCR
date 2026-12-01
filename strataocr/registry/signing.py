"""Ed25519 signatures for deployment model bundles (ADR-0025).

Checksums prove that a model matches its provenance, but whoever can write the artifact directory can replace both
together (threat model, "no artifact signing"). A bundle signature closes that gap: ``BUNDLE_MANIFEST.json`` pins the
SHA-256 of every model file and the registry content, so signing the manifest bytes authenticates the whole bundle.

- Signed message: ``b"strataocr-model-bundle-v1\\n" + manifest bytes`` (domain separation: a signature over a bundle
  cannot be replayed as a signature over anything else).
- Key id: first 16 hex digits of SHA-256(raw public key).
- Private keys: PKCS#8 PEM, mode 0600, optionally encrypted with ``STRATAOCR_SIGNING_PASSPHRASE``. Keep them on the
  release machine or in a KMS/HSM, never in the repository or on servers.
- Trusted keys: a directory of ``<key id>.pub`` files (PEM). A server started with ``STRATAOCR_TRUSTED_KEYS`` refuses to
  start unless its bundle verifies against one of them.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
from datetime import UTC, datetime
from pathlib import Path

from strataocr.core.errors import IntegrityError, ValidationFailed

SIGNATURE = "BUNDLE_SIGNATURE.json"
DOMAIN = b"strataocr-model-bundle-v1\n"
PASSPHRASE_ENV = "STRATAOCR_SIGNING_PASSPHRASE"  # noqa: S105 - the name of an env var, not a secret


def _raw_public(pub) -> bytes:
    from cryptography.hazmat.primitives import serialization

    return pub.public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)


def key_id(pub) -> str:
    return hashlib.sha256(_raw_public(pub)).hexdigest()[:16]


def generate_keypair(out_dir: str | Path) -> dict:
    """Write ``signing-<id>.pem`` (private, 0600) and ``<id>.pub`` (public) into ``out_dir``. Never overwrites."""
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    priv = Ed25519PrivateKey.generate()
    kid = key_id(priv.public_key())
    passphrase = os.environ.get(PASSPHRASE_ENV)
    enc = (serialization.BestAvailableEncryption(passphrase.encode()) if passphrase
           else serialization.NoEncryption())
    pem = priv.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, enc)
    priv_path, pub_path = out / f"signing-{kid}.pem", out / f"{kid}.pub"
    fd = os.open(priv_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(pem)
    pub_path.write_bytes(priv.public_key().public_bytes(serialization.Encoding.PEM,
                                                        serialization.PublicFormat.SubjectPublicKeyInfo))
    return {"key_id": kid, "private_key": str(priv_path), "public_key": str(pub_path),
            "encrypted": bool(passphrase)}


def _load_private(path: str | Path):
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    passphrase = os.environ.get(PASSPHRASE_ENV)
    try:
        key = serialization.load_pem_private_key(Path(path).read_bytes(),
                                                 password=passphrase.encode() if passphrase else None)
    except (ValueError, TypeError) as exc:
        raise ValidationFailed(f"cannot load signing key (wrong passphrase or not a PEM key): {exc}") from exc
    if not isinstance(key, Ed25519PrivateKey):
        raise ValidationFailed("signing key must be Ed25519")
    return key


def load_trusted_keys(path: str | Path) -> dict:
    """``<dir>/*.pub`` (or a single .pub file) -> {key id: public key}. The key id is recomputed, never trusted."""
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

    p = Path(path)
    files = sorted(p.glob("*.pub")) if p.is_dir() else [p]
    keys = {}
    for f in files:
        try:
            pub = serialization.load_pem_public_key(f.read_bytes())
        except (OSError, ValueError) as exc:
            raise ValidationFailed(f"unreadable trusted key {f.name}") from exc
        if not isinstance(pub, Ed25519PublicKey):
            raise ValidationFailed(f"trusted key {f.name} is not Ed25519")
        keys[key_id(pub)] = pub
    if not keys:
        raise ValidationFailed(f"no trusted keys (*.pub) found at {p}")
    return keys


def sign_bundle(bundle: str | Path, private_key: str | Path) -> dict:
    from strataocr.registry.bundle import MANIFEST

    root = Path(bundle)
    manifest = (root / MANIFEST).read_bytes()
    key = _load_private(private_key)
    sig = key.sign(DOMAIN + manifest)
    doc = {"format": 1, "algorithm": "ed25519", "key_id": key_id(key.public_key()), "signed_file": MANIFEST,
           "manifest_sha256": hashlib.sha256(manifest).hexdigest(),
           "signed_at": datetime.now(UTC).isoformat(timespec="seconds"),
           "signature": base64.b64encode(sig).decode("ascii")}
    (root / SIGNATURE).write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    return doc


def verify_signature(bundle: str | Path, trusted_keys: str | Path) -> str:
    """Return the signing key id, or raise IntegrityError (missing, malformed, untrusted key or bad signature)."""
    from cryptography.exceptions import InvalidSignature

    from strataocr.registry.bundle import MANIFEST

    root = Path(bundle)
    keys = load_trusted_keys(trusted_keys)
    sp = root / SIGNATURE
    if not sp.is_file():
        raise IntegrityError(f"bundle is not signed ({SIGNATURE} missing) but trusted keys are required")
    try:
        doc = json.loads(sp.read_text(encoding="utf-8"))
        kid, sig = str(doc["key_id"]), base64.b64decode(doc["signature"], validate=True)
        if doc.get("algorithm") != "ed25519" or doc.get("signed_file") != MANIFEST:
            raise ValueError("unsupported algorithm or signed file")
    except (ValueError, KeyError, TypeError, UnicodeDecodeError) as exc:
        raise IntegrityError(f"{SIGNATURE} is malformed") from exc
    if kid not in keys:
        raise IntegrityError(f"bundle signed by key {kid}, which is not trusted")
    try:
        keys[kid].verify(sig, DOMAIN + (root / MANIFEST).read_bytes())
    except InvalidSignature as exc:
        raise IntegrityError("bundle signature does not verify (manifest changed after signing?)") from exc
    return kid
