"""ADR-0025: Ed25519-signed model bundles; servers with trusted keys refuse unsigned or tampered bundles."""

from __future__ import annotations

import json
import stat
from pathlib import Path

import pytest

from strataocr.core.errors import IntegrityError, ValidationFailed
from strataocr.registry.bundle import MANIFEST, create_bundle, verify_bundle
from strataocr.registry.signing import SIGNATURE, generate_keypair, sign_bundle, verify_signature


@pytest.fixture()
def keys(tmp_path, monkeypatch):
    monkeypatch.delenv("STRATAOCR_SIGNING_PASSPHRASE", raising=False)
    k = generate_keypair(tmp_path / "keys")
    trusted = tmp_path / "trusted"
    trusted.mkdir()
    (trusted / f"{k['key_id']}.pub").write_bytes(Path(k["public_key"]).read_bytes())
    return k | {"trusted": trusted}


@pytest.fixture()
def bundle(tiny_models, tmp_path):
    create_bundle(tiny_models["artifacts"], tmp_path / "bundle")
    return tmp_path / "bundle"


def test_keygen_is_private_and_never_overwrites(keys, tmp_path):
    assert stat.S_IMODE((tmp_path / "keys" / f"signing-{keys['key_id']}.pem").stat().st_mode) == 0o600
    assert len(keys["key_id"]) == 16 and not keys["encrypted"]
    second = generate_keypair(tmp_path / "keys")  # a new pair, new file names; the first key is untouched
    assert second["key_id"] != keys["key_id"]


def test_sign_and_verify(bundle, keys):
    sign_bundle(bundle, keys["private_key"])
    r = verify_bundle(bundle, keys["trusted"])
    assert r["ok"] and r["signed_by"] == keys["key_id"]
    assert verify_bundle(bundle)["signed_by"] is None  # without trusted keys the signature is not checked


def test_unsigned_untrusted_and_tampered_bundles_are_refused(bundle, keys, tmp_path):
    with pytest.raises(IntegrityError, match="not signed"):
        verify_bundle(bundle, keys["trusted"])
    other = generate_keypair(tmp_path / "other")
    sign_bundle(bundle, other["private_key"])
    with pytest.raises(IntegrityError, match="not trusted"):
        verify_bundle(bundle, keys["trusted"])

    sign_bundle(bundle, keys["private_key"])
    # attacker edits the manifest (e.g. to bless a swapped checkpoint): signature no longer verifies
    m = json.loads((bundle / MANIFEST).read_text())
    m["source_commit"] = "deadbeef"
    (bundle / MANIFEST).write_text(json.dumps(m))
    with pytest.raises(IntegrityError, match="does not verify"):
        verify_signature(bundle, keys["trusted"])


def test_swapped_model_file_is_caught_even_with_a_valid_signature(bundle, keys):
    sign_bundle(bundle, keys["private_key"])
    victim = next(p for p in (bundle / "models").rglob("*.safetensors"))
    victim.write_bytes(victim.read_bytes()[:-1] + b"\x00")
    with pytest.raises(IntegrityError, match="changed"):
        verify_bundle(bundle, keys["trusted"])


def test_malformed_signature_file(bundle, keys):
    for bad in ("{", "[]", '{"key_id": 1}', json.dumps({"algorithm": "rsa", "key_id": keys["key_id"],
                                                       "signature": "AA==", "signed_file": MANIFEST})):
        (bundle / SIGNATURE).write_text(bad)
        with pytest.raises(IntegrityError):
            verify_bundle(bundle, keys["trusted"])


def test_encrypted_private_key(tmp_path, monkeypatch, bundle):
    monkeypatch.setenv("STRATAOCR_SIGNING_PASSPHRASE", "correct horse battery staple")
    k = generate_keypair(tmp_path / "enc")
    assert k["encrypted"] and b"ENCRYPTED" in Path(k["private_key"]).read_bytes()
    sign_bundle(bundle, k["private_key"])
    monkeypatch.setenv("STRATAOCR_SIGNING_PASSPHRASE", "wrong")
    with pytest.raises(ValidationFailed, match="passphrase"):
        sign_bundle(bundle, k["private_key"])


def test_server_refuses_to_start_on_unsigned_bundle(bundle, keys, tmp_path):
    from fastapi.testclient import TestClient

    from strataocr.api.app import create_app
    from strataocr.api.settings import Settings

    s = Settings(data_dir=tmp_path / "var", artifacts=bundle, device="cpu", trusted_keys=keys["trusted"],
                 cookie_secure=False)
    with pytest.raises(IntegrityError):
        create_app(s)
    sign_bundle(bundle, keys["private_key"])
    with TestClient(create_app(s)) as c:
        assert c.get("/api/v1/health/live").status_code == 200
