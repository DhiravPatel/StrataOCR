"""T-049 / ADR-0024: TOTP multi-factor authentication, sealed seeds, recovery codes, policy and admin reset.

No OCR models are needed. The TOTP clock is pinned so replay and skew behaviour is deterministic.
"""

from __future__ import annotations

import base64
import os
import sqlite3
import stat
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from strataocr.api import totp
from strataocr.api.app import create_app
from strataocr.api.secretbox import (
    ENV_KEY,
    SecretBox,
    SecretCorrupt,
    SecretKeyMismatch,
    generate_key,
    load_or_create_key,
)
from strataocr.api.storage import Store
from strataocr.ops.backup import create_backup
from tests.security.test_sessions_csrf import API, PW, login, make_key, make_settings, make_user, signed_in

T0 = 1_900_000_000.0  # pinned clock (a 30 s step boundary is irrelevant: codes are computed with the same clock)


@pytest.fixture()
def clock(monkeypatch):
    now = {"t": T0}
    monkeypatch.setattr(totp, "_clock", lambda: now["t"])
    return now


@pytest.fixture()
def env(tmp_path, clock, monkeypatch):
    monkeypatch.delenv(ENV_KEY, raising=False)
    s = make_settings(tmp_path, login_max_failures=4)
    app = create_app(s)
    with TestClient(app) as c:
        yield c, s


def seed_of(secret_b32: str) -> bytes:
    return base64.b32decode(secret_b32 + "=" * (-len(secret_b32) % 8))


def code(seed: bytes, clock: dict, offset_steps: int = 0) -> str:
    return totp.totp(seed, clock["t"] + 30 * offset_steps)


def enroll_signed_in(c: TestClient, username: str, clock: dict) -> tuple[bytes, list[str], dict]:
    h = signed_in(c, username)
    r = c.post(f"{API}/auth/mfa/enroll/start", json={}, headers=h)
    assert r.status_code == 200, r.text
    d = r.json()["data"]
    assert d["otpauth_uri"].startswith("otpauth://totp/StrataOCR%3A")
    seed = seed_of(d["secret"])
    r = c.post(f"{API}/auth/mfa/enroll/confirm", json={"code": code(seed, clock)}, headers=h)
    assert r.status_code == 200, r.text
    out = r.json()["data"]
    assert len(out["recovery_codes"]) == 10 and out["user"]["mfa_enabled"] is True
    return seed, out["recovery_codes"], {"X-CSRF-Token": out["csrf_token"]}


def audit_actions(s) -> list[str]:
    with sqlite3.connect(s.data_dir / "metadata.sqlite") as db:
        return [r[0] for r in db.execute("SELECT action FROM audit_events ORDER BY id")]


# ------------------------------------------------------------------ secretbox
def test_secretbox_round_trip_binding_and_tamper():
    key = base64.urlsafe_b64decode(generate_key() + "=")
    box = SecretBox(key)
    sealed = box.seal(b"seed-bytes", aad="totp:u1")
    assert box.open(sealed, aad="totp:u1") == b"seed-bytes"
    assert b"seed-bytes" not in sealed.encode()
    with pytest.raises(SecretCorrupt):
        box.open(sealed, aad="totp:u2")  # moved to another user's row
    v, kid, body = sealed.split(".")
    flipped = body[:-2] + ("A" if body[-2] != "A" else "B") + body[-1]
    with pytest.raises(SecretCorrupt):
        box.open(f"{v}.{kid}.{flipped}", aad="totp:u1")
    with pytest.raises(SecretKeyMismatch):
        SecretBox(os.urandom(32)).open(sealed, aad="totp:u1")
    with pytest.raises(SecretCorrupt):
        box.open("garbage", aad="totp:u1")


def test_key_file_is_private_and_env_key_is_validated(tmp_path):
    k1 = load_or_create_key(tmp_path, env={})
    path = tmp_path / "keys" / "secret.key"
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert load_or_create_key(tmp_path, env={}) == k1  # stable across restarts
    good = generate_key()
    assert load_or_create_key(tmp_path, env={ENV_KEY: good}) != k1  # env wins
    with pytest.raises(ValueError, match="32 bytes"):
        load_or_create_key(tmp_path, env={ENV_KEY: base64.urlsafe_b64encode(b"short").decode()})


def test_backup_excludes_the_secret_key(tmp_path):
    data = tmp_path / "var"
    load_or_create_key(data, env={})
    (data / "metadata.sqlite").write_bytes(b"")
    out = tmp_path / "b.tar.gz"
    create_backup({"data": data}, out)
    with tarfile.open(out) as t:
        names = t.getnames()
    assert not any("keys/" in n or n.endswith("secret.key") for n in names), names


# ------------------------------------------------------------------ sign-in flow
def test_enroll_then_two_step_login_and_replay_refused(env, clock):
    c, s = env
    make_user(s, "alice", "operator")
    seed, _, _ = enroll_signed_in(c, "alice", clock)
    # the sealed seed is not stored in clear text
    with sqlite3.connect(s.data_dir / "metadata.sqlite") as db:
        sealed = db.execute("SELECT secret_sealed FROM user_mfa").fetchone()[0]
    assert totp.b32(seed) not in sealed and sealed.startswith("v1.")

    c.cookies.clear()
    r = login(c, "alice")
    d = r.json()["data"]
    assert r.status_code == 200 and d["mfa_required"] and d["next"] == "mfa_verify"
    assert "csrf_token" not in d and "strataocr_session" not in r.cookies  # no session before the 2nd factor
    # the code used at enrollment (same step) is a replay
    r = c.post(f"{API}/auth/mfa/verify", json={"challenge": d["challenge"], "code": code(seed, clock)})
    assert r.status_code == 401
    r = c.post(f"{API}/auth/mfa/verify", json={"challenge": d["challenge"], "code": code(seed, clock, 1)})
    assert r.status_code == 200, r.text
    h = {"X-CSRF-Token": r.json()["data"]["csrf_token"]}
    assert c.get(f"{API}/auth/mfa", headers=h).json()["data"]["enabled"] is True
    # challenge is single use
    r = c.post(f"{API}/auth/mfa/verify", json={"challenge": d["challenge"], "code": code(seed, clock, 1)})
    assert r.status_code == 401
    acts = audit_actions(s)
    assert "auth.mfa_enroll" in acts and "auth.mfa_challenge" in acts and "auth.mfa_verify_failed" in acts


def test_recovery_code_works_once(env, clock):
    c, s = env
    make_user(s, "bob", "reviewer")
    _, codes, _ = enroll_signed_in(c, "bob", clock)
    c.cookies.clear()
    ch = login(c, "bob").json()["data"]["challenge"]
    r = c.post(f"{API}/auth/mfa/verify", json={"challenge": ch, "code": codes[0].upper().replace("-", " ")})
    assert r.status_code == 200, r.text
    c.cookies.clear()
    ch = login(c, "bob").json()["data"]["challenge"]
    assert c.post(f"{API}/auth/mfa/verify", json={"challenge": ch, "code": codes[0]}).status_code == 401
    assert "auth.mfa_recovery_used" in audit_actions(s)


def test_wrong_codes_count_toward_lockout_and_challenge_attempts(env, clock):
    c, s = env
    make_user(s, "carol", "operator")
    seed, _, _ = enroll_signed_in(c, "carol", clock)
    c.cookies.clear()
    ch = login(c, "carol").json()["data"]["challenge"]
    for _ in range(4):  # login_max_failures=4
        assert c.post(f"{API}/auth/mfa/verify", json={"challenge": ch, "code": "000000"}).status_code == 401
    # account is now locked: even a correct password + code is refused
    r = login(c, "carol")
    assert r.status_code == 401


def test_expired_or_wrong_purpose_challenge(env, clock):
    c, s = env
    make_user(s, "dave", "operator")
    seed, _, _ = enroll_signed_in(c, "dave", clock)
    c.cookies.clear()
    ch = login(c, "dave").json()["data"]["challenge"]
    # a verify challenge cannot start an enrollment (which would replace the seed)
    assert c.post(f"{API}/auth/mfa/enroll/start", json={"challenge": ch}).status_code in (401, 409)
    with sqlite3.connect(s.data_dir / "metadata.sqlite") as db:
        db.execute("UPDATE mfa_challenges SET expires_at='2000-01-01T00:00:00.000+00:00'")
    ch2 = ch
    r = c.post(f"{API}/auth/mfa/verify", json={"challenge": ch2, "code": code(seed, clock, 1)})
    assert r.status_code == 401


def test_policy_forces_enrollment_at_login(env, clock):
    c, s = env
    admin = make_user(s, "root", "admin")
    make_user(s, "erin", "operator")
    h = signed_in(c, "root")
    r = c.put(f"{API}/admin/security/mfa-policy", json={"require_mfa_for": "admin"}, headers=h)
    assert r.status_code == 200 and r.json()["data"]["require_mfa_for"] == "admin"
    assert c.put(f"{API}/admin/security/mfa-policy", json={"require_mfa_for": "x"}, headers=h).status_code == 422
    c.cookies.clear()
    # operators are not covered by "admin"
    assert "csrf_token" in login(c, "erin").json()["data"]
    c.cookies.clear()
    d = login(c, "root").json()["data"]
    assert d["next"] == "mfa_enroll"
    r = c.post(f"{API}/auth/mfa/enroll/start", json={"challenge": d["challenge"]})
    assert r.status_code == 200
    seed = seed_of(r.json()["data"]["secret"])
    r = c.post(f"{API}/auth/mfa/enroll/confirm", json={"challenge": d["challenge"], "code": code(seed, clock)})
    assert r.status_code == 200, r.text
    out = r.json()["data"]
    assert out["user"]["id"] == admin["id"] and len(out["recovery_codes"]) == 10 and out["csrf_token"]
    h = {"X-CSRF-Token": out["csrf_token"]}
    # policy covers this admin: self-disable is refused
    r = c.post(f"{API}/auth/mfa/disable", json={"current_password": PW, "code": code(seed, clock, 1)}, headers=h)
    assert r.status_code == 403
    assert "workspace.mfa_policy" in audit_actions(s)


def test_disable_needs_password_and_code(env, clock):
    c, s = env
    make_user(s, "fay", "operator")
    seed, _, h = enroll_signed_in(c, "fay", clock)
    r = c.post(f"{API}/auth/mfa/disable", json={"current_password": "wrong password!!", "code": code(seed, clock, 1)},
               headers=h)
    assert r.status_code == 401
    r = c.post(f"{API}/auth/mfa/disable", json={"current_password": PW, "code": code(seed, clock, 1)}, headers=h)
    assert r.status_code == 200, r.text
    c.cookies.clear()
    assert "csrf_token" in login(c, "fay").json()["data"]  # single-step login again


def test_recovery_code_regeneration_invalidates_old(env, clock):
    c, s = env
    make_user(s, "gus", "operator")
    seed, old, h = enroll_signed_in(c, "gus", clock)
    r = c.post(f"{API}/auth/mfa/recovery-codes", json={"code": old[0]}, headers=h)
    assert r.status_code == 401  # needs an authenticator code, not a recovery code
    c.cookies.clear()
    h = signed_in_mfa(c, "gus", code(seed, clock, 1))
    r = c.post(f"{API}/auth/mfa/recovery-codes", json={"code": code(seed, clock, -1)}, headers=h)
    assert r.status_code == 401  # step -1 is older than the last used step
    clock["t"] += 60
    r = c.post(f"{API}/auth/mfa/recovery-codes", json={"code": code(seed, clock)}, headers=h)
    assert r.status_code == 200
    new = r.json()["data"]["recovery_codes"]
    assert set(new).isdisjoint(old)
    c.cookies.clear()
    ch = login(c, "gus").json()["data"]["challenge"]
    assert c.post(f"{API}/auth/mfa/verify", json={"challenge": ch, "code": old[1]}).status_code == 401


def signed_in_mfa(c: TestClient, username: str, totp_code: str) -> dict:
    ch = login(c, username).json()["data"]["challenge"]
    r = c.post(f"{API}/auth/mfa/verify", json={"challenge": ch, "code": totp_code})
    assert r.status_code == 200, r.text
    return {"X-CSRF-Token": r.json()["data"]["csrf_token"]}


def test_admin_reset_other_user_not_self_and_revokes_sessions(env, clock):
    c, s = env
    admin = make_user(s, "root", "admin")
    target = make_user(s, "hal", "operator")
    enroll_signed_in(c, "hal", clock)
    c.cookies.clear()
    h = signed_in(c, "root")
    users = {u["username"]: u for u in c.get(f"{API}/admin/users", headers=h).json()["data"]}
    assert users["hal"]["mfa_enabled"] is True and users["root"]["mfa_enabled"] is False
    assert c.post(f"{API}/admin/users/{admin['id']}/mfa/reset", headers=h).status_code == 403
    r = c.post(f"{API}/admin/users/{target['id']}/mfa/reset", headers=h)
    assert r.status_code == 200 and r.json()["data"]["mfa_enabled"] is False
    assert r.json()["data"]["sessions_revoked"] >= 1
    assert "user.mfa_reset" in audit_actions(s)
    # an operator cannot reset anyone
    op = make_key(s, "operator")
    assert c.post(f"{API}/admin/users/{admin['id']}/mfa/reset", headers=op).status_code == 403


def test_api_keys_cannot_use_user_mfa_endpoints(env):
    c, s = env
    k = make_key(s, "admin")
    assert c.post(f"{API}/auth/mfa/enroll/start", json={}, headers=k).status_code == 422


def test_changed_server_key_fails_closed(env, clock, monkeypatch):
    c, s = env
    make_user(s, "ivy", "operator")
    seed, _, _ = enroll_signed_in(c, "ivy", clock)
    c.cookies.clear()
    monkeypatch.setenv(ENV_KEY, generate_key())  # a fresh app process with another key
    with TestClient(create_app(s)) as c2:
        ch = login(c2, "ivy").json()["data"]["challenge"]
        r = c2.post(f"{API}/auth/mfa/verify", json={"challenge": ch, "code": code(seed, clock, 1)})
        assert r.status_code == 503 and r.json()["error"]["code"] == "mfa_unavailable"
        assert "csrf_token" not in (r.json().get("data") or {})


def test_cli_break_glass_reset_and_policy(env, clock, tmp_path):
    c, s = env
    make_user(s, "jay", "admin")
    enroll_signed_in(c, "jay", clock)
    cli = [sys.executable, "-m", "strataocr.cli.main"]
    r = subprocess.run([*cli, "admin", "reset-mfa", "--username", "jay", "--data-dir", str(s.data_dir)],
                       capture_output=True, text=True, check=False)
    assert r.returncode == 0, r.stderr
    st = Store(s.data_dir)
    assert st.mfa_state(st.list_users()[0]["id"]) is None
    r = subprocess.run([*cli, "admin", "mfa-policy", "--workspace", "ws-a", "--set", "all", "--data-dir",
                        str(s.data_dir)], capture_output=True, text=True, check=False)
    assert r.returncode == 0 and '"all"' in r.stdout
    assert Path(s.data_dir / "keys" / "secret.key").is_file()
