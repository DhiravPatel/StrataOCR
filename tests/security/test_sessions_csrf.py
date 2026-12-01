"""T-025 / ADR-0021: users, browser sessions, CSRF, lockout, user administration and audit review.

No OCR models are needed: these tests exercise authentication and authorization only.
"""

from __future__ import annotations

import io
import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from strataocr.api import accounts
from strataocr.api.app import create_app
from strataocr.api.settings import Settings
from strataocr.api.storage import MIGRATIONS, Store

PW = "correct horse battery staple"
API = "/api/v1"


def make_settings(tmp: Path, **kw) -> Settings:
    kw.setdefault("rate_limit_per_minute", 100_000)
    kw.setdefault("cookie_secure", False)  # TestClient talks plain http://testserver
    return Settings(data_dir=tmp / "var", artifacts=tmp / "no-artifacts", device="cpu", **kw)


def make_user(s: Settings, username: str, role: str, workspace: str = "ws-a", password: str = PW) -> dict:
    st = Store(s.data_dir)
    ws = st.ensure_workspace(workspace)
    return st.create_user(ws["id"], username, username, role, accounts.hash_password(password))


def make_key(s: Settings, role: str, workspace: str = "ws-a") -> dict:
    st = Store(s.data_dir)
    raw, _ = st.create_key(st.ensure_workspace(workspace)["id"], f"{role}-key", role)
    return {"Authorization": f"Bearer {raw}"}


def login(c: TestClient, username: str, password: str = PW, **headers):
    return c.post(f"{API}/auth/login", json={"username": username, "password": password}, headers=headers)


def signed_in(c: TestClient, username: str) -> dict:
    """Sign in on this client (cookie jar) and return headers carrying the CSRF token."""
    r = login(c, username)
    assert r.status_code == 200, r.text
    return {"X-CSRF-Token": r.json()["data"]["csrf_token"]}


@pytest.fixture()
def env(tmp_path):
    s = make_settings(tmp_path, login_max_failures=3)
    app = create_app(s)
    with TestClient(app) as c:
        yield c, s, app


def fresh(app) -> TestClient:
    return TestClient(app)  # separate cookie jar, same app/server state


# ----------------------------------------------------------------------------- credentials
def test_password_hashing_and_policy():
    h = accounts.hash_password(PW)
    assert h.startswith("scrypt$") and PW not in h
    assert accounts.verify_password(PW, h) and not accounts.verify_password(PW + "x", h)
    assert accounts.hash_password(PW) != h  # random salt
    assert accounts.verify_password("ＡＢＣ" + PW, accounts.hash_password("ABC" + PW))  # NFKC on both sides
    assert not accounts.verify_password(PW, "md5$abc") and not accounts.verify_password(PW, "garbage")
    for bad in ("short", "a" * 300, "aaaaaaaaaaaaaaaa", "alice-alice-1234\x00"):
        with pytest.raises(Exception):  # noqa: B017 - ValidationFailed
            accounts.check_password_policy(bad)
    with pytest.raises(Exception):  # noqa: B017
        accounts.check_password_policy("Alice.Example1", "alice.example1")
    assert accounts.normalize_username("  Alice@Example.org ") == "alice@example.org"
    with pytest.raises(Exception):  # noqa: B017
        accounts.normalize_username("../etc/passwd")


# ----------------------------------------------------------------------------- login / session
def test_login_sets_hardened_cookie_and_returns_csrf(tmp_path):
    s = make_settings(tmp_path, cookie_secure=True)
    make_user(s, "alice", "operator")
    with TestClient(create_app(s)) as c:
        r = login(c, "alice")
        assert r.status_code == 200, r.text
        cookie = r.headers["set-cookie"]
        for attr in ("HttpOnly", "Secure", "SameSite=strict", "Path=/api/v1", "Max-Age=43200"):
            assert attr.lower() in cookie.lower(), cookie
        data = r.json()["data"]
        assert data["user"]["username"] == "alice" and len(data["csrf_token"]) >= 40
        assert "password_hash" not in r.text and PW not in r.text and data["idle_timeout_s"] == 1800


def test_session_identity_and_csrf_enforced_on_state_changes(env):
    c, s, _ = env
    make_user(s, "alice", "operator")
    h = signed_in(c, "alice")
    me = c.get(f"{API}/me").json()["data"]
    assert me["auth"] == "session" and me["role"] == "operator" and me["key_id"] is None and me["user_id"]
    sess = c.get(f"{API}/auth/session").json()["data"]
    assert sess["csrf_token"] == h["X-CSRF-Token"]
    url = f"{API}/ocr/jobs"
    body = {"document_id": "0" * 32}
    r = c.post(url, json=body)  # no token
    assert r.status_code == 403 and r.json()["error"]["code"] == "csrf_failed"
    r = c.post(url, json=body, headers={"X-CSRF-Token": "wrong"})
    assert r.status_code == 403 and r.json()["error"]["code"] == "csrf_failed"
    r = c.post(url, json=body, headers=h)  # authorized; the document simply does not exist
    assert r.status_code == 404
    for hdr in ({"Origin": "https://evil.example"}, {"Sec-Fetch-Site": "cross-site"}, {"Sec-Fetch-Site": "same-site"}):
        r = c.post(url, json=body, headers={**h, **hdr})
        assert r.status_code == 403 and r.json()["error"]["code"] == "csrf_failed", hdr
    r = c.post(url, json=body, headers={**h, "Origin": "http://testserver", "Sec-Fetch-Site": "same-origin"})
    assert r.status_code == 404


def test_trusted_origin_is_accepted(tmp_path):
    s = make_settings(tmp_path, trusted_origins=("https://ocr.example.org",))
    make_user(s, "alice", "operator")
    with TestClient(create_app(s)) as c:
        h = signed_in(c, "alice")
        r = c.post(f"{API}/ocr/jobs", json={"document_id": "0" * 32}, headers={**h, "Origin": "https://ocr.example.org"})
        assert r.status_code == 404


def test_api_key_requests_need_no_csrf_and_header_wins_over_cookie(env):
    c, s, _ = env
    make_user(s, "reader", "readonly")
    signed_in(c, "reader")
    op = make_key(s, "operator")
    r = c.post(f"{API}/ocr/jobs", json={"document_id": "0" * 32}, headers=op)  # cookie present but ignored
    assert r.status_code == 404
    assert c.get(f"{API}/me", headers=op).json()["data"]["auth"] == "api_key"


def test_login_csrf_from_foreign_origin_is_refused(env):
    c, s, _ = env
    make_user(s, "alice", "operator")
    r = login(c, "alice", **{"Origin": "https://evil.example"})
    assert r.status_code == 403 and "set-cookie" not in r.headers


def test_failed_logins_are_indistinguishable_and_lock_the_account(env):
    c, s, app = env
    make_user(s, "alice", "operator")
    make_user(s, "bob", "operator")
    Store(s.data_dir).update_user(Store(s.data_dir).list_users()[1]["workspace_id"],
                                  [u for u in Store(s.data_dir).list_users() if u["username"] == "bob"][0]["id"],
                                  disabled=True)
    msgs = set()
    for u, pw in (("nobody", PW), ("alice", "wrong password 123"), ("bob", PW), ("", PW), ("Bad/Name", PW)):
        r = login(c, u or "x", pw) if u else login(c, "x", pw)
        assert r.status_code == 401, (u, r.text)
        msgs.add(r.json()["error"]["message"])
    assert msgs == {"invalid username or password"}
    for _ in range(2):  # 1 failure already recorded for alice; limit is 3
        assert login(c, "alice", "wrong password 123").status_code == 401
    assert login(c, "alice").status_code == 401  # locked: even the right password fails, same message
    st = Store(s.data_dir)
    alice = [u for u in st.list_users() if u["username"] == "alice"][0]
    assert alice["locked_until"]
    events, _ = st.list_audit(alice["workspace_id"], 50, 0, action="auth")
    assert any(e["detail"].get("locked") for e in events)
    assert any(e["detail"].get("reason") == "locked" for e in events)
    st.set_password(alice["workspace_id"], alice["id"], accounts.hash_password(PW))  # admin reset clears lockout
    assert login(fresh(app), "alice").status_code == 200


def test_failed_logins_are_rate_limited_per_ip(tmp_path):
    s = make_settings(tmp_path, rate_limit_per_minute=3)
    with TestClient(create_app(s)) as c:
        codes = [login(c, "nobody").status_code for _ in range(6)]
        assert codes[:3] == [401, 401, 401] and 429 in codes[3:]


def test_logout_revokes_session_and_clears_cookie(env):
    c, s, _ = env
    make_user(s, "alice", "operator")
    h = signed_in(c, "alice")
    token = c.cookies.get(accounts.SESSION_COOKIE)
    r = c.post(f"{API}/auth/logout")  # needs CSRF like any state change
    assert r.status_code == 403
    r = c.post(f"{API}/auth/logout", headers=h)
    assert r.status_code == 200 and accounts.SESSION_COOKIE in r.headers["set-cookie"]
    c.cookies.set(accounts.SESSION_COOKIE, token, path=API)  # replay the old cookie
    assert c.get(f"{API}/me").status_code == 401


def test_idle_and_absolute_expiry(env):
    c, s, _ = env
    make_user(s, "alice", "operator")
    signed_in(c, "alice")
    assert c.get(f"{API}/me").status_code == 200
    db = s.data_dir / "metadata.sqlite"
    old = (datetime.now(UTC) - timedelta(minutes=31)).isoformat(timespec="milliseconds")
    with sqlite3.connect(db) as conn:
        conn.execute("UPDATE sessions SET last_seen_at=?", (old,))
    assert c.get(f"{API}/me").status_code == 401  # idle
    signed_in(c, "alice")
    past = (datetime.now(UTC) - timedelta(seconds=1)).isoformat(timespec="milliseconds")
    with sqlite3.connect(db) as conn:
        conn.execute("UPDATE sessions SET expires_at=? WHERE revoked_at IS NULL", (past,))
    assert c.get(f"{API}/me").status_code == 401  # absolute
    assert Store(s.data_dir).purge_sessions(timedelta(minutes=30)) == 2


def test_password_change_revokes_other_sessions(env):
    c, s, app = env
    make_user(s, "alice", "operator")
    other = fresh(app)
    signed_in(other, "alice")
    h = signed_in(c, "alice")
    url = f"{API}/auth/password"
    r = c.post(url, json={"current_password": "wrong password 123", "new_password": "another long passphrase"},
               headers=h)
    assert r.status_code == 403
    r = c.post(url, json={"current_password": PW, "new_password": "short"}, headers=h)
    assert r.status_code == 422
    r = c.post(url, json={"current_password": PW, "new_password": "another long passphrase"}, headers=h)
    assert r.status_code == 200 and r.json()["data"]["csrf_token"] != h["X-CSRF-Token"]
    assert c.get(f"{API}/me").status_code == 200  # fresh session here
    assert other.get(f"{API}/me").status_code == 401  # everywhere else signed out
    assert login(fresh(app), "alice").status_code == 401
    assert login(fresh(app), "alice", "another long passphrase").status_code == 200
    key = make_key(s, "operator")
    r = c.post(url, json={"current_password": PW, "new_password": "x" * 20}, headers=key)
    assert r.status_code == 422  # API keys have no password


# ----------------------------------------------------------------------------- user administration
def test_user_admin_roles_isolation_and_guards(env):
    c, s, app = env
    admin = make_user(s, "root", "admin")
    h = signed_in(c, "root")
    r = c.post(f"{API}/admin/users", json={"username": "Op.One", "role": "operator"}, headers=h)
    assert r.status_code == 201, r.text
    op = r.json()["data"]
    assert op["username"] == "op.one" and len(op["password"]) >= 20 and "password_hash" not in r.text
    listing = c.get(f"{API}/admin/users").json()["data"]
    assert {u["username"] for u in listing} == {"root", "op.one"} and op["password"] not in str(listing)
    assert c.post(f"{API}/admin/users", json={"username": "op.one", "role": "operator"}, headers=h).status_code == 409
    assert c.post(f"{API}/admin/users", json={"username": "x1", "role": "god"}, headers=h).status_code == 422
    assert c.post(f"{API}/admin/users", json={"username": "weak", "role": "readonly", "password": "short"},
                  headers=h).status_code == 422
    # the new user can sign in with the one-time password; an operator cannot manage users
    oc = fresh(app)
    assert login(oc, "op.one", op["password"]).status_code == 200
    assert oc.get(f"{API}/admin/users").status_code == 403
    # role change applies immediately: the user's sessions are revoked
    r = c.patch(f"{API}/admin/users/{op['id']}", json={"role": "readonly"}, headers=h)
    assert r.status_code == 200 and r.json()["data"]["role"] == "readonly"
    assert oc.get(f"{API}/me").status_code == 401
    # self-protection and last-admin guard
    assert c.patch(f"{API}/admin/users/{admin['id']}", json={"role": "operator"}, headers=h).status_code == 403
    assert c.patch(f"{API}/admin/users/{admin['id']}", json={"disabled": True}, headers=h).status_code == 403
    key = make_key(s, "admin")
    Store(s.data_dir).revoke_key(admin["workspace_id"], c.get(f"{API}/me", headers=key).json()["data"]["key_id"])
    other_admin = c.post(f"{API}/admin/users", json={"username": "root2", "role": "admin"}, headers=h).json()["data"]
    assert c.patch(f"{API}/admin/users/{other_admin['id']}", json={"disabled": True}, headers=h).status_code == 200
    st = Store(s.data_dir)
    with pytest.raises(Exception) as exc:  # noqa: B017 - Conflict: no admin would remain
        st.update_user(admin["workspace_id"], admin["id"], role="operator")
    assert "without an active admin" in str(exc.value)
    # password reset by admin: one-time password, old sessions gone
    r = c.post(f"{API}/admin/users/{op['id']}/password", json={}, headers=h)
    assert r.status_code == 200 and len(r.json()["data"]["password"]) >= 20
    # workspace isolation: an admin of ws-b cannot see or change ws-a users
    make_user(s, "broot", "admin", workspace="ws-b")
    bc = fresh(app)
    bh = signed_in(bc, "broot")
    assert {u["username"] for u in bc.get(f"{API}/admin/users").json()["data"]} == {"broot"}
    assert bc.patch(f"{API}/admin/users/{op['id']}", json={"role": "admin"}, headers=bh).status_code == 404
    assert bc.post(f"{API}/admin/users/{op['id']}/password", json={}, headers=bh).status_code == 404


def test_disabled_user_is_signed_out(env):
    c, s, app = env
    make_user(s, "root", "admin")
    victim = make_user(s, "alice", "operator")
    h = signed_in(c, "root")
    ac = fresh(app)
    signed_in(ac, "alice")
    assert c.patch(f"{API}/admin/users/{victim['id']}", json={"disabled": True}, headers=h).status_code == 200
    assert ac.get(f"{API}/me").status_code == 401
    assert login(fresh(app), "alice").status_code == 401


# ----------------------------------------------------------------------------- audit review
def test_audit_records_user_actors_and_filters(env):
    c, s, app = env
    root = make_user(s, "root", "admin")
    h = signed_in(c, "root")
    op = c.post(f"{API}/admin/users", json={"username": "op", "role": "operator"}, headers=h).json()["data"]
    c.patch(f"{API}/admin/users/{op['id']}", json={"display_name": "Operator"}, headers=h)
    login(fresh(app), "op", "wrong password 123")
    r = c.get(f"{API}/audit", params={"action": "user"})
    assert r.status_code == 200
    rows = r.json()["data"]
    assert [e["action"] for e in rows] == ["user.update", "user.create"]
    assert all(e["user_id"] == root["id"] and e["username"] == "root" and e["key_id"] is None for e in rows)
    assert r.json()["meta"]["pagination"]["total"] == 2
    assert {e["action"] for e in c.get(f"{API}/audit", params={"action": "auth"}).json()["data"]} == \
        {"auth.login", "auth.login_failed"}
    assert all(e["user_id"] == op["id"] or e["target"] == op["id"]
               for e in c.get(f"{API}/audit", params={"actor": op["id"]}).json()["data"])
    future = (datetime.now(UTC) + timedelta(hours=1)).isoformat()
    assert c.get(f"{API}/audit", params={"since": future}).json()["data"] == []
    assert c.get(f"{API}/audit", params={"since": "yesterday"}).status_code == 422
    assert c.get(f"{API}/audit", params={"action": "user%"}).status_code == 422  # no LIKE injection
    assert c.get(f"{API}/audit", params={"action": "auth_"}).json()["data"] == []  # '_' is literal
    reader = make_key(s, "readonly")
    assert c.get(f"{API}/audit", headers=reader).status_code == 403
    make_user(s, "broot", "admin", workspace="ws-b")
    bc = fresh(app)
    signed_in(bc, "broot")
    assert {e["action"] for e in bc.get(f"{API}/audit").json()["data"]} == {"auth.login"}


# ----------------------------------------------------------------------------- migration and CLI
def test_upgrade_from_schema_v1_keeps_data(tmp_path):
    data = tmp_path / "var"
    data.mkdir()
    with sqlite3.connect(data / "metadata.sqlite") as conn:  # a database written by the v1 code
        conn.execute("CREATE TABLE schema_version (version INTEGER NOT NULL, applied_at TEXT NOT NULL)")
        conn.executescript(MIGRATIONS[0])
        conn.execute("INSERT INTO schema_version VALUES(1, 'then')")
        conn.execute("INSERT INTO workspaces VALUES('w1','ws-a','then')")
        conn.execute("INSERT INTO audit_events(ts,workspace_id,key_id,action,target,request_id,detail) "
                     "VALUES('2026-01-01T00:00:00.000+00:00','w1','k1','key.create','k1',NULL,'{}')")
    st = Store(data)
    assert st.schema_version() == len(MIGRATIONS)
    assert st.mfa_policy("w1") == "none"  # migration 4 default: existing workspaces keep single-factor sign-in
    rows, total = st.list_audit("w1", 10, 0)
    assert total == 1 and rows[0]["key_id"] == "k1" and rows[0]["user_id"] is None


def test_cli_user_administration(tmp_path, capsys, monkeypatch):
    from strataocr.cli.main import main

    d = str(tmp_path / "var")
    monkeypatch.setattr("sys.stdin", io.StringIO(PW + "\n"))
    assert main(["admin", "create-user", "--workspace", "ws-a", "--username", "Root", "--role", "admin",
                 "--password-stdin", "--data-dir", d]) == 0
    assert main(["admin", "create-user", "--workspace", "ws-a", "--username", "op", "--role", "operator",
                 "--generate-password", "--data-dir", d]) == 0
    out = capsys.readouterr().out
    otp = [ln.split(": ", 1)[1] for ln in out.splitlines() if ln.startswith("one-time password")][0]
    st = Store(d)
    users = {u["username"]: u for u in st.list_users()}
    assert set(users) == {"root", "op"}
    assert accounts.verify_password(PW, st.user_for_login("root")["password_hash"])
    assert accounts.verify_password(otp, st.user_for_login("op")["password_hash"])
    assert main(["admin", "set-user", "--username", "op", "--role", "reviewer", "--disable", "--data-dir", d]) == 0
    assert st.get_user(users["op"]["workspace_id"], users["op"]["id"])["disabled_at"]
    assert main(["admin", "reset-password", "--username", "op", "--generate-password", "--data-dir", d]) == 0
    assert main(["--json", "admin", "list-users", "--data-dir", d]) == 0
    listing = capsys.readouterr().out
    assert "password_hash" not in listing and PW not in listing
    with pytest.raises(SystemExit):  # passwords are never accepted on the command line
        main(["admin", "create-user", "--workspace", "ws-a", "--username", "x", "--role", "admin",
              "--password", PW, "--data-dir", d])
    actions = [e["action"] for e in st.list_audit(users["op"]["workspace_id"], 20, 0)[0]]
    assert actions.count("user.create") == 2 and "user.update" in actions and "user.password_reset" in actions


def test_relogin_revokes_previous_session_and_password_guessing_locks(env):
    c, s, app = env
    make_user(s, "alice", "operator")
    signed_in(c, "alice")
    first = c.cookies.get(accounts.SESSION_COOKIE)
    h = signed_in(c, "alice")  # same browser signs in again
    replay = fresh(app)
    replay.cookies.set(accounts.SESSION_COOKIE, first, path=API)
    assert replay.get(f"{API}/me").status_code == 401
    for _ in range(3):  # login_max_failures=3 in this fixture
        r = c.post(f"{API}/auth/password", json={"current_password": "guess guess guess",
                                                  "new_password": "another long passphrase"}, headers=h)
        assert r.status_code == 403
    assert login(fresh(app), "alice").status_code == 401  # account locked by the guesses
