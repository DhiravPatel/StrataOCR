"""Application metadata store (SQLite, WAL) plus on-disk blobs under generated ids (ADR-0009).

Every query that touches tenant data takes ``workspace_id`` and filters on it. Client-supplied
filenames are stored as metadata (basename only) and are never used to build filesystem paths.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import re
import secrets
import shutil
import sqlite3
import threading
import uuid
from collections.abc import Iterator
from contextlib import closing, contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path, PurePosixPath

from strataocr.core.errors import NotFound, ValidationFailed
from strataocr.core.io import atomic_write_bytes, atomic_write_json, safe_join

ROLES = ("admin", "operator", "reviewer", "readonly")
JOB_STATUSES = ("queued", "running", "succeeded", "partial", "failed", "cancelled")
TERMINAL = ("succeeded", "partial", "failed", "cancelled")
WITH_RESULT = ("succeeded", "partial")  # a stored result exists (partial: some pages failed, spec v2 REQ-BAT-001)
RETRYABLE = ("failed", "cancelled", "partial")
MFA_POLICIES = ("none", "admin", "all")
KEY_PREFIX = "sk_strata_"
_KEY_RE = re.compile(r"^sk_strata_[A-Za-z0-9_-]{20,128}$")
_ID_RE = re.compile(r"^[0-9a-f]{32}$")
_HEX_RE = re.compile(r"^[0-9a-f]{8,64}$")
_WS_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")

MIGRATIONS: list[str] = [
    # 1: initial schema
    """
    CREATE TABLE workspaces (
      id TEXT PRIMARY KEY,
      name TEXT NOT NULL UNIQUE,
      created_at TEXT NOT NULL
    );
    CREATE TABLE api_keys (
      id TEXT PRIMARY KEY,
      workspace_id TEXT NOT NULL REFERENCES workspaces(id),
      name TEXT NOT NULL,
      role TEXT NOT NULL,
      key_hash TEXT NOT NULL UNIQUE,
      key_prefix TEXT NOT NULL,
      created_at TEXT NOT NULL,
      revoked_at TEXT,
      last_used_at TEXT
    );
    CREATE INDEX api_keys_prefix ON api_keys(key_prefix);
    CREATE TABLE documents (
      id TEXT PRIMARY KEY,
      workspace_id TEXT NOT NULL REFERENCES workspaces(id),
      original_filename TEXT NOT NULL,
      mime TEXT NOT NULL,
      bytes INTEGER NOT NULL,
      sha256 TEXT NOT NULL,
      pages INTEGER,
      created_at TEXT NOT NULL,
      deleted_at TEXT
    );
    CREATE INDEX documents_ws ON documents(workspace_id, created_at);
    CREATE TABLE jobs (
      id TEXT PRIMARY KEY,
      workspace_id TEXT NOT NULL REFERENCES workspaces(id),
      document_id TEXT NOT NULL REFERENCES documents(id),
      status TEXT NOT NULL,
      error_code TEXT,
      error_message TEXT,
      idempotency_key TEXT,
      request_id TEXT,
      created_at TEXT NOT NULL,
      started_at TEXT,
      finished_at TEXT,
      result_path TEXT
    );
    CREATE INDEX jobs_ws ON jobs(workspace_id, created_at);
    CREATE INDEX jobs_doc ON jobs(workspace_id, document_id);
    CREATE UNIQUE INDEX jobs_idem ON jobs(workspace_id, idempotency_key) WHERE idempotency_key IS NOT NULL;
    CREATE TABLE audit_events (
      id INTEGER PRIMARY KEY AUTOINCREMENT,
      ts TEXT NOT NULL,
      workspace_id TEXT,
      key_id TEXT,
      action TEXT NOT NULL,
      target TEXT,
      request_id TEXT,
      detail TEXT
    );
    CREATE INDEX audit_ws ON audit_events(workspace_id, id);
    """,
    # 2: users, browser sessions (cookie auth with CSRF tokens), user actors in the audit log (T-025, ADR-0021)
    """
    CREATE TABLE users (
      id TEXT PRIMARY KEY,
      workspace_id TEXT NOT NULL REFERENCES workspaces(id),
      username TEXT NOT NULL UNIQUE,
      display_name TEXT NOT NULL,
      role TEXT NOT NULL,
      password_hash TEXT NOT NULL,
      created_at TEXT NOT NULL,
      password_changed_at TEXT NOT NULL,
      disabled_at TEXT,
      last_login_at TEXT,
      failed_logins INTEGER NOT NULL DEFAULT 0,
      locked_until TEXT
    );
    CREATE INDEX users_ws ON users(workspace_id, username);
    CREATE TABLE sessions (
      id TEXT PRIMARY KEY,
      token_hash TEXT NOT NULL UNIQUE,
      csrf_token TEXT NOT NULL,
      user_id TEXT NOT NULL REFERENCES users(id),
      workspace_id TEXT NOT NULL REFERENCES workspaces(id),
      created_at TEXT NOT NULL,
      last_seen_at TEXT NOT NULL,
      expires_at TEXT NOT NULL,
      revoked_at TEXT
    );
    CREATE INDEX sessions_user ON sessions(user_id);
    ALTER TABLE audit_events ADD COLUMN user_id TEXT;
    CREATE INDEX audit_ws_action ON audit_events(workspace_id, action, id)
    """,
    # 3: human annotations with append-only revisions, review workflow and explicit exports (T-035, ADR-0022)
    """
    CREATE TABLE annotations (
      id TEXT PRIMARY KEY,
      workspace_id TEXT NOT NULL REFERENCES workspaces(id),
      document_id TEXT NOT NULL REFERENCES documents(id),
      page_index INTEGER NOT NULL,
      status TEXT NOT NULL,
      current_revision INTEGER NOT NULL,
      source_job_id TEXT,
      created_at TEXT NOT NULL,
      updated_at TEXT NOT NULL,
      reviewed_by TEXT,
      reviewed_at TEXT,
      review_comment TEXT,
      deleted_at TEXT
    );
    CREATE UNIQUE INDEX annotations_page ON annotations(workspace_id, document_id, page_index) WHERE deleted_at IS NULL;
    CREATE INDEX annotations_ws ON annotations(workspace_id, status, updated_at);
    CREATE TABLE annotation_revisions (
      annotation_id TEXT NOT NULL REFERENCES annotations(id),
      revision INTEGER NOT NULL,
      sha256 TEXT NOT NULL,
      bytes INTEGER NOT NULL,
      author_id TEXT NOT NULL,
      author_kind TEXT NOT NULL,
      created_at TEXT NOT NULL,
      comment TEXT,
      changes TEXT NOT NULL,
      PRIMARY KEY (annotation_id, revision)
    );
    CREATE TABLE annotation_exports (
      id TEXT PRIMARY KEY,
      workspace_id TEXT NOT NULL REFERENCES workspaces(id),
      status TEXT NOT NULL,
      dataset_id TEXT NOT NULL,
      dataset_version TEXT NOT NULL,
      split TEXT NOT NULL,
      created_by TEXT NOT NULL,
      created_at TEXT NOT NULL,
      finished_at TEXT,
      error TEXT,
      pages INTEGER,
      archive_sha256 TEXT,
      archive_bytes INTEGER,
      documents TEXT NOT NULL,
      annotation_ids TEXT NOT NULL,
      validation TEXT
    );
    CREATE INDEX annotation_exports_ws ON annotation_exports(workspace_id, created_at)
    """,
    # 4: multi-factor authentication (T-049, ADR-0024): encrypted TOTP seeds, hashed recovery codes, single-use
    # sign-in challenges and the workspace MFA policy
    """
    CREATE TABLE user_mfa (
      user_id TEXT PRIMARY KEY REFERENCES users(id),
      workspace_id TEXT NOT NULL REFERENCES workspaces(id),
      secret_sealed TEXT NOT NULL,
      created_at TEXT NOT NULL,
      enabled_at TEXT,
      last_step INTEGER
    );
    CREATE TABLE mfa_recovery_codes (
      user_id TEXT NOT NULL REFERENCES users(id),
      code_hash TEXT NOT NULL,
      created_at TEXT NOT NULL,
      used_at TEXT,
      PRIMARY KEY (user_id, code_hash)
    );
    CREATE TABLE mfa_challenges (
      id TEXT PRIMARY KEY,
      token_hash TEXT NOT NULL UNIQUE,
      user_id TEXT NOT NULL REFERENCES users(id),
      workspace_id TEXT NOT NULL REFERENCES workspaces(id),
      purpose TEXT NOT NULL,
      created_at TEXT NOT NULL,
      expires_at TEXT NOT NULL,
      attempts INTEGER NOT NULL DEFAULT 0,
      used_at TEXT
    );
    CREATE INDEX mfa_challenges_user ON mfa_challenges(user_id);
    ALTER TABLE workspaces ADD COLUMN require_mfa_for TEXT NOT NULL DEFAULT 'none'
    """,
    # 5: pipeline profiles and job retry (spec v2 §14.2, REQ-BAT-001, ADR-0028)
    """
    ALTER TABLE jobs ADD COLUMN profile TEXT NOT NULL DEFAULT 'balanced';
    ALTER TABLE jobs ADD COLUMN attempts INTEGER NOT NULL DEFAULT 1
    """,
]


def now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")


def hash_key(raw: str) -> str:
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def generate_key() -> str:
    return KEY_PREFIX + secrets.token_urlsafe(32)


def is_valid_id(value: str) -> bool:
    return bool(_ID_RE.match(value or ""))


def safe_basename(name: str | None) -> str:
    """Reduce a client-supplied filename to a printable basename (metadata only, never a path)."""
    if not name:
        return "upload"
    base = PurePosixPath(name.replace("\\", "/")).name
    base = "".join(ch for ch in base if ch.isprintable() and ch not in '<>:"|?*').strip()
    if base in ("", ".", ".."):
        return "upload"
    return base[:255]


class Store:
    def __init__(self, data_dir: str | Path):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.data_dir / "metadata.sqlite"
        self.uploads = self.data_dir / "uploads"
        self.results = self.data_dir / "results"
        self.page_cache = self.data_dir / "cache" / "pages"  # rendered page PNGs (T-041), generated names only
        self._write_lock = threading.Lock()
        self.migrate()

    # ------------------------------------------------------------------ plumbing
    def _connect(self) -> sqlite3.Connection:
        c = sqlite3.connect(self.db_path, timeout=30, isolation_level=None, check_same_thread=False)
        c.row_factory = sqlite3.Row
        c.execute("PRAGMA journal_mode=WAL")
        c.execute("PRAGMA foreign_keys=ON")
        c.execute("PRAGMA busy_timeout=30000")
        return c

    @contextmanager
    def _tx(self) -> Iterator[sqlite3.Connection]:
        with closing(self._connect()) as c:
            c.execute("BEGIN IMMEDIATE")
            try:
                yield c
            except BaseException:
                c.execute("ROLLBACK")
                raise
            c.execute("COMMIT")

    @contextmanager
    def _ro(self) -> Iterator[sqlite3.Connection]:
        with closing(self._connect()) as c:
            yield c

    def migrate(self) -> int:
        with self._tx() as c:
            c.execute("CREATE TABLE IF NOT EXISTS schema_version (version INTEGER NOT NULL, applied_at TEXT NOT NULL)")
            row = c.execute("SELECT MAX(version) AS v FROM schema_version").fetchone()
            current = row["v"] or 0
            for i, sql in enumerate(MIGRATIONS, start=1):
                if i <= current:
                    continue
                for stmt in (s.strip() for s in sql.split(";")):
                    if stmt:
                        c.execute(stmt)
                c.execute("INSERT INTO schema_version VALUES(?,?)", (i, now_iso()))
                current = i
        return current

    def schema_version(self) -> int:
        with self._ro() as c:
            return c.execute("SELECT MAX(version) AS v FROM schema_version").fetchone()["v"] or 0

    # ------------------------------------------------------------------ workspaces & keys
    def ensure_workspace(self, name: str) -> dict:
        if not _WS_NAME_RE.match(name):
            raise ValidationFailed("workspace name must match [A-Za-z0-9][A-Za-z0-9_.-]{0,63}")
        with self._tx() as c:
            row = c.execute("SELECT * FROM workspaces WHERE name=?", (name,)).fetchone()
            if row is None:
                c.execute("INSERT INTO workspaces(id,name,created_at) VALUES(?,?,?)",
                          (uuid.uuid4().hex, name, now_iso()))
                row = c.execute("SELECT * FROM workspaces WHERE name=?", (name,)).fetchone()
        return dict(row)

    def get_workspace(self, workspace_id: str) -> dict:
        with self._ro() as c:
            row = c.execute("SELECT * FROM workspaces WHERE id=?", (workspace_id,)).fetchone()
        if row is None:
            raise NotFound("workspace not found")
        return dict(row)

    def create_key(self, workspace_id: str, name: str, role: str) -> tuple[str, dict]:
        """Create an API key. Returns ``(raw_key, metadata)``; the raw key is not stored."""
        if role not in ROLES:
            raise ValidationFailed(f"role must be one of {', '.join(ROLES)}")
        name = (name or "").strip()
        if not name or len(name) > 100 or not name.isprintable():
            raise ValidationFailed("key name must be 1-100 printable characters")
        raw = generate_key()
        kid = uuid.uuid4().hex
        with self._tx() as c:
            if c.execute("SELECT 1 FROM workspaces WHERE id=?", (workspace_id,)).fetchone() is None:
                raise NotFound("workspace not found")
            c.execute("INSERT INTO api_keys(id,workspace_id,name,role,key_hash,key_prefix,created_at) "
                      "VALUES(?,?,?,?,?,?,?)", (kid, workspace_id, name, role, hash_key(raw), raw[:16], now_iso()))
        return raw, self.get_key(workspace_id, kid)

    def get_key(self, workspace_id: str, key_id: str) -> dict:
        with self._ro() as c:
            row = c.execute("SELECT id,workspace_id,name,role,key_prefix,created_at,revoked_at,last_used_at "
                            "FROM api_keys WHERE id=? AND workspace_id=?", (key_id, workspace_id)).fetchone()
        if row is None:
            raise NotFound("api key not found")
        return dict(row)

    def list_keys(self, workspace_id: str | None = None) -> list[dict]:
        q = ("SELECT k.id,k.workspace_id,w.name AS workspace,k.name,k.role,k.key_prefix,k.created_at,k.revoked_at,"
             "k.last_used_at FROM api_keys k JOIN workspaces w ON w.id=k.workspace_id")
        args: tuple = ()
        if workspace_id is not None:
            q += " WHERE k.workspace_id=?"
            args = (workspace_id,)
        with self._ro() as c:
            return [dict(r) for r in c.execute(q + " ORDER BY k.created_at", args)]

    def revoke_key(self, workspace_id: str, key_id: str) -> dict:
        with self._tx() as c:
            cur = c.execute("UPDATE api_keys SET revoked_at=? WHERE id=? AND workspace_id=? AND revoked_at IS NULL",
                            (now_iso(), key_id, workspace_id))
            if cur.rowcount == 0 and c.execute("SELECT 1 FROM api_keys WHERE id=? AND workspace_id=?",
                                               (key_id, workspace_id)).fetchone() is None:
                raise NotFound("api key not found")
        return self.get_key(workspace_id, key_id)

    def authenticate(self, raw: str) -> dict | None:
        """Return the active key row for ``raw`` or None. Hash comparison is constant-time."""
        if not raw or not _KEY_RE.match(raw):
            return None
        digest = hash_key(raw)
        with self._ro() as c:
            rows = c.execute("SELECT id,workspace_id,name,role,key_hash,revoked_at,last_used_at FROM api_keys "
                             "WHERE key_prefix=?", (raw[:16],)).fetchall()
        match = None
        for r in rows:
            if hmac.compare_digest(r["key_hash"], digest):
                match = r
        if match is None or match["revoked_at"] is not None:
            return None
        out = dict(match)
        out.pop("key_hash")
        # throttle last_used_at writes to at most once a minute per key
        last = out.get("last_used_at")
        if not last or datetime.fromisoformat(last) < datetime.now(UTC) - timedelta(seconds=60):
            with self._tx() as c:
                c.execute("UPDATE api_keys SET last_used_at=? WHERE id=?", (now_iso(), out["id"]))
        return out

    # ------------------------------------------------------------------ audit
    def audit(self, workspace_id: str | None, key_id: str | None, action: str, target: str | None,
              request_id: str | None, detail: dict | None = None, *, user_id: str | None = None) -> None:
        with self._tx() as c:
            self._audit_tx(c, workspace_id, key_id, action, target, request_id, detail, user_id)

    @staticmethod
    def _audit_tx(c: sqlite3.Connection, workspace_id, key_id, action, target, request_id, detail, user_id) -> None:
        c.execute("INSERT INTO audit_events(ts,workspace_id,key_id,user_id,action,target,request_id,detail) "
                  "VALUES(?,?,?,?,?,?,?,?)", (now_iso(), workspace_id, key_id, user_id, action, target, request_id,
                                              json.dumps(detail or {}, sort_keys=True)))

    def list_audit(self, workspace_id: str, limit: int, offset: int, *, action: str | None = None,
                   actor: str | None = None, since: str | None = None, until: str | None = None,
                   ) -> tuple[list[dict], int]:
        """Workspace audit events, newest first. ``action`` matches exactly or as a ``prefix.`` (e.g. ``user``);
        ``actor`` is a key id or user id; ``since``/``until`` are ISO-8601 bounds (inclusive/exclusive)."""
        where, args = ["a.workspace_id=?"], [workspace_id]
        if action:
            where.append("(a.action=? OR a.action LIKE ? ESCAPE '\\')")
            args += [action, action.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + ".%"]
        if actor:
            where.append("(a.key_id=? OR a.user_id=?)")
            args += [actor, actor]
        for bound, op in ((since, ">="), (until, "<")):
            if bound:
                try:
                    ts = datetime.fromisoformat(bound)
                except ValueError as exc:
                    raise ValidationFailed("since/until must be ISO-8601 timestamps") from exc
                if ts.tzinfo is None:
                    ts = ts.replace(tzinfo=UTC)
                where.append(f"a.ts {op} ?")
                args.append(ts.astimezone(UTC).isoformat(timespec="milliseconds"))
        cond = " AND ".join(where)
        # Only fixed SQL fragments are concatenated; every value is a bound parameter.
        q = ("SELECT a.id,a.ts,a.key_id,a.user_id,u.username AS username,k.name AS key_name,a.action,a.target,"  # noqa: S608
             "a.request_id,a.detail FROM audit_events a LEFT JOIN users u ON u.id=a.user_id "
             "LEFT JOIN api_keys k ON k.id=a.key_id WHERE " + cond + " ORDER BY a.id DESC LIMIT ? OFFSET ?")
        with self._ro() as c:
            rows = c.execute(q, (*args, limit, offset)).fetchall()
            total = c.execute("SELECT COUNT(*) FROM audit_events a WHERE " + cond, args).fetchone()[0]  # noqa: S608
        out = []
        for r in rows:
            d = dict(r)
            d["detail"] = json.loads(d["detail"] or "{}")
            out.append(d)
        return out, total

    # ------------------------------------------------------------------ users (T-025)
    _USER_COLS = ("id,workspace_id,username,display_name,role,created_at,password_changed_at,disabled_at,"
                  "last_login_at,failed_logins,locked_until")
    _MFA_COL = "(SELECT m.enabled_at IS NOT NULL FROM user_mfa m WHERE m.user_id=users.id) AS mfa_enabled"

    def create_user(self, workspace_id: str, username: str, display_name: str, role: str,
                    password_hash: str) -> dict:
        if role not in ROLES:
            raise ValidationFailed(f"role must be one of {', '.join(ROLES)}")
        display_name = (display_name or username).strip()
        if not display_name or len(display_name) > 100 or not display_name.isprintable():
            raise ValidationFailed("display name must be 1-100 printable characters")
        uid, ts = uuid.uuid4().hex, now_iso()
        with self._tx() as c:
            if c.execute("SELECT 1 FROM workspaces WHERE id=?", (workspace_id,)).fetchone() is None:
                raise NotFound("workspace not found")
            if c.execute("SELECT 1 FROM users WHERE username=?", (username,)).fetchone() is not None:
                from strataocr.api.security import Conflict

                raise Conflict("username is already taken")
            c.execute("INSERT INTO users(id,workspace_id,username,display_name,role,password_hash,created_at,"
                      "password_changed_at) VALUES(?,?,?,?,?,?,?,?)",
                      (uid, workspace_id, username, display_name, role, password_hash, ts, ts))
        return self.get_user(workspace_id, uid)

    def get_user(self, workspace_id: str, user_id: str) -> dict:
        with self._ro() as c:
            row = c.execute(f"SELECT {self._USER_COLS},{self._MFA_COL} FROM users "  # noqa: S608
                            "WHERE id=? AND workspace_id=?",
                            (user_id, workspace_id)).fetchone()
        if row is None:
            raise NotFound("user not found")
        return dict(row)

    def list_users(self, workspace_id: str | None = None) -> list[dict]:
        q = f"SELECT u.{self._USER_COLS.replace(',', ',u.')},w.name AS workspace," \
            f"{self._MFA_COL.replace('users.id', 'u.id')} FROM users u " \
            "JOIN workspaces w ON w.id=u.workspace_id"  # noqa: S608
        args: tuple = ()
        if workspace_id is not None:
            q += " WHERE u.workspace_id=?"
            args = (workspace_id,)
        with self._ro() as c:
            return [dict(r) for r in c.execute(q + " ORDER BY u.username", args)]

    def user_for_login(self, username: str) -> dict | None:
        """Row including the password hash (internal use by the login flow only)."""
        with self._ro() as c:
            row = c.execute(f"SELECT {self._USER_COLS},password_hash FROM users WHERE username=?",  # noqa: S608
                            (username,)).fetchone()
        return dict(row) if row else None

    def user_for_login_by_id(self, user_id: str) -> dict | None:
        """Like :meth:`user_for_login`, by id (second sign-in step)."""
        with self._ro() as c:
            row = c.execute(f"SELECT {self._USER_COLS},password_hash FROM users WHERE id=?",  # noqa: S608
                            (user_id,)).fetchone()
        return dict(row) if row else None

    def revoke_user_sessions(self, user_id: str) -> int:
        with self._tx() as c:
            return c.execute("UPDATE sessions SET revoked_at=? WHERE user_id=? AND revoked_at IS NULL",
                             (now_iso(), user_id)).rowcount

    def password_hash(self, workspace_id: str, user_id: str) -> str:
        with self._ro() as c:
            row = c.execute("SELECT password_hash FROM users WHERE id=? AND workspace_id=?",
                            (user_id, workspace_id)).fetchone()
        if row is None:
            raise NotFound("user not found")
        return str(row[0])

    def record_login_failure(self, user_id: str, max_failures: int, lockout: timedelta) -> bool:
        """Count a failed password; lock the account for ``lockout`` after ``max_failures``. True if now locked."""
        with self._tx() as c:
            row = c.execute("SELECT failed_logins FROM users WHERE id=?", (user_id,)).fetchone()
            if row is None:
                return False
            n = row[0] + 1
            locked = n >= max_failures
            c.execute("UPDATE users SET failed_logins=?, locked_until=? WHERE id=?",
                      (0 if locked else n,
                       (datetime.now(UTC) + lockout).isoformat(timespec="milliseconds") if locked else None, user_id))
        return locked

    def record_login_success(self, user_id: str) -> None:
        with self._tx() as c:
            c.execute("UPDATE users SET failed_logins=0, locked_until=NULL, last_login_at=? WHERE id=?",
                      (now_iso(), user_id))

    def _active_admins(self, c: sqlite3.Connection, workspace_id: str) -> int:
        users = c.execute("SELECT COUNT(*) FROM users WHERE workspace_id=? AND role='admin' AND disabled_at IS NULL",
                          (workspace_id,)).fetchone()[0]
        keys = c.execute("SELECT COUNT(*) FROM api_keys WHERE workspace_id=? AND role='admin' AND revoked_at IS NULL",
                         (workspace_id,)).fetchone()[0]
        return int(users) + int(keys)

    def update_user(self, workspace_id: str, user_id: str, *, role: str | None = None,
                    disabled: bool | None = None, display_name: str | None = None) -> tuple[dict, dict]:
        """Change role/disabled/display name. Refuses a change that removes the workspace's last active admin
        (users and admin API keys both count).
        Disabling or changing the role revokes the user's sessions. Returns ``(user, changes)``."""
        if role is not None and role not in ROLES:
            raise ValidationFailed(f"role must be one of {', '.join(ROLES)}")
        if display_name is not None:
            display_name = display_name.strip()
            if not display_name or len(display_name) > 100 or not display_name.isprintable():
                raise ValidationFailed("display name must be 1-100 printable characters")
        changes: dict = {}
        with self._tx() as c:
            admins_before = self._active_admins(c, workspace_id)
            row = c.execute("SELECT role,disabled_at,display_name FROM users WHERE id=? AND workspace_id=?",
                            (user_id, workspace_id)).fetchone()
            if row is None:
                raise NotFound("user not found")
            if role is not None and role != row["role"]:
                changes["role"] = {"from": row["role"], "to": role}
                c.execute("UPDATE users SET role=? WHERE id=?", (role, user_id))
            if disabled is not None and disabled != (row["disabled_at"] is not None):
                changes["disabled"] = disabled
                c.execute("UPDATE users SET disabled_at=? WHERE id=?", (now_iso() if disabled else None, user_id))
            if display_name is not None and display_name != row["display_name"]:
                changes["display_name"] = True
                c.execute("UPDATE users SET display_name=? WHERE id=?", (display_name, user_id))
            if admins_before > 0 and self._active_admins(c, workspace_id) == 0:
                from strataocr.api.security import Conflict

                raise Conflict("this change would leave the workspace without an active admin")
            if "role" in changes or changes.get("disabled"):
                c.execute("UPDATE sessions SET revoked_at=? WHERE user_id=? AND revoked_at IS NULL",
                          (now_iso(), user_id))
        return self.get_user(workspace_id, user_id), changes

    def set_password(self, workspace_id: str, user_id: str, password_hash: str) -> int:
        """Replace the password, clear any lockout and revoke all sessions. Returns revoked session count."""
        with self._tx() as c:
            cur = c.execute("UPDATE users SET password_hash=?, password_changed_at=?, failed_logins=0, "
                            "locked_until=NULL WHERE id=? AND workspace_id=?",
                            (password_hash, now_iso(), user_id, workspace_id))
            if cur.rowcount == 0:
                raise NotFound("user not found")
            return c.execute("UPDATE sessions SET revoked_at=? WHERE user_id=? AND revoked_at IS NULL",
                             (now_iso(), user_id)).rowcount

    # ------------------------------------------------------------------ MFA (T-049, ADR-0024)
    def mfa_policy(self, workspace_id: str) -> str:
        with self._ro() as c:
            row = c.execute("SELECT require_mfa_for FROM workspaces WHERE id=?", (workspace_id,)).fetchone()
        if row is None:
            raise NotFound("workspace not found")
        return str(row[0])

    def set_mfa_policy(self, workspace_id: str, policy: str) -> str:
        if policy not in MFA_POLICIES:
            raise ValidationFailed(f"require_mfa_for must be one of {', '.join(MFA_POLICIES)}")
        with self._tx() as c:
            row = c.execute("SELECT require_mfa_for FROM workspaces WHERE id=?", (workspace_id,)).fetchone()
            if row is None:
                raise NotFound("workspace not found")
            c.execute("UPDATE workspaces SET require_mfa_for=? WHERE id=?", (policy, workspace_id))
        return str(row[0])

    def mfa_state(self, user_id: str) -> dict | None:
        """The user's MFA row (sealed seed included: internal use only), or None."""
        with self._ro() as c:
            row = c.execute("SELECT * FROM user_mfa WHERE user_id=?", (user_id,)).fetchone()
            if row is None:
                return None
            left = c.execute("SELECT COUNT(*) FROM mfa_recovery_codes WHERE user_id=? AND used_at IS NULL",
                             (user_id,)).fetchone()[0]
        return dict(row) | {"recovery_codes_left": int(left)}

    def mfa_begin_enrollment(self, workspace_id: str, user_id: str, secret_sealed: str) -> None:
        """Store a pending (not yet enabled) seed. Refused while MFA is enabled: reset or disable it first."""
        with self._tx() as c:
            row = c.execute("SELECT enabled_at FROM user_mfa WHERE user_id=?", (user_id,)).fetchone()
            if row is not None and row["enabled_at"] is not None:
                from strataocr.api.security import Conflict

                raise Conflict("MFA is already enabled for this user")
            c.execute("DELETE FROM user_mfa WHERE user_id=?", (user_id,))
            c.execute("INSERT INTO user_mfa(user_id,workspace_id,secret_sealed,created_at) VALUES(?,?,?,?)",
                      (user_id, workspace_id, secret_sealed, now_iso()))

    def mfa_enable(self, user_id: str, step: int, recovery_hashes: list[str]) -> None:
        ts = now_iso()
        with self._tx() as c:
            cur = c.execute("UPDATE user_mfa SET enabled_at=?, last_step=? WHERE user_id=? AND enabled_at IS NULL",
                            (ts, step, user_id))
            if cur.rowcount != 1:
                from strataocr.api.security import Conflict

                raise Conflict("no pending MFA enrollment")
            c.execute("DELETE FROM mfa_recovery_codes WHERE user_id=?", (user_id,))
            c.executemany("INSERT INTO mfa_recovery_codes(user_id,code_hash,created_at) VALUES(?,?,?)",
                          [(user_id, h, ts) for h in recovery_hashes])

    def mfa_replace_recovery_codes(self, user_id: str, recovery_hashes: list[str]) -> None:
        ts = now_iso()
        with self._tx() as c:
            c.execute("DELETE FROM mfa_recovery_codes WHERE user_id=?", (user_id,))
            c.executemany("INSERT INTO mfa_recovery_codes(user_id,code_hash,created_at) VALUES(?,?,?)",
                          [(user_id, h, ts) for h in recovery_hashes])

    def mfa_advance_step(self, user_id: str, step: int) -> bool:
        """Record the TOTP step just used. Atomic compare-and-set: False if this or a later step was already used
        (a concurrent replay of the same code loses)."""
        with self._tx() as c:
            cur = c.execute("UPDATE user_mfa SET last_step=? WHERE user_id=? AND enabled_at IS NOT NULL AND "
                            "(last_step IS NULL OR last_step < ?)", (step, user_id, step))
            return cur.rowcount == 1

    def mfa_use_recovery_code(self, user_id: str, code_hash: str) -> bool:
        with self._tx() as c:
            cur = c.execute("UPDATE mfa_recovery_codes SET used_at=? WHERE user_id=? AND code_hash=? AND "
                            "used_at IS NULL", (now_iso(), user_id, code_hash))
            return cur.rowcount == 1

    def mfa_remove(self, workspace_id: str, user_id: str) -> int:
        """Delete the user's MFA (seed, recovery codes, open challenges) and revoke their sessions. Returns the
        number of revoked sessions."""
        with self._tx() as c:
            if c.execute("SELECT 1 FROM users WHERE id=? AND workspace_id=?",
                         (user_id, workspace_id)).fetchone() is None:
                raise NotFound("user not found")
            c.execute("DELETE FROM user_mfa WHERE user_id=?", (user_id,))
            c.execute("DELETE FROM mfa_recovery_codes WHERE user_id=?", (user_id,))
            c.execute("DELETE FROM mfa_challenges WHERE user_id=?", (user_id,))
            return c.execute("UPDATE sessions SET revoked_at=? WHERE user_id=? AND revoked_at IS NULL",
                             (now_iso(), user_id)).rowcount

    def create_mfa_challenge(self, user: dict, token_hash: str, purpose: str, ttl: timedelta) -> dict:
        if purpose not in ("verify", "enroll"):
            raise ValueError("purpose must be verify or enroll")
        now = datetime.now(UTC)
        cid = uuid.uuid4().hex
        with self._tx() as c:
            # one open challenge per user: a new password step invalidates the previous challenge
            c.execute("DELETE FROM mfa_challenges WHERE user_id=?", (user["id"],))
            c.execute("INSERT INTO mfa_challenges(id,token_hash,user_id,workspace_id,purpose,created_at,expires_at) "
                      "VALUES(?,?,?,?,?,?,?)",
                      (cid, token_hash, user["id"], user["workspace_id"], purpose,
                       now.isoformat(timespec="milliseconds"), (now + ttl).isoformat(timespec="milliseconds")))
        return {"id": cid, "expires_at": (now + ttl).isoformat(timespec="milliseconds"), "purpose": purpose}

    def mfa_challenge(self, token_hash: str, max_attempts: int) -> dict | None:
        """Open challenge for a token, counting this attempt; None when unknown, used, expired or exhausted."""
        with self._tx() as c:
            row = c.execute("SELECT * FROM mfa_challenges WHERE token_hash=?", (token_hash,)).fetchone()
            if row is None or row["used_at"] is not None:
                return None
            if datetime.fromisoformat(row["expires_at"]) <= datetime.now(UTC) or row["attempts"] >= max_attempts:
                c.execute("DELETE FROM mfa_challenges WHERE id=?", (row["id"],))
                return None
            c.execute("UPDATE mfa_challenges SET attempts=attempts+1 WHERE id=?", (row["id"],))
        return dict(row)

    def consume_mfa_challenge(self, challenge_id: str) -> bool:
        with self._tx() as c:
            cur = c.execute("UPDATE mfa_challenges SET used_at=? WHERE id=? AND used_at IS NULL",
                            (now_iso(), challenge_id))
            return cur.rowcount == 1

    def purge_mfa_challenges(self) -> int:
        with self._tx() as c:
            return c.execute("DELETE FROM mfa_challenges WHERE used_at IS NOT NULL OR expires_at<=?",
                             (now_iso(),)).rowcount

    # ------------------------------------------------------------------ annotations (T-035)
    def annotation_path(self, workspace_id: str, annotation_id: str, revision: int) -> Path:
        if not (is_valid_id(workspace_id) and is_valid_id(annotation_id)) or revision < 1:
            raise NotFound("annotation not found")
        return safe_join(self.data_dir / "annotations", f"{workspace_id}/{annotation_id}/{int(revision)}.json")

    def export_path(self, workspace_id: str, export_id: str) -> Path:
        if not (is_valid_id(workspace_id) and is_valid_id(export_id)):
            raise NotFound("export not found")
        return safe_join(self.data_dir / "exports", f"{workspace_id}/{export_id}.tar.gz")

    _ANN_COLS = ("a.id,a.workspace_id,a.document_id,a.page_index,a.status,a.current_revision,a.source_job_id,"
                 "a.created_at,a.updated_at,a.reviewed_by,a.reviewed_at,a.review_comment")

    def _write_revision(self, c: sqlite3.Connection, workspace_id: str, annotation_id: str, revision: int,
                        content: bytes, author_id: str, author_kind: str, comment: str | None, changes: dict) -> None:
        path = self.annotation_path(workspace_id, annotation_id, revision)
        atomic_write_bytes(path, content)
        c.execute("INSERT INTO annotation_revisions VALUES(?,?,?,?,?,?,?,?,?)",
                  (annotation_id, revision, hashlib.sha256(content).hexdigest(), len(content), author_id,
                   author_kind, now_iso(), comment, json.dumps(changes, sort_keys=True)))

    def create_annotation(self, workspace_id: str, document_id: str, page_index: int, content: bytes,
                          author_id: str, author_kind: str, source_job_id: str | None, changes: dict) -> dict:
        self.get_document(workspace_id, document_id)
        aid, ts = uuid.uuid4().hex, now_iso()
        with self._tx() as c:
            if c.execute("SELECT 1 FROM annotations WHERE workspace_id=? AND document_id=? AND page_index=? AND "
                         "deleted_at IS NULL", (workspace_id, document_id, page_index)).fetchone():
                from strataocr.api.security import Conflict

                raise Conflict("this page already has an annotation; edit it instead")
            c.execute("INSERT INTO annotations(id,workspace_id,document_id,page_index,status,current_revision,"
                      "source_job_id,created_at,updated_at) VALUES(?,?,?,?,?,?,?,?,?)",
                      (aid, workspace_id, document_id, page_index, "draft", 1, source_job_id, ts, ts))
            self._write_revision(c, workspace_id, aid, 1, content, author_id, author_kind, "created", changes)
        return self.get_annotation(workspace_id, aid)

    def get_annotation(self, workspace_id: str, annotation_id: str) -> dict:
        if not is_valid_id(annotation_id):
            raise NotFound("annotation not found")
        with self._ro() as c:
            row = c.execute(f"SELECT {self._ANN_COLS},r.author_id,r.author_kind,r.sha256 FROM annotations a "  # noqa: S608
                            "JOIN annotation_revisions r ON r.annotation_id=a.id AND r.revision=a.current_revision "
                            "WHERE a.id=? AND a.workspace_id=? AND a.deleted_at IS NULL",
                            (annotation_id, workspace_id)).fetchone()
        if row is None:
            raise NotFound("annotation not found")
        return dict(row)

    def list_annotations(self, workspace_id: str, limit: int, offset: int, status: str | None = None,
                         document_id: str | None = None) -> tuple[list[dict], int]:
        where, args = ["a.workspace_id=?", "a.deleted_at IS NULL"], [workspace_id]
        if status:
            where.append("a.status=?")
            args.append(status)
        if document_id:
            where.append("a.document_id=?")
            args.append(document_id)
        cond = " AND ".join(where)
        with self._ro() as c:
            rows = c.execute(f"SELECT {self._ANN_COLS},d.original_filename AS filename,r.author_id,r.author_kind "  # noqa: S608
                             "FROM annotations a JOIN documents d ON d.id=a.document_id "
                             "JOIN annotation_revisions r ON r.annotation_id=a.id AND r.revision=a.current_revision "
                             "WHERE " + cond + " ORDER BY a.updated_at DESC LIMIT ? OFFSET ?",
                             (*args, limit, offset)).fetchall()
            total = c.execute("SELECT COUNT(*) FROM annotations a WHERE " + cond, args).fetchone()[0]  # noqa: S608
        return [dict(r) for r in rows], int(total)

    def read_annotation(self, workspace_id: str, annotation_id: str, revision: int | None = None) -> bytes:
        """Content of a revision, verified against the SHA-256 recorded at write time (tamper/corruption check)."""
        ann = self.get_annotation(workspace_id, annotation_id)
        rev = ann["current_revision"] if revision is None else revision
        with self._ro() as c:
            row = c.execute("SELECT sha256 FROM annotation_revisions WHERE annotation_id=? AND revision=?",
                            (annotation_id, rev)).fetchone()
        if row is None:
            raise NotFound("revision not found")
        data = self.annotation_path(workspace_id, annotation_id, rev).read_bytes()
        if hashlib.sha256(data).hexdigest() != row["sha256"]:
            from strataocr.core.errors import IntegrityError

            raise IntegrityError("annotation content does not match its recorded checksum")
        return data

    def list_revisions(self, workspace_id: str, annotation_id: str) -> list[dict]:
        self.get_annotation(workspace_id, annotation_id)
        with self._ro() as c:
            rows = c.execute("SELECT revision,sha256,bytes,author_id,author_kind,created_at,comment,changes "
                             "FROM annotation_revisions WHERE annotation_id=? ORDER BY revision DESC",
                             (annotation_id,)).fetchall()
        return [dict(r) | {"changes": json.loads(r["changes"])} for r in rows]

    def add_revision(self, workspace_id: str, annotation_id: str, base_revision: int, content: bytes,
                     author_id: str, author_kind: str, comment: str | None, changes: dict) -> dict:
        """Optimistic concurrency: ``base_revision`` must be the current revision (else 409). Any edit returns
        the annotation to ``draft`` and clears a previous review."""
        from strataocr.api.security import Conflict

        with self._tx() as c:
            row = c.execute("SELECT current_revision FROM annotations WHERE id=? AND workspace_id=? AND "
                            "deleted_at IS NULL", (annotation_id, workspace_id)).fetchone()
            if row is None:
                raise NotFound("annotation not found")
            if row[0] != base_revision:
                raise Conflict(f"annotation changed since revision {base_revision} (now {row[0]}); reload and retry")
            rev = row[0] + 1
            self._write_revision(c, workspace_id, annotation_id, rev, content, author_id, author_kind, comment, changes)
            c.execute("UPDATE annotations SET current_revision=?, status='draft', updated_at=?, reviewed_by=NULL, "
                      "reviewed_at=NULL, review_comment=NULL WHERE id=?", (rev, now_iso(), annotation_id))
        return self.get_annotation(workspace_id, annotation_id)

    def set_annotation_status(self, workspace_id: str, annotation_id: str, *, expect: tuple[str, ...],
                              status: str, revision: int, reviewer: str | None = None,
                              comment: str | None = None) -> dict:
        from strataocr.api.security import Conflict

        with self._tx() as c:
            row = c.execute("SELECT status,current_revision FROM annotations WHERE id=? AND workspace_id=? AND "
                            "deleted_at IS NULL", (annotation_id, workspace_id)).fetchone()
            if row is None:
                raise NotFound("annotation not found")
            if row["current_revision"] != revision:
                raise Conflict(f"annotation is at revision {row['current_revision']}, not {revision}; reload")
            if row["status"] not in expect:
                raise Conflict(f"annotation is {row['status']}; expected {' or '.join(expect)}")
            c.execute("UPDATE annotations SET status=?, updated_at=?, reviewed_by=?, reviewed_at=?, review_comment=? "
                      "WHERE id=?", (status, now_iso(), reviewer, now_iso() if reviewer else None, comment,
                                     annotation_id))
        return self.get_annotation(workspace_id, annotation_id)

    def delete_annotations_of_document(self, c: sqlite3.Connection, workspace_id: str, document_id: str) -> list[str]:
        ids = [r[0] for r in c.execute("SELECT id FROM annotations WHERE workspace_id=? AND document_id=? AND "
                                       "deleted_at IS NULL", (workspace_id, document_id))]
        c.execute("UPDATE annotations SET deleted_at=? WHERE workspace_id=? AND document_id=? AND deleted_at IS NULL",
                  (now_iso(), workspace_id, document_id))
        return ids

    # ------------------------------------------------------------------ annotation exports (T-035)
    def create_export(self, workspace_id: str, dataset_id: str, version: str, split: str, created_by: str,
                      annotation_ids: list[list], documents: list[str]) -> dict:
        eid = uuid.uuid4().hex
        with self._tx() as c:
            c.execute("INSERT INTO annotation_exports(id,workspace_id,status,dataset_id,dataset_version,split,"
                      "created_by,created_at,documents,annotation_ids) VALUES(?,?,?,?,?,?,?,?,?,?)",
                      (eid, workspace_id, "queued", dataset_id, version, split, created_by, now_iso(),
                       json.dumps(sorted(documents)), json.dumps(annotation_ids)))
        return self.get_export(workspace_id, eid)

    def get_export(self, workspace_id: str, export_id: str) -> dict:
        if not is_valid_id(export_id):
            raise NotFound("export not found")
        with self._ro() as c:
            row = c.execute("SELECT * FROM annotation_exports WHERE id=? AND workspace_id=?",
                            (export_id, workspace_id)).fetchone()
        if row is None:
            raise NotFound("export not found")
        d = dict(row)
        for k in ("documents", "annotation_ids", "validation"):
            d[k] = json.loads(d[k]) if d.get(k) else None
        return d

    def list_exports(self, workspace_id: str) -> list[dict]:
        with self._ro() as c:
            ids = [r[0] for r in c.execute("SELECT id FROM annotation_exports WHERE workspace_id=? "
                                           "ORDER BY created_at DESC LIMIT 200", (workspace_id,))]
        return [self.get_export(workspace_id, i) for i in ids]

    def finish_export(self, workspace_id: str, export_id: str, *, status: str, error: str | None = None,
                      pages: int | None = None, sha256: str | None = None, size: int | None = None,
                      validation: dict | None = None) -> bool:
        """False if the export was deleted meanwhile (e.g. one of its documents was deleted): caller cleans up."""
        with self._tx() as c:
            return c.execute("UPDATE annotation_exports SET status=?, finished_at=?, error=?, pages=?, "
                             "archive_sha256=?, archive_bytes=?, validation=? WHERE id=? AND workspace_id=? AND "
                             "status='running'",
                             (status, now_iso(), error, pages, sha256, size,
                              json.dumps(validation) if validation else None, export_id, workspace_id)).rowcount == 1

    def mark_export_running(self, workspace_id: str, export_id: str) -> bool:
        with self._tx() as c:
            return c.execute("UPDATE annotation_exports SET status='running' WHERE id=? AND workspace_id=? AND "
                             "status='queued'", (export_id, workspace_id)).rowcount == 1

    def delete_export(self, workspace_id: str, export_id: str) -> None:
        self.get_export(workspace_id, export_id)
        with self._tx() as c:
            c.execute("UPDATE annotation_exports SET status='deleted', archive_sha256=NULL WHERE id=? AND "
                      "workspace_id=?", (export_id, workspace_id))
        self.export_path(workspace_id, export_id).unlink(missing_ok=True)

    def interrupt_stale_exports(self) -> int:
        with self._tx() as c:
            return c.execute("UPDATE annotation_exports SET status='failed', error='server restarted', finished_at=? "
                             "WHERE status IN ('queued','running')", (now_iso(),)).rowcount

    # ------------------------------------------------------------------ sessions (T-025)
    def create_session(self, user: dict, token_hash: str, csrf_token: str, max_age: timedelta) -> dict:
        sid, now = uuid.uuid4().hex, datetime.now(UTC)
        exp = (now + max_age).isoformat(timespec="milliseconds")
        with self._tx() as c:
            c.execute("INSERT INTO sessions(id,token_hash,csrf_token,user_id,workspace_id,created_at,last_seen_at,"
                      "expires_at) VALUES(?,?,?,?,?,?,?,?)",
                      (sid, token_hash, csrf_token, user["id"], user["workspace_id"],
                       now.isoformat(timespec="milliseconds"), now.isoformat(timespec="milliseconds"), exp))
        return {"id": sid, "expires_at": exp}

    def session_for_token(self, token_hash: str, idle: timedelta) -> dict | None:
        """Active session + user for a cookie token, or None (unknown, revoked, expired, idle, user disabled)."""
        with self._ro() as c:
            row = c.execute(
                "SELECT s.id AS session_id,s.csrf_token,s.last_seen_at,s.expires_at,s.revoked_at,s.created_at,"
                "u.id AS user_id,u.workspace_id,u.username,u.display_name,u.role,u.disabled_at "
                "FROM sessions s JOIN users u ON u.id=s.user_id WHERE s.token_hash=?", (token_hash,)).fetchone()
        if row is None or row["revoked_at"] is not None or row["disabled_at"] is not None:
            return None
        now = datetime.now(UTC)
        if now >= datetime.fromisoformat(row["expires_at"]) or now - datetime.fromisoformat(row["last_seen_at"]) > idle:
            return None
        out = dict(row)
        if now - datetime.fromisoformat(row["last_seen_at"]) > timedelta(seconds=60):  # throttled sliding idle
            with self._tx() as c:
                c.execute("UPDATE sessions SET last_seen_at=? WHERE id=?",
                          (now.isoformat(timespec="milliseconds"), row["session_id"]))
        return out

    def revoke_session(self, session_id: str) -> None:
        with self._tx() as c:
            c.execute("UPDATE sessions SET revoked_at=? WHERE id=? AND revoked_at IS NULL", (now_iso(), session_id))

    def revoke_session_by_token(self, token_hash: str) -> None:
        with self._tx() as c:
            c.execute("UPDATE sessions SET revoked_at=? WHERE token_hash=? AND revoked_at IS NULL",
                      (now_iso(), token_hash))

    def purge_sessions(self, idle: timedelta) -> int:
        """Delete revoked, expired and idle sessions (they can never authenticate again)."""
        now = datetime.now(UTC)
        with self._tx() as c:
            return c.execute("DELETE FROM sessions WHERE revoked_at IS NOT NULL OR expires_at<=? OR last_seen_at<?",
                             (now.isoformat(timespec="milliseconds"),
                              (now - idle).isoformat(timespec="milliseconds"))).rowcount

    # ------------------------------------------------------------------ paths (generated ids only)
    def upload_path(self, workspace_id: str, document_id: str) -> Path:
        if not (is_valid_id(workspace_id) and is_valid_id(document_id)):
            raise NotFound("document not found")
        return safe_join(self.uploads, f"{workspace_id}/{document_id}")

    def result_path(self, workspace_id: str, job_id: str) -> Path:
        if not (is_valid_id(workspace_id) and is_valid_id(job_id)):
            raise NotFound("job not found")
        return safe_join(self.results, f"{workspace_id}/{job_id}.json")

    def page_cache_dir(self, workspace_id: str, document_id: str) -> Path:
        if not (is_valid_id(workspace_id) and is_valid_id(document_id)):
            raise NotFound("document not found")
        return safe_join(self.page_cache, f"{workspace_id}/{document_id}")

    def page_cache_path(self, workspace_id: str, document_id: str, page_index: int, variant: str) -> Path:
        """``<cache>/<ws>/<doc>/<page>-<variant>.png``; ``variant`` is a server-computed hex digest."""
        if not (isinstance(page_index, int) and 0 <= page_index < 1_000_000 and _HEX_RE.match(variant or "")):
            raise NotFound("page not found")
        self.page_cache_dir(workspace_id, document_id)  # validates the ids
        return safe_join(self.page_cache, f"{workspace_id}/{document_id}/{page_index}-{variant}.png")

    def enforce_page_cache_limit(self, max_bytes: int) -> int:
        """Evict least-recently-written cached page PNGs until the cache is <= max_bytes. Returns files removed."""
        if not self.page_cache.is_dir():
            return 0
        files = [(p.stat().st_mtime, p.stat().st_size, p) for p in self.page_cache.rglob("*.png") if p.is_file()]
        total = sum(sz for _, sz, _ in files)
        removed = 0
        for _, sz, path in sorted(files):
            if total <= max_bytes:
                break
            path.unlink(missing_ok=True)
            total -= sz
            removed += 1
        return removed

    def drop_page_cache(self, workspace_id: str, document_id: str) -> None:
        shutil.rmtree(self.page_cache_dir(workspace_id, document_id), ignore_errors=True)

    # ------------------------------------------------------------------ documents
    _DOC_COLS = ("d.id,d.workspace_id,d.original_filename,d.mime,d.bytes,d.sha256,d.pages,d.created_at,"
                 "(SELECT j.status FROM jobs j WHERE j.document_id=d.id AND j.workspace_id=d.workspace_id "
                 "ORDER BY j.created_at DESC, j.rowid DESC LIMIT 1) AS latest_job_status")

    def create_document(self, workspace_id: str, filename: str | None, mime: str, data: bytes,
                        pages: int | None) -> dict:
        doc_id = uuid.uuid4().hex
        path = self.upload_path(workspace_id, doc_id)
        atomic_write_bytes(path, data)
        try:
            with self._tx() as c:
                c.execute("INSERT INTO documents(id,workspace_id,original_filename,mime,bytes,sha256,pages,created_at)"
                          " VALUES(?,?,?,?,?,?,?,?)", (doc_id, workspace_id, safe_basename(filename), mime, len(data),
                                                      hashlib.sha256(data).hexdigest(), pages, now_iso()))
        except BaseException:
            path.unlink(missing_ok=True)
            raise
        return self.get_document(workspace_id, doc_id)

    def get_document(self, workspace_id: str, document_id: str) -> dict:
        if not is_valid_id(document_id):
            raise NotFound("document not found")
        with self._ro() as c:
            row = c.execute(f"SELECT {self._DOC_COLS} FROM documents d WHERE d.id=? AND d.workspace_id=? "  # noqa: S608 - constant SQL fragments; values are bound
                            "AND d.deleted_at IS NULL", (document_id, workspace_id)).fetchone()
        if row is None:
            raise NotFound("document not found")
        return dict(row)

    def list_documents(self, workspace_id: str, limit: int, offset: int, status: str | None) -> tuple[list[dict], int]:
        base = (f"SELECT * FROM (SELECT {self._DOC_COLS} FROM documents d WHERE d.workspace_id=? "  # noqa: S608 - constant SQL fragments; values are bound
                "AND d.deleted_at IS NULL)")
        args: list = [workspace_id]
        if status:
            base += " WHERE COALESCE(latest_job_status,'uploaded')=?"
            args.append(status)
        with self._ro() as c:
            total = c.execute(f"SELECT COUNT(*) AS n FROM ({base})", args).fetchone()["n"]  # noqa: S608 - constant SQL fragments; values are bound
            rows = c.execute(base + " ORDER BY created_at DESC, id LIMIT ? OFFSET ?", [*args, limit, offset]).fetchall()
        return [dict(r) for r in rows], total

    def set_document_pages(self, workspace_id: str, document_id: str, pages: int) -> None:
        with self._tx() as c:
            c.execute("UPDATE documents SET pages=? WHERE id=? AND workspace_id=?", (pages, document_id, workspace_id))

    def read_document_bytes(self, workspace_id: str, document_id: str) -> bytes:
        self.get_document(workspace_id, document_id)
        return self.upload_path(workspace_id, document_id).read_bytes()

    def delete_document(self, workspace_id: str, document_id: str) -> list[str]:
        """Soft-delete metadata, remove the upload and all result files. Returns affected job ids."""
        self.get_document(workspace_id, document_id)
        with self._tx() as c:
            c.execute("UPDATE documents SET deleted_at=? WHERE id=? AND workspace_id=?",
                      (now_iso(), document_id, workspace_id))
            jobs = [dict(r) for r in c.execute("SELECT id,status FROM jobs WHERE document_id=? AND workspace_id=?",
                                               (document_id, workspace_id))]
            ts = now_iso()
            c.execute("UPDATE jobs SET status='cancelled', error_code='cancelled', error_message='document deleted', "
                      "finished_at=? WHERE document_id=? AND workspace_id=? AND status='queued'",
                      (ts, document_id, workspace_id))
            c.execute("UPDATE jobs SET result_path=NULL WHERE document_id=? AND workspace_id=?",
                      (document_id, workspace_id))
            ann_ids = self.delete_annotations_of_document(c, workspace_id, document_id)
            exports = [r[0] for r in c.execute("SELECT e.id FROM annotation_exports e, json_each(e.documents) j "
                                               "WHERE e.workspace_id=? AND j.value=? AND e.status!='deleted'",
                                               (workspace_id, document_id))]
            if exports:  # an export that contains this document must not outlive it
                c.execute(f"UPDATE annotation_exports SET status='deleted', archive_sha256=NULL "  # noqa: S608
                          f"WHERE id IN ({','.join('?' * len(exports))})", exports)
        for aid in ann_ids:
            shutil.rmtree(safe_join(self.data_dir / "annotations", f"{workspace_id}/{aid}"), ignore_errors=True)
        for eid in exports:
            self.export_path(workspace_id, eid).unlink(missing_ok=True)
        self.upload_path(workspace_id, document_id).unlink(missing_ok=True)
        self.drop_page_cache(workspace_id, document_id)
        for j in jobs:
            self.result_path(workspace_id, j["id"]).unlink(missing_ok=True)
        return [j["id"] for j in jobs]

    def job_status_counts(self) -> dict[str, int]:
        """Instance-wide job counts by status (for admin metrics; no per-workspace data exposed)."""
        with self._ro() as c:
            return {r[0]: r[1] for r in c.execute("SELECT status, COUNT(*) FROM jobs GROUP BY status")}

    def expired_documents(self, older_than_days: int) -> list[tuple[str, str]]:
        cutoff = (datetime.now(UTC) - timedelta(days=older_than_days)).isoformat(timespec="milliseconds")
        with self._ro() as c:
            return [(r["workspace_id"], r["id"]) for r in c.execute(
                "SELECT workspace_id,id FROM documents WHERE deleted_at IS NULL AND created_at < ?", (cutoff,))]

    # ------------------------------------------------------------------ jobs
    def create_job(self, workspace_id: str, document_id: str, idempotency_key: str | None,
                   request_id: str | None, profile: str = "balanced") -> tuple[dict, bool]:
        """Insert a queued job. Returns ``(job, created)``; ``created`` is False on idempotent replay."""
        with self._tx() as c:
            if idempotency_key is not None:
                row = c.execute("SELECT * FROM jobs WHERE workspace_id=? AND idempotency_key=?",
                                (workspace_id, idempotency_key)).fetchone()
                if row is not None:
                    return dict(row), False
            doc = c.execute("SELECT 1 FROM documents WHERE id=? AND workspace_id=? AND deleted_at IS NULL",
                            (document_id, workspace_id)).fetchone()
            if doc is None:
                raise NotFound("document not found")
            jid = uuid.uuid4().hex
            c.execute("INSERT INTO jobs(id,workspace_id,document_id,status,idempotency_key,request_id,created_at,"
                      "profile) "
                      "VALUES(?,?,?,?,?,?,?,?)", (jid, workspace_id, document_id, "queued", idempotency_key,
                                                   request_id, now_iso(), profile))
        return self.get_job(workspace_id, jid), True

    def discard_job(self, workspace_id: str, job_id: str) -> None:
        """Remove a job row that could not be enqueued (so an idempotent retry can succeed later)."""
        with self._tx() as c:
            c.execute("DELETE FROM jobs WHERE id=? AND workspace_id=? AND status='queued'", (job_id, workspace_id))

    def get_job(self, workspace_id: str, job_id: str) -> dict:
        if not is_valid_id(job_id):
            raise NotFound("job not found")
        with self._ro() as c:
            row = c.execute("SELECT j.* FROM jobs j JOIN documents d "
                            "ON d.id=j.document_id AND d.workspace_id=j.workspace_id"
                            " WHERE j.id=? AND j.workspace_id=? AND d.deleted_at IS NULL",
                            (job_id, workspace_id)).fetchone()
        if row is None:
            raise NotFound("job not found")
        return dict(row)

    def list_jobs(self, workspace_id: str, limit: int, offset: int, status: str | None,
                  document_id: str | None) -> tuple[list[dict], int]:
        where = "j.workspace_id=? AND d.deleted_at IS NULL"
        args: list = [workspace_id]
        if status:
            where += " AND j.status=?"
            args.append(status)
        if document_id:
            where += " AND j.document_id=?"
            args.append(document_id)
        base = f"FROM jobs j JOIN documents d ON d.id=j.document_id AND d.workspace_id=j.workspace_id WHERE {where}"
        with self._ro() as c:
            total = c.execute(f"SELECT COUNT(*) AS n {base}", args).fetchone()["n"]
            rows = c.execute(f"SELECT j.* {base} ORDER BY j.created_at DESC, j.rowid DESC LIMIT ? OFFSET ?",
                             [*args, limit, offset]).fetchall()
        return [dict(r) for r in rows], total

    def requeue_job(self, workspace_id: str, job_id: str, max_attempts: int) -> dict:
        """Put a failed, cancelled or partial job back in the queue (REQ-BAT-001). Returns the previous row, so a
        caller that cannot enqueue can restore it. The whole document is processed again with the job's profile;
        a previous partial result stays on disk until the new attempt replaces it, but is no longer served."""
        from strataocr.api.security import Conflict

        with self._tx() as c:
            row = c.execute("SELECT * FROM jobs WHERE id=? AND workspace_id=?", (job_id, workspace_id)).fetchone()
            if row is None:
                raise NotFound("job not found")
            if row["status"] not in RETRYABLE:
                raise Conflict(f"only {', '.join(RETRYABLE)} jobs can be retried (status is {row['status']})")
            if row["attempts"] >= max_attempts:
                raise Conflict(f"job already ran {row['attempts']} times (limit {max_attempts})")
            c.execute("UPDATE jobs SET status='queued', attempts=attempts+1, error_code=NULL, error_message=NULL, "
                      "result_path=NULL, started_at=NULL, finished_at=NULL WHERE id=? AND workspace_id=?",
                      (job_id, workspace_id))
        return dict(row)

    def restore_job(self, previous: dict) -> None:
        """Undo :meth:`requeue_job` when the job could not be enqueued (queue full)."""
        with self._tx() as c:
            c.execute("UPDATE jobs SET status=?, attempts=?, error_code=?, error_message=?, result_path=?, "
                      "started_at=?, finished_at=? WHERE id=? AND workspace_id=? AND status='queued'",
                      (previous["status"], previous["attempts"], previous["error_code"], previous["error_message"],
                       previous["result_path"], previous["started_at"], previous["finished_at"], previous["id"],
                       previous["workspace_id"]))

    def mark_running(self, workspace_id: str, job_id: str) -> bool:
        with self._tx() as c:
            cur = c.execute("UPDATE jobs SET status='running', started_at=? WHERE id=? AND workspace_id=? "
                            "AND status='queued'", (now_iso(), job_id, workspace_id))
            return cur.rowcount == 1

    def finish_job(self, workspace_id: str, job_id: str, status: str, *, error_code: str | None = None,
                   error_message: str | None = None, result_path: str | None = None,
                   only_from: tuple[str, ...] = ("queued", "running")) -> bool:
        assert status in TERMINAL
        marks = ",".join("?" * len(only_from))
        with self._tx() as c:
            cur = c.execute(f"UPDATE jobs SET status=?, error_code=?, error_message=?, result_path=?, finished_at=? "  # noqa: S608 - constant SQL fragments; values are bound
                            f"WHERE id=? AND workspace_id=? AND status IN ({marks})",
                            (status, error_code, error_message, result_path, now_iso(), job_id, workspace_id,
                             *only_from))
            return cur.rowcount == 1

    def write_result(self, workspace_id: str, job_id: str, payload: dict) -> str:
        path = self.result_path(workspace_id, job_id)
        atomic_write_json(path, payload)
        return f"results/{workspace_id}/{job_id}.json"  # relative to data_dir; never a client value

    def read_result(self, workspace_id: str, job: dict) -> dict:
        path = self.result_path(workspace_id, job["id"])
        if not path.is_file():
            raise NotFound("result not found")
        return json.loads(path.read_text(encoding="utf-8"))

    def latest_succeeded_job(self, workspace_id: str, document_id: str) -> dict | None:
        with self._ro() as c:
            row = c.execute("SELECT * FROM jobs WHERE workspace_id=? AND document_id=? "
                            "AND status IN ('succeeded','partial') "
                            "AND result_path IS NOT NULL ORDER BY finished_at DESC, rowid DESC LIMIT 1",
                            (workspace_id, document_id)).fetchone()
        return dict(row) if row else None

    def interrupt_stale_jobs(self) -> int:
        """Jobs left queued/running by a previous process can never finish: fail them as ``interrupted``."""
        with self._tx() as c:
            cur = c.execute("UPDATE jobs SET status='failed', error_code='interrupted', "
                            "error_message='server restarted before the job finished', finished_at=? "
                            "WHERE status IN ('queued','running')", (now_iso(),))
            return cur.rowcount
