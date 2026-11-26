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
JOB_STATUSES = ("queued", "running", "succeeded", "failed", "cancelled")
TERMINAL = ("succeeded", "failed", "cancelled")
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
                c.execute("INSERT INTO workspaces VALUES(?,?,?)", (uuid.uuid4().hex, name, now_iso()))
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
              request_id: str | None, detail: dict | None = None) -> None:
        with self._tx() as c:
            c.execute("INSERT INTO audit_events(ts,workspace_id,key_id,action,target,request_id,detail) "
                      "VALUES(?,?,?,?,?,?,?)", (now_iso(), workspace_id, key_id, action, target, request_id,
                                                json.dumps(detail or {}, sort_keys=True)))

    def list_audit(self, workspace_id: str, limit: int, offset: int) -> list[dict]:
        with self._ro() as c:
            rows = c.execute("SELECT id,ts,key_id,action,target,request_id,detail FROM audit_events "
                             "WHERE workspace_id=? ORDER BY id DESC LIMIT ? OFFSET ?",
                             (workspace_id, limit, offset)).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["detail"] = json.loads(d["detail"] or "{}")
            out.append(d)
        return out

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
                   request_id: str | None) -> tuple[dict, bool]:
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
            c.execute("INSERT INTO jobs(id,workspace_id,document_id,status,idempotency_key,request_id,created_at) "
                      "VALUES(?,?,?,?,?,?,?)", (jid, workspace_id, document_id, "queued", idempotency_key,
                                                 request_id, now_iso()))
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
            row = c.execute("SELECT * FROM jobs WHERE workspace_id=? AND document_id=? AND status='succeeded' "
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
