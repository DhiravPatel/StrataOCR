"""Local model registry (SQLite index over verified artifact directories).

Lifecycle: experimental -> candidate -> stable (-> archived). Nothing is promoted automatically.
- register: artifact checksum + provenance must verify; status = experimental.
- candidate: requires a held-out (test split) evaluation report and a model card.
- stable: candidate requirements + not a smoke test + not research-only + clean git commit +
  explicit confirmation. Previous stable of the family becomes archived; rollback restores it.
Every transition is written to the audit table.
"""

from __future__ import annotations

import builtins
import json
import os
import sqlite3
import time
from contextlib import closing
from pathlib import Path

from strataocr.core.errors import NotFound, ProvenanceError, ValidationFailed
from strataocr.registry.checkpoint import load_artifact

STATUSES = ("experimental", "candidate", "stable", "archived")

SCHEMA = """
CREATE TABLE IF NOT EXISTS model_versions (
  family TEXT NOT NULL,
  version TEXT NOT NULL,
  task TEXT NOT NULL,
  status TEXT NOT NULL,
  artifact_dir TEXT NOT NULL,
  checkpoint_sha256 TEXT NOT NULL,
  provenance_json TEXT NOT NULL,
  registered_at REAL NOT NULL,
  updated_at REAL NOT NULL,
  PRIMARY KEY (family, version)
);
CREATE TABLE IF NOT EXISTS active_models (
  family TEXT PRIMARY KEY,
  version TEXT NOT NULL,
  updated_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS registry_audit (
  ts REAL NOT NULL,
  family TEXT NOT NULL,
  version TEXT,
  action TEXT NOT NULL,
  actor TEXT NOT NULL,
  detail TEXT
);
"""


class ModelRegistry:
    def __init__(self, root: str | Path = "artifacts", read_only: bool | None = None):
        self.root = Path(root)
        # A deployment bundle mounted read-only (``strataocr models bundle``; compose mounts it ``:ro``): serve from it
        # without ever writing. Mutating calls then fail with SQLite's "readonly database" error. ``read_only=None``
        # detects it from the directory permissions; ``True`` forces it (bundle verification must not touch the file).
        exists = (self.root / "registry.sqlite").is_file()
        if read_only and not exists:
            raise NotFound(f"no registry at {self.root / 'registry.sqlite'}")
        self.read_only = bool(read_only) if read_only is not None else exists and not os.access(self.root, os.W_OK)
        if not self.read_only:
            self.root.mkdir(parents=True, exist_ok=True)
        self.db = self.root / "registry.sqlite"
        if not self.read_only:
            with closing(self._conn()) as c, c:
                c.executescript(SCHEMA)

    def _conn(self) -> sqlite3.Connection:
        if self.read_only:
            # immutable=1 only on a truly read-only directory (no -shm can be created there); otherwise plain
            # mode=ro, which still sees transactions committed to a WAL file.
            flags = "mode=ro" if os.access(self.root, os.W_OK) else "mode=ro&immutable=1"
            conn = sqlite3.connect(f"file:{self.db.resolve()}?{flags}", uri=True, timeout=30)
        else:
            conn = sqlite3.connect(self.db, timeout=30)
            conn.execute("PRAGMA journal_mode=WAL")
        conn.row_factory = sqlite3.Row
        return conn

    def resolve_dir(self, artifact_dir: str) -> str:
        """Registry rows may hold paths relative to the registry root (relocatable bundles) or absolute paths."""
        p = Path(artifact_dir)
        return str(p if p.is_absolute() else (self.root / p).resolve())

    def _audit(self, c: sqlite3.Connection, family: str, version: str | None, action: str, actor: str, detail=None):
        c.execute(
            "INSERT INTO registry_audit VALUES(?,?,?,?,?,?)",
            (time.time(), family, version, action, actor, json.dumps(detail or {})),
        )

    def register(self, artifact_dir: str | Path, actor: str = "cli") -> dict:
        artifact_dir = Path(artifact_dir).resolve()
        _, _, prov = load_artifact(artifact_dir)  # verifies checksum + provenance
        now = time.time()
        with closing(self._conn()) as c, c:
            existing = c.execute(
                "SELECT checksum FROM (SELECT checkpoint_sha256 AS checksum FROM model_versions "
                "WHERE family=? AND version=?)",
                (prov.model_family, prov.model_version),
            ).fetchone()
            if existing and existing["checksum"] != prov.checkpoint_sha256:
                raise ProvenanceError("a different artifact is already registered under this family/version")
            c.execute(
                "INSERT OR IGNORE INTO model_versions VALUES(?,?,?,?,?,?,?,?,?)",
                (
                    prov.model_family,
                    prov.model_version,
                    prov.task,
                    "experimental",
                    str(artifact_dir),
                    prov.checkpoint_sha256,
                    prov.model_dump_json(),
                    now,
                    now,
                ),
            )
            self._audit(c, prov.model_family, prov.model_version, "register", actor)
        return self.get(prov.model_family, prov.model_version)

    def list(self, family: str | None = None) -> builtins.list[dict]:
        q = (
            "SELECT family,version,task,status,artifact_dir,checkpoint_sha256,registered_at,updated_at "
            "FROM model_versions"
        )
        args: tuple = ()
        if family:
            q += " WHERE family=?"
            args = (family,)
        with closing(self._conn()) as c:
            rows = [dict(r) for r in c.execute(q + " ORDER BY registered_at DESC", args)]
            active = {r["family"]: r["version"] for r in c.execute("SELECT family,version FROM active_models")}
        for r in rows:
            r["active"] = active.get(r["family"]) == r["version"]
            r["artifact_dir"] = self.resolve_dir(r["artifact_dir"])
        return rows

    def get(self, family: str, version: str) -> dict:
        with closing(self._conn()) as c:
            row = c.execute("SELECT * FROM model_versions WHERE family=? AND version=?", (family, version)).fetchone()
        if row is None:
            raise NotFound(f"model {family}@{version} not registered")
        d = dict(row)
        d["provenance"] = json.loads(d.pop("provenance_json"))
        d["artifact_dir"] = self.resolve_dir(d["artifact_dir"])
        return d

    def find_version(self, version: str) -> dict:
        with closing(self._conn()) as c:
            rows = c.execute("SELECT family FROM model_versions WHERE version=?", (version,)).fetchall()
        if not rows:
            raise NotFound(f"model version {version} not registered")
        if len(rows) > 1:
            raise ValidationFailed(f"version {version} is ambiguous across families; specify the family")
        return self.get(rows[0]["family"], version)

    def _check_candidate(self, entry: dict) -> builtins.list[str]:
        problems = []
        art = Path(entry["artifact_dir"])
        try:
            load_artifact(art)
        except Exception as exc:
            problems.append(f"artifact verification failed: {exc}")
        evals = list((art / "evaluations").glob("*.json")) if (art / "evaluations").is_dir() else []
        held_out = [e for e in evals if json.loads(e.read_text()).get("split") == "test"]
        if not held_out:
            problems.append("no held-out (test split) evaluation report; run `strataocr evaluate`")
        if not (art / "model_card.md").is_file():
            problems.append("no model_card.md; run `strataocr models card`")
        return problems

    def promote(self, family: str, version: str, to: str, *, actor: str = "cli", confirm: bool = False) -> dict:
        if to not in ("candidate", "stable"):
            raise ValidationFailed("can only promote to candidate or stable")
        entry = self.get(family, version)
        prov = entry["provenance"]
        problems = self._check_candidate(entry)
        if to == "stable":
            if entry["status"] != "candidate":
                problems.append("only candidate models can become stable")
            if prov.get("smoke_test"):
                problems.append("smoke-test models can never be stable")
            if prov.get("research_only"):
                problems.append("research-only models cannot be stable releases")
            commit = prov.get("git_commit", "unknown")
            if commit == "unknown" or commit.endswith("-dirty"):
                problems.append("stable models require a clean, known git commit")
            if not confirm:
                problems.append("stable promotion requires explicit confirmation")
        if problems:
            raise ValidationFailed("promotion rejected: " + "; ".join(problems), details={"problems": problems})
        now = time.time()
        with closing(self._conn()) as c, c:
            if to == "stable":
                prev = c.execute(
                    "SELECT version FROM model_versions WHERE family=? AND status='stable'", (family,)
                ).fetchall()
                for p in prev:
                    c.execute(
                        "UPDATE model_versions SET status='archived', updated_at=? WHERE family=? AND version=?",
                        (now, family, p["version"]),
                    )
                c.execute(
                    "INSERT INTO active_models VALUES(?,?,?) ON CONFLICT(family) DO UPDATE SET version=?, updated_at=?",
                    (family, version, now, version, now),
                )
            c.execute(
                "UPDATE model_versions SET status=?, updated_at=? WHERE family=? AND version=?",
                (to, now, family, version),
            )
            self._audit(c, family, version, f"promote:{to}", actor)
        return self.get(family, version)

    def rollback(self, family: str, *, actor: str = "cli") -> dict:
        """Re-activate the most recently archived stable version of a family."""
        with closing(self._conn()) as c, c:
            cur = c.execute(
                "SELECT version FROM model_versions WHERE family=? AND status='stable'", (family,)
            ).fetchone()
            prev = c.execute(
                "SELECT version FROM model_versions WHERE family=? AND status='archived' "
                "ORDER BY updated_at DESC LIMIT 1",
                (family,),
            ).fetchone()
            if prev is None:
                raise ValidationFailed("no archived stable version to roll back to")
            now = time.time()
            if cur:
                c.execute(
                    "UPDATE model_versions SET status='candidate', updated_at=? WHERE family=? AND version=?",
                    (now, family, cur["version"]),
                )
            c.execute(
                "UPDATE model_versions SET status='stable', updated_at=? WHERE family=? AND version=?",
                (now, family, prev["version"]),
            )
            c.execute(
                "INSERT INTO active_models VALUES(?,?,?) ON CONFLICT(family) DO UPDATE SET version=?, updated_at=?",
                (family, prev["version"], now, prev["version"], now),
            )
            self._audit(c, family, prev["version"], "rollback", actor, {"from": cur["version"] if cur else None})
        return self.get(family, prev["version"])

    def activate(self, family: str, version: str, *, actor: str = "cli") -> dict:
        """Select the version used for inference. Non-stable versions are allowed for development, and every
        inference result reports the model status so experimental output is never mistaken for a release."""
        entry = self.get(family, version)
        now = time.time()
        with closing(self._conn()) as c, c:
            c.execute(
                "INSERT INTO active_models VALUES(?,?,?) ON CONFLICT(family) DO UPDATE SET version=?, updated_at=?",
                (family, version, now, version, now),
            )
            self._audit(c, family, version, "activate", actor, {"status": entry["status"]})
        return entry

    def deactivate(self, family: str, *, actor: str = "cli") -> str:
        """Stop using a family for inference (e.g. switch an optional model off). The version stays registered."""
        with closing(self._conn()) as c, c:
            row = c.execute("SELECT version FROM active_models WHERE family=?", (family,)).fetchone()
            if row is None:
                raise ValidationFailed(f"no active {family} model")
            c.execute("DELETE FROM active_models WHERE family=?", (family,))
            self._audit(c, family, row["version"], "deactivate", actor)
        return row["version"]

    def active(self, family: str) -> dict | None:
        with closing(self._conn()) as c:
            row = c.execute("SELECT version FROM active_models WHERE family=?", (family,)).fetchone()
        return self.get(family, row["version"]) if row else None

    def audit_log(self, family: str | None = None) -> builtins.list[dict]:
        with closing(self._conn()) as c:
            # Only fixed SQL fragments are concatenated; the family value is always a bound parameter.
            q = "SELECT * FROM registry_audit" + (" WHERE family=?" if family else "") + " ORDER BY ts DESC"  # noqa: S608
            return [dict(r) for r in c.execute(q, (family,) if family else ())]
