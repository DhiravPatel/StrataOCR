"""Local experiment tracker: JSONL per run + a SQLite index. No hosted service required."""

from __future__ import annotations

import json
import sqlite3
import time
from contextlib import closing
from pathlib import Path
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
  run_id TEXT PRIMARY KEY,
  name TEXT NOT NULL,
  task TEXT NOT NULL,
  status TEXT NOT NULL,
  created_at REAL NOT NULL,
  updated_at REAL NOT NULL,
  run_dir TEXT NOT NULL,
  config_sha256 TEXT NOT NULL,
  device TEXT,
  git_commit TEXT,
  summary_json TEXT
);
CREATE TABLE IF NOT EXISTS metrics (
  run_id TEXT NOT NULL,
  step INTEGER NOT NULL,
  key TEXT NOT NULL,
  value REAL NOT NULL,
  ts REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS metrics_run ON metrics(run_id, key, step);
"""


class ExperimentTracker:
    def __init__(self, db_path: str | Path, run_dir: str | Path, run_id: str):
        self.db_path = Path(db_path)
        self.run_dir = Path(run_dir)
        self.run_id = run_id
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._conn()) as c, c:
            c.executescript(SCHEMA)

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=30)
        conn.execute("PRAGMA journal_mode=WAL")
        return conn

    def start(self, name: str, task: str, config_sha256: str, device: str, git_commit: str) -> None:
        now = time.time()
        with closing(self._conn()) as c, c:
            c.execute(
                "INSERT INTO runs(run_id,name,task,status,created_at,updated_at,run_dir,config_sha256,device,"
                "git_commit) VALUES(?,?,?,?,?,?,?,?,?,?) "
                "ON CONFLICT(run_id) DO UPDATE SET status='running', updated_at=?",
                (
                    self.run_id,
                    name,
                    task,
                    "running",
                    now,
                    now,
                    str(self.run_dir),
                    config_sha256,
                    device,
                    git_commit,
                    now,
                ),
            )

    def log(self, step: int, metrics: dict[str, float], kind: str = "train") -> None:
        now = time.time()
        record = {"ts": now, "step": step, "kind": kind, **metrics}
        with open(self.run_dir / "metrics.jsonl", "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")
        rows = [
            (self.run_id, step, f"{kind}/{k}", float(v), now)
            for k, v in metrics.items()
            if isinstance(v, int | float) and v == v
        ]
        with closing(self._conn()) as c, c:
            c.executemany("INSERT INTO metrics VALUES(?,?,?,?,?)", rows)

    def event(self, kind: str, **data: Any) -> None:
        with open(self.run_dir / "events.jsonl", "a", encoding="utf-8") as fh:
            fh.write(json.dumps({"ts": time.time(), "event": kind, **data}, ensure_ascii=False, default=str) + "\n")

    def finish(self, status: str, summary: dict) -> None:
        with closing(self._conn()) as c, c:
            c.execute(
                "UPDATE runs SET status=?, updated_at=?, summary_json=? WHERE run_id=?",
                (status, time.time(), json.dumps(summary, default=str), self.run_id),
            )


def list_runs(db_path: str | Path) -> list[dict]:
    if not Path(db_path).exists():
        return []
    with closing(sqlite3.connect(db_path)) as c:
        c.row_factory = sqlite3.Row
        return [dict(r) for r in c.execute("SELECT * FROM runs ORDER BY created_at DESC")]


def run_metrics(db_path: str | Path, run_id: str) -> list[dict]:
    with closing(sqlite3.connect(db_path)) as c:
        c.row_factory = sqlite3.Row
        return [
            dict(r) for r in c.execute("SELECT step,key,value,ts FROM metrics WHERE run_id=? ORDER BY step", (run_id,))
        ]
