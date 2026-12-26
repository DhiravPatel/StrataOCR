"""Deployment model bundles (T-026): exactly the models a server needs, verifiable and relocatable.

``create_bundle`` copies the *active* model versions (each verified against its provenance checksum first) into
``<out>/models/<family>/<version>/`` and writes a fresh ``registry.sqlite`` that holds only those versions:
- artifact paths are relative to the bundle root, so the bundle can be moved, copied to an offline host or mounted
  read-only into a container (``ModelRegistry`` opens it read-only when the directory is not writable);
- the registry uses a rollback journal, not WAL, so a read-only mount needs no ``-wal``/``-shm`` files.

``BUNDLE_MANIFEST.json`` lists the SHA-256 of every model file and the expected registry *content* (versions, status,
checkpoint hashes, relative paths, active flags). The registry file itself is checked by content, not bytes: a server
opening a writable bundle switches it to WAL, which rewrites the header without changing what it says.
``verify_bundle`` rejects missing, changed or extra files and registry rows that differ, and re-verifies each model.

The active word counts of the language model (``word-counts/``, ADR-0047) are copied too, with their pointer.

Experiments, RC worktrees, logs and non-active versions are never copied.
"""

from __future__ import annotations

import json
import shutil
import sqlite3
import time
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path

from strataocr import __version__
from strataocr.core.errors import IntegrityError, ValidationFailed
from strataocr.core.hashing import sha256_file
from strataocr.recognition.word_counts import WordCounts, activate_counts, active_counts, counts_dir
from strataocr.registry.checkpoint import load_artifact
from strataocr.registry.registry import SCHEMA, ModelRegistry

MANIFEST = "BUNDLE_MANIFEST.json"
FORMAT = 1


REGISTRY_FILES = ("registry.sqlite", "registry.sqlite-wal", "registry.sqlite-shm", "registry.sqlite-journal")


SIGNATURE_FILE = "BUNDLE_SIGNATURE.json"  # written after the manifest it signs (see signing.py)


def _files(root: Path) -> dict[str, str]:
    skip = {MANIFEST, SIGNATURE_FILE, *REGISTRY_FILES}
    return {p.relative_to(root).as_posix(): sha256_file(p) for p in sorted(root.rglob("*"))
            if p.is_file() and p.relative_to(root).as_posix() not in skip}


def _registry_rows(root: Path) -> list[dict]:
    reg = ModelRegistry(root, read_only=True)
    with closing(reg._conn()) as c:
        active = {r["family"]: r["version"] for r in c.execute("SELECT family, version FROM active_models")}
        rows = c.execute("SELECT family, version, task, status, artifact_dir, checkpoint_sha256 FROM model_versions "
                         "ORDER BY family, version").fetchall()
    return [dict(r) | {"active": active.get(r["family"]) == r["version"]} for r in rows]


def create_bundle(artifacts: str | Path, out: str | Path, families: list[str] | None = None) -> dict:
    src = ModelRegistry(artifacts)
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise ValidationFailed(f"bundle target {out} is not empty")
    out.mkdir(parents=True, exist_ok=True)
    active = {r["family"]: r for r in src.list() if r["active"]}
    wanted = families or sorted(active)
    missing = [f for f in wanted if f not in active]
    if missing:
        raise ValidationFailed(f"no active model for: {', '.join(missing)}")

    db = out / "registry.sqlite"
    models = []
    with closing(sqlite3.connect(db)) as c, c:
        c.execute("PRAGMA journal_mode=DELETE")
        c.executescript(SCHEMA)
        now = time.time()
        for family in wanted:
            entry = src.get(family, active[family]["version"])
            art = Path(entry["artifact_dir"])
            load_artifact(art)  # checksum + provenance verified before anything is shipped
            rel = Path("models") / family / entry["version"]
            shutil.copytree(art, out / rel, symlinks=False)
            c.execute("INSERT INTO model_versions VALUES(?,?,?,?,?,?,?,?,?)",
                      (family, entry["version"], entry["task"], entry["status"], rel.as_posix(),
                       entry["checkpoint_sha256"], json.dumps(entry["provenance"]), entry["registered_at"], now))
            c.execute("INSERT INTO active_models VALUES(?,?,?)", (family, entry["version"], now))
            c.execute("INSERT INTO registry_audit VALUES(?,?,?,?,?,?)",
                      (now, family, entry["version"], "bundle", "cli", json.dumps({"status": entry["status"]})))
            models.append({"family": family, "version": entry["version"], "task": entry["task"],
                           "status": entry["status"], "checkpoint_sha256": entry["checkpoint_sha256"]})
    name = active_counts(artifacts)
    if name:
        shutil.copytree(counts_dir(artifacts, name), counts_dir(out, name), symlinks=False)
        activate_counts(out, name)  # verifies the copy
    from strataocr.core.env import git_commit

    manifest = {"format": FORMAT, "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
                "strataocr": __version__, "source_commit": git_commit(), "models": models,
                "word_counts": name or None, "files": _files(out),
                "registry": _registry_rows(out)}
    (out / MANIFEST).write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def verify_bundle(root: str | Path, trusted_keys: str | Path | None = None) -> dict:
    """Verify files and registry content; with ``trusted_keys`` also require a valid signature by one of them."""
    root = Path(root)
    mpath = root / MANIFEST
    if not mpath.is_file():
        raise IntegrityError(f"{MANIFEST} not found in {root}")
    try:
        manifest = json.loads(mpath.read_text(encoding="utf-8"))
    except (ValueError, UnicodeDecodeError) as exc:  # the manifest is untrusted input: never a 500 / traceback
        raise IntegrityError(f"{MANIFEST} is not valid JSON") from exc
    if not isinstance(manifest, dict):
        raise IntegrityError(f"{MANIFEST} must be a JSON object")
    if manifest.get("format") != FORMAT:
        raise IntegrityError(f"unsupported bundle format {manifest.get('format')!r}")
    files, models, registry = manifest.get("files"), manifest.get("models"), manifest.get("registry")
    if not (isinstance(files, dict) and all(isinstance(k, str) and isinstance(v, str) for k, v in files.items())
            and isinstance(models, list) and isinstance(registry, list)
            and all(isinstance(m, dict) and isinstance(m.get("family"), str) and isinstance(m.get("version"), str)
                    for m in models)):
        raise IntegrityError(f"{MANIFEST} is malformed (files/models/registry)")
    want, have = manifest["files"], _files(root)
    problems = [f"missing: {k}" for k in sorted(set(want) - set(have))]
    problems += [f"unexpected: {k}" for k in sorted(set(have) - set(want))]
    problems += [f"changed: {k}" for k in sorted(set(want) & set(have)) if want[k] != have[k]]
    try:
        rows = _registry_rows(root)
    except sqlite3.Error as exc:
        raise IntegrityError(f"registry.sqlite is unreadable: {type(exc).__name__}") from exc
    if rows != registry:
        problems.append("changed: registry content (model versions, status or active flags)")
    if problems:
        raise IntegrityError("bundle verification failed: " + "; ".join(problems[:10]))
    reg = ModelRegistry(root, read_only=True)  # never rewrite the file being verified
    for m in manifest["models"]:
        entry = reg.get(m["family"], m["version"])
        load_artifact(entry["artifact_dir"])
        if (reg.active(m["family"]) or {}).get("version") != m["version"]:
            raise IntegrityError(f"{m['family']}: active version does not match the manifest")
    name = active_counts(root)
    if (name or None) != manifest.get("word_counts"):
        raise IntegrityError("active word counts do not match the manifest")
    if name:
        WordCounts(counts_dir(root, name))
    signed_by = None
    if trusted_keys is not None:
        from strataocr.registry.signing import verify_signature

        signed_by = verify_signature(root, trusted_keys)
    return {"ok": True, "models": manifest["models"], "files": len(want), "signed_by": signed_by}
