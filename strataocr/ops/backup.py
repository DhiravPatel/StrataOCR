"""Backup and restore of StrataOCR state (metadata DBs, uploads, results, model artifacts).

Backup: SQLite databases are copied with the online backup API (consistent while the service runs);
files are added to a tar.gz with a ``BACKUP_MANIFEST.json`` listing SHA-256 for every member.
Restore: verifies every checksum and rejects unsafe member paths (absolute, ``..``, links, devices) before
extracting into an *empty* target directory. Nothing is overwritten in place.
"""

from __future__ import annotations

import io
import json
import sqlite3
import tarfile
import tempfile
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath

from strataocr import __version__
from strataocr.core.errors import IntegrityError, ValidationFailed
from strataocr.core.hashing import sha256_bytes, sha256_file

MANIFEST = "BACKUP_MANIFEST.json"
SKIP_SUFFIXES = (".sqlite-wal", ".sqlite-shm", ".tmp")
# Top-level directories never written to a backup. ``keys`` holds the server secret key (ADR-0024): a backup must not
# carry the key that decrypts the MFA seeds it also contains. Back the key up separately.
SKIP_TOP_DIRS = ("experiments", "keys")


def _sqlite_snapshot(src: Path) -> bytes:
    from contextlib import closing

    with tempfile.TemporaryDirectory() as td:
        dst = Path(td) / "snap.sqlite"
        with closing(sqlite3.connect(src)) as s, closing(sqlite3.connect(dst)) as d:
            s.backup(d)
            # A self-contained file: no WAL, so every change below lands in the bytes we archive.
            d.execute("PRAGMA journal_mode=DELETE")
            # Browser sessions are short-lived credentials (ADR-0021): never archive them. A restored instance
            # starts with everyone signed out; password and API-key hashes are kept (treat backups as sensitive).
            if d.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='sessions'").fetchone():
                d.execute("DELETE FROM sessions")
                d.commit()
                d.execute("VACUUM")  # do not leave deleted session rows in free pages
        return dst.read_bytes()


def create_backup(roots: dict[str, Path], out_file: Path) -> dict:
    """roots: logical name -> directory (e.g. {"artifacts": ..., "data": ...})."""
    members: dict[str, str] = {}
    out_file.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_file.with_name(out_file.name + ".partial")
    with tarfile.open(tmp, "w:gz") as tar:
        for name, root in roots.items():
            root = Path(root)
            if not root.is_dir():
                continue
            for path in sorted(p for p in root.rglob("*") if p.is_file() and not p.is_symlink()):
                if path.name.endswith(SKIP_SUFFIXES) or path.relative_to(root).parts[0] in SKIP_TOP_DIRS:
                    continue
                arc = f"{name}/{path.relative_to(root).as_posix()}"
                data = _sqlite_snapshot(path) if path.suffix == ".sqlite" else path.read_bytes()
                info = tarfile.TarInfo(arc)
                info.size = len(data)
                info.mode = 0o600
                tar.addfile(info, io.BytesIO(data))
                members[arc] = sha256_bytes(data)
        manifest = {"format": 1, "strataocr": __version__, "created_at": datetime.now(UTC).isoformat(),
                    "roots": sorted(roots), "files": members}
        raw = json.dumps(manifest, indent=2, sort_keys=True).encode()
        info = tarfile.TarInfo(MANIFEST)
        info.size = len(raw)
        tar.addfile(info, io.BytesIO(raw))
    tmp.replace(out_file)
    return {"file": str(out_file), "sha256": sha256_file(out_file), "files": len(members)}


def _safe_member(m: tarfile.TarInfo) -> bool:
    p = PurePosixPath(m.name)
    return m.isfile() and not p.is_absolute() and ".." not in p.parts and m.name.strip() != ""


def restore_backup(archive: Path, target: Path) -> dict:
    target = Path(target)
    if target.exists() and any(target.iterdir()):
        raise ValidationFailed("restore target must be empty (no in-place overwrite)")
    with tarfile.open(archive, "r:gz") as tar:
        members = tar.getmembers()
        bad = [m.name for m in members if not _safe_member(m)]
        if bad:
            raise IntegrityError(f"backup contains unsafe members: {bad[:5]}")
        try:
            mf = tar.extractfile(MANIFEST)
        except KeyError:
            mf = None
        if mf is None:
            raise IntegrityError("backup manifest missing")
        manifest = json.loads(mf.read())
        files = manifest["files"]
        names = {m.name for m in members} - {MANIFEST}
        if names != set(files):
            raise IntegrityError("backup members do not match manifest")
        for m in members:
            if m.name == MANIFEST:
                continue
            fh = tar.extractfile(m)
            assert fh is not None
            data = fh.read()
            if sha256_bytes(data) != files[m.name]:
                raise IntegrityError(f"checksum mismatch for {m.name}")
            dest = target / m.name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
    return {"restored_files": len(files), "target": str(target), "created_at": manifest["created_at"]}
