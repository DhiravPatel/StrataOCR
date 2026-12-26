"""Dataset checks at the start of a training: a passed full validation is remembered and used again while nothing it
depends on has changed (ADR-0048).

Only trainings use this. ``strataocr dataset validate``, evaluations and release builds always check in full.

A small file per dataset and option set under ``<artifacts>/validation-memory/`` says what the last passed check
covered: the validator (its source files and libraries), the options, the manifest, and for every folder with images a
digest over the name, type, size, times and inode of each file. The annotation files are hashed again at every start and
compared with the manifest, and the licence is judged again from the manifest. Whatever differs, is missing or cannot be
read leads to a full validation.

This saves time; it is not a security boundary. The file's own checksum finds damage and careless edits, but whoever can
write to the artifacts can also compute a new one (and could as well change the data or this code). A forged file can
hide a changed image. It cannot hide a licence, a changed manifest or changed annotations. Nor does the memory notice
bytes that go bad on the disk without a write: only a full validation reads the images.
"""

from __future__ import annotations

import contextlib
import functools
import hashlib
import json
import os
import re
import stat
import sys
import time
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

import strataocr
from strataocr.core.dirstat import decode, read_directory
from strataocr.core.hashing import sha256_file, sha256_json
from strataocr.core.io import atomic_write_json
from strataocr.data import validate as validator
from strataocr.data.license_policy import Purpose, evaluate_license
from strataocr.data.manifest import DatasetManifest, load_manifest, manifest_data_root
from strataocr.data.validate import Issue, ValidationReport, validate_dataset

FOLDER = "validation-memory"
MAX_FILE_BYTES = 64 << 20
# A file changed within the resolution of its time stamps may keep the old ones. Only files that were left alone for
# this long before the check started are remembered (2 s is the coarsest resolution in use, on FAT).
SETTLED_NS = 2_000_000_000
READERS = 4  # datasets looked at side by side

# What a verdict depends on. ``tests/unit/test_validation_memory.py`` checks that no module is missing.
SOURCES = ("__init__.py", "core/__init__.py", "core/dirstat.py", "core/errors.py", "core/hashing.py", "core/io.py",
           "core/unicode.py", "data/__init__.py", "data/dedup.py", "data/license_policy.py", "data/manifest.py",
           "data/validate.py", "data/validation_memory.py")


class NotRemembered(Exception):
    """Why a passed check cannot be used, or kept."""


def _reason(exc: Exception) -> str:
    return (str(exc) if isinstance(exc, NotRemembered) else f"{type(exc).__name__}: {exc}")[:300]


class _FolderState(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    files: int
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class _Memory(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    format: Literal[1]
    basis: dict[str, Any]  # see _basis
    manifest_sha256: str
    root: str
    folders: dict[str, _FolderState]
    last_full_check: str
    warnings: list[dict[str, str]]
    warning_counts: dict[str, int]
    stats: dict[str, Any]


def _source_sha256() -> str | None:
    """Digest of the source files a verdict depends on; None if one cannot be read."""
    h = hashlib.sha256()
    try:
        for name in SOURCES:
            h.update(f"{name}\0{sha256_file(Path(strataocr.__file__).parent / name)}\n".encode())
    except OSError:
        return None
    return h.hexdigest()


# Read when the code is loaded. The files may be edited while a long check runs.
_LOADED_SOURCE = _source_sha256()


@functools.cache
def _libraries() -> dict[str, str]:
    import cv2
    import numpy
    import PIL
    import pydantic
    import regex
    import yaml

    return {"python": sys.version, "pillow": PIL.__version__, "numpy": numpy.__version__, "opencv": cv2.__version__,
            "pydantic": pydantic.VERSION, "pyyaml": yaml.__version__, "regex": regex.__version__}


def _options() -> dict[str, Any]:
    from PIL import Image, ImageFile

    return {"verify_images": True, "min_side": validator.MIN_SIDE, "max_side": validator.MAX_SIDE,
            "max_pixels": validator.MAX_PIXELS, "pillow_max_pixels": Image.MAX_IMAGE_PIXELS,
            "truncated_images": ImageFile.LOAD_TRUNCATED_IMAGES}


def _basis(path: Path, purpose: Purpose) -> dict[str, Any]:
    """What a verdict depends on besides the dataset."""
    return {"manifest": str(path), "purpose": purpose, "options": _options(), "validator": _LOADED_SOURCE,
            "libraries": _libraries()}


def _file_prefix(path: Path) -> str:
    return f"{re.sub(r'[^A-Za-z0-9._-]', '_', path.parent.name)[:60]}-{sha256_json(str(path))[:16]}-"


def _memory_file(artifacts: Path, basis: dict[str, Any]) -> Path:
    options = sha256_json([basis["purpose"], basis["options"]])[:8]
    return artifacts / FOLDER / f"{_file_prefix(Path(basis['manifest']))}{options}.json"


def forget(manifest_path: str | Path, artifacts: str | Path) -> None:
    """Drop every remembered check of a dataset, whatever its options."""
    prefix = _file_prefix(Path(manifest_path).resolve())
    folder = Path(artifacts) / FOLDER
    for file in list(folder.iterdir()) if folder.is_dir() else []:
        if file.name.startswith(prefix) and not file.is_dir():  # a folder in its place is never used
            file.unlink(missing_ok=True)


def validate_or_forget(path: str | Path, artifacts: str | Path, **options: Any) -> ValidationReport:
    """``validate_dataset``. If it fails or breaks off (say, a disk error), no earlier pass may be used any more."""
    try:
        report = validate_dataset(path, **options)
    except Exception:
        forget(path, artifacts)
        raise
    if not report.passed:
        forget(path, artifacts)
    return report


# ------------------------------------------------------------------------------------------- looking at the files
def _parts(relative: str) -> list[str]:
    parts = relative.split("/")
    if any(p in ("", ".", "..") for p in parts):
        raise NotRemembered(f"unusual path {relative!r}")
    return parts


@contextlib.contextmanager
def _directory(root: Path, parts: Iterable[str]) -> Iterator[int]:
    """Open a directory below ``root``. A symbolic link on the way is an error."""
    fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        for part in parts:
            below = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
            os.close(fd)
            fd = below
        yield fd
    finally:
        os.close(fd)


def _require_settled(name: str, mtime_ns: int, ctime_ns: int, settled_before: int | None) -> None:
    if settled_before is not None and max(mtime_ns, ctime_ns) >= settled_before:
        raise NotRemembered(f"{name} changed during the check or just before")


def _open_regular(name: str | Path, dir_fd: int | None = None, settled_before: int | None = None) -> int:
    fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=dir_fd)
    try:
        s = os.fstat(fd)
        if not stat.S_ISREG(s.st_mode):
            raise NotRemembered(f"{name} is not a regular file")
        _require_settled(str(name), s.st_mtime_ns, s.st_ctime_ns, settled_before)
    except NotRemembered:
        os.close(fd)
        raise
    return fd


def _annotations_sha256(root: Path, relative: str, images: dict[str, set[bytes]] | None = None,
                        settled_before: int | None = None) -> str:
    """Hash an annotation file; with ``images``, also collect the names of its images by folder."""
    *folders, name = _parts(relative)
    h = hashlib.sha256()
    with _directory(root, folders) as folder, open(_open_regular(name, folder, settled_before), "rb") as fh:
        if images is None:
            while chunk := fh.read(1 << 20):
                h.update(chunk)
            return h.hexdigest()
        for line in fh:
            h.update(line)
            if line.strip():
                *parents, image = _parts(json.loads(line)["image"])
                images["/".join(parents)].add(image.encode("utf-8"))
    return h.hexdigest()


def _folder_state(root: Path, folder: str, images: set[bytes] | None = None,
                  settled_before: int | None = None) -> dict[str, Any]:
    """Digest of a folder. With ``images``, each of them must be a regular file last touched before
    ``settled_before``."""
    h = hashlib.sha256()
    files = found = 0
    with _directory(root, _parts(folder) if folder else []) as fd:
        for records in read_directory(fd):
            h.update(records)
            if images is None:
                continue
            for entry in decode(records):
                files += 1
                if entry.name not in images:
                    continue
                found += 1
                if not entry.regular:
                    raise NotRemembered(f"{folder}/{os.fsdecode(entry.name)} is a symbolic link or not a file")
                _require_settled(f"{folder}/{os.fsdecode(entry.name)}", entry.mtime_ns, entry.ctime_ns, settled_before)
    if images is not None and found != len(images):
        raise NotRemembered(f"{len(images) - found} images are missing in {folder} or have a hidden name")
    return {"files": files, "sha256": h.hexdigest()}


def _check_annotations(root: Path, manifest: DatasetManifest, images: dict[str, set[bytes]] | None = None,
                       settled_before: int | None = None) -> None:
    for entry in manifest.splits.values():
        if _annotations_sha256(root, entry.annotations, images, settled_before) != entry.sha256:
            raise NotRemembered(f"{entry.annotations} changed")


def _dataset_state(path: Path, settled_before: int) -> dict[str, Any]:
    """What is remembered about the dataset itself."""
    manifest_sha256, manifest = sha256_file(path), load_manifest(path)
    root = manifest_data_root(path, manifest)
    images: dict[str, set[bytes]] = defaultdict(set)
    _check_annotations(root, manifest, images)
    return {"manifest_sha256": manifest_sha256, "root": str(root),
            "folders": {f: _folder_state(root, f, names, settled_before) for f, names in sorted(images.items())}}


def _require_unchanged(path: Path, state: dict[str, Any], settled_before: int | None = None) -> DatasetManifest:
    """The manifest, if the dataset still looks like ``state``. After a check, ``settled_before`` also finds a manifest
    or an annotation file that was changed and changed back while the check ran."""
    os.close(_open_regular(path, settled_before=settled_before))
    if sha256_file(path) != state["manifest_sha256"]:
        raise NotRemembered("the manifest changed")
    manifest = load_manifest(path)
    root = manifest_data_root(path, manifest)
    if str(root) != state["root"]:
        raise NotRemembered("the data moved")
    _check_annotations(root, manifest, settled_before=settled_before)
    if not state["folders"]:
        raise NotRemembered("no image folder is remembered")
    for folder, before in state["folders"].items():
        if _folder_state(root, folder)["sha256"] != before["sha256"]:
            raise NotRemembered(f"files in {folder or 'the data folder'} changed")
    return manifest


# ------------------------------------------------------------------------------------------- the memory file
def _load(file: Path) -> _Memory:
    try:
        with open(_open_regular(file), "rb") as fh:
            data = fh.read(MAX_FILE_BYTES + 1)
    except FileNotFoundError:
        raise NotRemembered("no full check is remembered") from None
    content = json.loads(data) if len(data) <= MAX_FILE_BYTES else None
    if not isinstance(content, dict) or content.pop("sha256", None) != sha256_json(content):
        raise NotRemembered("the memory file is damaged")
    return _Memory.model_validate(content)


def _save(file: Path, basis: dict[str, Any], state: dict[str, Any], report: ValidationReport, when: str) -> None:
    content = _Memory.model_validate({
        "format": 1, "basis": basis, **state, "last_full_check": when, "stats": report.stats,
        "warnings": [i.to_dict() for i in report.warnings],
        "warning_counts": {code: n for (_, code), n in report._counts.items()},
    }).model_dump(mode="json")
    content = json.loads(json.dumps(content))
    if len(json.dumps(content, indent=2, ensure_ascii=False).encode("utf-8")) > MAX_FILE_BYTES // 2:
        raise NotRemembered("the memory file would be too large")
    atomic_write_json(file, {**content, "sha256": sha256_json(content)})


# ------------------------------------------------------------------------------------------- one training start
def _report(path: Path, manifest: DatasetManifest, purpose: Purpose) -> ValidationReport:
    """A report with what is judged at every start: the manifest and its licence."""
    decision = evaluate_license(manifest, purpose)
    report = ValidationReport(str(path), manifest.dataset.id, manifest.dataset.version, sha256_file(path), purpose,
                              license=decision.to_dict())
    for reason in decision.reasons:
        report.add("error", "license_rejected", reason)
    return report


def _recall(path: Path, purpose: Purpose, artifacts: Path) -> tuple[ValidationReport, dict[str, Any]] | str:
    """The remembered result, or why a full validation is needed. A rejected licence ends the start at once."""
    t0 = time.monotonic()
    try:
        report = _report(path, load_manifest(path), purpose)
        if not report.passed:
            return report, {"mode": "license only", "last_full_check": None, "seconds": 0.0}
        basis = _basis(path, purpose)
        memory = _load(_memory_file(artifacts, basis))
        if memory.basis != basis:
            changed = sorted(k for k in basis if memory.basis.get(k) != basis[k])
            raise NotRemembered(f"the {' and '.join(changed)} changed")
        report = _report(path, _require_unchanged(path, memory.model_dump()), purpose)
        report.issues += [Issue("warning", i["code"], i["message"], i.get("split"), i.get("record_id"))
                          for i in memory.warnings]
        report._counts += Counter({("warning", code): n for code, n in memory.warning_counts.items()})
        report.stats = memory.stats
    except Exception as exc:  # noqa: BLE001 - whatever is wrong with the memory or the files, the full check decides
        return _reason(exc)
    return report, {"mode": "reused", "last_full_check": memory.last_full_check,
                    "seconds": round(time.monotonic() - t0, 1)}


def _check_in_full(path: Path, purpose: Purpose, artifacts: Path, workers: int,
                   why: str) -> tuple[ValidationReport, dict[str, Any]]:
    t0, start = time.monotonic(), time.time_ns()
    state: dict[str, Any] = {}
    problem = None
    try:
        state = _dataset_state(path, start - SETTLED_NS)
    except Exception as exc:  # noqa: BLE001 - then the result is not remembered
        problem = _reason(exc)
    report = validate_or_forget(path, artifacts, purpose=purpose, workers=workers)
    when = datetime.fromtimestamp(start / 1e9, UTC).isoformat(timespec="seconds")
    if not report.passed:
        return report, {"mode": "full", "why": why, "last_full_check": when}
    if problem is None:
        try:
            if report.manifest_sha256 != state["manifest_sha256"]:
                raise NotRemembered("the manifest changed during the check")
            _require_unchanged(path, state, start - SETTLED_NS)
            if _LOADED_SOURCE is None or _source_sha256() != _LOADED_SOURCE:
                raise NotRemembered("the validator's source files changed")
            basis = _basis(path, purpose)
            _save(_memory_file(artifacts, basis), basis, state, report, when)
        except Exception as exc:  # noqa: BLE001 - as above
            problem = _reason(exc)
    return report, {"mode": "full", "why": why, "last_full_check": when, "seconds": round(time.monotonic() - t0, 1),
                    "remembered": problem is None, **({"not_remembered_because": problem} if problem else {})}


class StartChecks:
    """The dataset checks of one training start, once per manifest. ``full`` never uses a remembered result and looks at
    the images even if ``verify_images`` is off."""

    def __init__(self, manifests: Iterable[Path], *, purpose: Purpose, verify_images: bool, artifacts: Path,
                 full: bool = False, workers: int = 0):
        self.purpose, self.artifacts, self.workers = purpose, artifacts, workers
        self.verify_images = verify_images or full
        self._done: dict[Path, tuple[ValidationReport, dict[str, Any]]] = {}
        self._why: dict[Path, str] = {}
        paths = list(dict.fromkeys(p.resolve() for p in manifests))
        if full or not self.verify_images:
            self._why = dict.fromkeys(paths, "a full validation was asked for")
            return
        with ThreadPoolExecutor(READERS) as pool:
            for path, result in zip(paths, pool.map(lambda p: _recall(p, purpose, artifacts), paths), strict=True):
                if isinstance(result, str):
                    self._why[path] = result
                else:
                    self._done[path] = result
                    self._tell(path)

    def check(self, path: Path) -> tuple[ValidationReport, dict[str, Any]]:
        """The report on a dataset and how it was obtained."""
        path = path.resolve()
        if path not in self._done:
            if self.verify_images:
                self._done[path] = _check_in_full(path, self.purpose, self.artifacts, self.workers, self._why[path])
            else:  # says nothing about the images, so it is neither remembered nor a full check
                self._done[path] = (validate_dataset(path, purpose=self.purpose, verify_images=False,
                                                     workers=self.workers),
                                    {"mode": "without images", "last_full_check": None})
            self._tell(path)
        return self._done[path]

    def _tell(self, path: Path) -> None:
        report, check = self._done[path]
        how = {"reused": f"unchanged since the full validation of {check['last_full_check']}",
               "full": f"validated in full ({check.get('why')})", "without images": "validated without its images",
               "license only": "refused because of its licence"}[check["mode"]]
        warnings = sum(n for (severity, _), n in report._counts.items() if severity == "warning")
        problem = check.get("not_remembered_because")
        print(f"dataset {path.parent.name}: {how}; {'passed' if report.passed else 'FAILED'}, {warnings} warnings"
              + (f"; the next start checks it in full again ({problem})" if problem else ""), flush=True)
