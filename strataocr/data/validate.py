"""Dataset validation: schema, license, checksums, corruption, Unicode, geometry, splits, leakage.

The validator never mutates data. It produces a ValidationReport; ``passed`` is False whenever any
error was recorded. Training entry points must call ``validate_dataset`` and refuse to proceed on
failure (fail closed).

Every record is checked by ``_check_record`` (schema, path, image bytes, label), which needs no other record and so may
run in worker processes. Everything that compares records (duplicate ids, leakage, near-duplicates, counts) runs in the
calling process, in file order. The report is therefore the same for any number of workers.
"""

from __future__ import annotations

import functools
import io
import itertools
import json
import multiprocessing
import os
import stat
import threading
from collections import Counter, defaultdict, deque
from collections.abc import Iterable, Iterator
from concurrent.futures import Future, ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from pydantic import ValidationError

from strataocr.core.errors import InputRejected, ValidationFailed
from strataocr.core.hashing import sha256_bytes, sha256_file
from strataocr.core.io import safe_join
from strataocr.core.unicode import (
    LANGUAGE_SCRIPTS,
    graphemes,
    script_histogram,
    validate_label,
)
from strataocr.data.dedup import TEXT_MIN_CHARS
from strataocr.data.license_policy import Purpose, evaluate_license
from strataocr.data.manifest import (
    DatasetManifest,
    LineRecord,
    PageRecord,
    PageTextRecord,
    load_manifest,
    manifest_data_root,
)

MIN_SIDE = 4
MAX_SIDE = 16384
MAX_PIXELS = 80_000_000
MAX_ISSUES_PER_CODE = 50
READ_ONCE_BYTES = 64 << 20  # larger image files are hashed in chunks instead of being held in memory
CHUNK_RECORDS = 256  # records per worker task
PARALLEL_MIN_RECORDS = 4000  # below this, starting worker processes costs more than it saves


@dataclass
class Issue:
    severity: str  # "error" | "warning"
    code: str
    message: str
    split: str | None = None
    record_id: str | None = None

    def to_dict(self) -> dict:
        return {k: v for k, v in self.__dict__.items() if v is not None}


@dataclass
class ValidationReport:
    manifest_path: str
    dataset_id: str | None = None
    dataset_version: str | None = None
    manifest_sha256: str | None = None
    purpose: str | None = None
    issues: list[Issue] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)
    license: dict[str, Any] = field(default_factory=dict)
    _counts: Counter = field(default_factory=Counter, repr=False)

    @property
    def errors(self) -> list[Issue]:
        return [i for i in self.issues if i.severity == "error"]

    @property
    def warnings(self) -> list[Issue]:
        return [i for i in self.issues if i.severity == "warning"]

    @property
    def passed(self) -> bool:
        return not self.errors

    def add(self, severity: str, code: str, message: str, split: str | None = None, rid: str | None = None):
        self._counts[(severity, code)] += 1
        if self._counts[(severity, code)] <= MAX_ISSUES_PER_CODE:
            self.issues.append(Issue(severity, code, message, split, rid))
        elif self._counts[(severity, code)] == MAX_ISSUES_PER_CODE + 1:
            self.issues.append(Issue(severity, code, f"further '{code}' {severity}s suppressed", split))

    def to_dict(self) -> dict:
        return {
            "manifest_path": self.manifest_path,
            "dataset_id": self.dataset_id,
            "dataset_version": self.dataset_version,
            "manifest_sha256": self.manifest_sha256,
            "purpose": self.purpose,
            "passed": self.passed,
            "error_count": sum(c for (s, _), c in self._counts.items() if s == "error"),
            "warning_count": sum(c for (s, _), c in self._counts.items() if s == "warning"),
            "license": self.license,
            "stats": self.stats,
            "issues": [i.to_dict() for i in self.issues],
        }


def _check_image(path: Path, hashes: dict[Path, int] | None = None, data: bytes | None = None) -> tuple[int, int] | str:
    """Return (width, height) or an error string. Guards against decompression bombs. With ``hashes``, also stores
    the image's perceptual hash (``strataocr.data.dedup.phash``) under ``path``. ``data`` is the file's content if the
    caller has already read it."""
    try:
        with Image.open(path if data is None else io.BytesIO(data)) as im:
            w, h = im.size
            if w * h > MAX_PIXELS or max(w, h) > MAX_SIDE:
                return f"image too large ({w}x{h})"
            im.verify()
        with Image.open(path if data is None else io.BytesIO(data)) as im:
            im.load()
            if hashes is not None and min(w, h) >= MIN_SIDE:
                from strataocr.data.dedup import phash

                hashes[path] = phash(np.asarray(im.convert("L")))
    except MemoryError:
        return "image needs more memory than allowed to decode"
    except Exception as exc:  # noqa: BLE001 - dataset images are untrusted: any decoder failure fails closed as an issue
        return f"corrupt or unreadable image: {type(exc).__name__}"
    if min(w, h) < MIN_SIDE:
        return f"image too small ({w}x{h})"
    return w, h


NEAR_DUP_WARNINGS = 20  # individual near-duplicate warnings listed before a summary


PAIR_BLOCK = 1 << 22  # candidate pairs compared at once


def _bit_count(x: np.ndarray) -> np.ndarray:
    """Set bits of each uint64 (``np.bitwise_count`` needs NumPy 2; the project allows 1.26)."""
    x = x - ((x >> np.uint64(1)) & np.uint64(0x5555555555555555))
    x = (x & np.uint64(0x3333333333333333)) + ((x >> np.uint64(2)) & np.uint64(0x3333333333333333))
    x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return (x * np.uint64(0x0101010101010101)) >> np.uint64(56)


def _near_duplicate_pairs(items: list[tuple[str, int]]) -> tuple[list[tuple[str, str, int]], int]:
    """Same result as ``strataocr.data.dedup.near_duplicate_pairs`` for 64-bit hashes, with array operations. A set of
    several hundred thousand crops has tens of millions of candidate pairs; as Python tuples they take gigabytes."""
    from strataocr.data.dedup import BANDS, MAX_BUCKET, MAX_HAMMING

    n = len(items)
    hashes = np.array([h for _, h in items], dtype=np.uint64)
    skipped = 0
    found: list[np.ndarray] = []  # pairs (a, b), a < b, as a * n + b
    for band in range(BANDS):
        keys = (hashes >> np.uint64(16 * band)) & np.uint64(0xFFFF)
        order = np.argsort(keys, kind="stable")  # members of one bucket are adjacent, in item order
        _, starts, sizes = np.unique(keys[order], return_index=True, return_counts=True)
        skipped += int((sizes > MAX_BUCKET).sum())
        for size in range(2, MAX_BUCKET + 1):
            first = starts[sizes == size]
            left, right = np.triu_indices(size, 1)
            step = max(1, PAIR_BLOCK // len(left))
            for k in range(0, len(first), step):
                members = order[first[k:k + step, None] + np.arange(size)]
                a, b = members[:, left].ravel(), members[:, right].ravel()
                near = _bit_count(hashes[a] ^ hashes[b]) <= MAX_HAMMING
                found.append(a[near] * n + b[near])
    codes = np.unique(np.concatenate(found)) if found else np.empty(0, dtype=np.int64)
    a, b = codes // max(n, 1), codes % max(n, 1)
    distances = _bit_count(hashes[a] ^ hashes[b]).tolist()
    pairs = set()
    for i, j, d in zip(a.tolist(), b.tolist(), distances, strict=True):
        ka, kb = sorted((items[i][0], items[j][0]))
        pairs.add((ka, kb, d))
    return sorted(pairs), skipped


def _near_duplicates(report: ValidationReport, keys: list[tuple[str, int]], record_sha: dict[str, str]) -> dict:
    """Cross-split perceptual near-duplicates become warnings (a perceptual hash can match two different pages of one
    template, so a human decides); within-split ones are counted. Byte-identical images are ``leakage_image``."""
    from strataocr.data.dedup import MAX_HAMMING

    if not keys:
        return {"method": "pHash-64", "checked": 0}
    pairs, skipped = _near_duplicate_pairs(keys)
    cross = [(a, b, d) for a, b, d in pairs
             if a.split("/", 1)[0] != b.split("/", 1)[0] and record_sha.get(a) != record_sha.get(b)]
    for a, b, d in cross[:NEAR_DUP_WARNINGS]:
        report.add("warning", "near_duplicate_image",
                   f"{a} and {b} look alike across splits (pHash distance {d}); review for leakage")
    if len(cross) > NEAR_DUP_WARNINGS:
        report.add("warning", "near_duplicate_image",
                   f"{len(cross) - NEAR_DUP_WARNINGS} more cross-split near-duplicate pairs (see stats)")
    return {"method": "pHash-64", "max_hamming": MAX_HAMMING, "checked": len(keys), "cross_split_pairs": len(cross),
            "within_split_pairs": sum(1 for a, b, _ in pairs if a.split("/", 1)[0] == b.split("/", 1)[0]),
            "oversized_buckets_skipped": skipped}


def _near_duplicate_texts(report: ValidationReport, items: list[tuple[str, str]]) -> dict:
    """Cross-split near-duplicate texts (MinHash, shingle Jaccard >= 0.8, not identical) become review warnings:
    the same line or page retyped with small differences in two splits leaks the answer. Identical texts are handled
    by ``leakage_text`` / ``text_shared_across_splits``."""
    from strataocr.data.dedup import TEXT_JACCARD, TEXT_MIN_CHARS, near_duplicate_texts

    if not items:
        return {"method": "MinHash-64 char-5-grams", "checked": 0}
    pairs, skipped = near_duplicate_texts(items)
    cross = [(a, b, j) for a, b, j in pairs if a.split("/", 1)[0] != b.split("/", 1)[0] and j < 1.0]
    for a, b, j in cross[:NEAR_DUP_WARNINGS]:
        report.add("warning", "near_duplicate_text",
                   f"{a.split('#')[0]} and {b.split('#')[0]} have near-identical text across splits "
                   f"(Jaccard {j}); review for leakage")
    if len(cross) > NEAR_DUP_WARNINGS:
        report.add("warning", "near_duplicate_text",
                   f"{len(cross) - NEAR_DUP_WARNINGS} more cross-split near-duplicate texts (see stats)")
    return {"method": "MinHash-64 char-5-grams", "min_chars": TEXT_MIN_CHARS, "jaccard": TEXT_JACCARD,
            "checked": len(items), "cross_split_pairs": len(cross),
            "within_split_pairs": sum(1 for a, b, _ in pairs if a.split("/", 1)[0] == b.split("/", 1)[0]),
            "oversized_buckets_skipped": skipped}


def _polygon_area(points: list[tuple[float, float]]) -> float:
    area = 0.0
    for i, (x1, y1) in enumerate(points):
        x2, y2 = points[(i + 1) % len(points)]
        area += x1 * y2 - x2 * y1
    return area / 2.0


@dataclass(frozen=True)
class _RecordContext:
    """What ``_check_record`` needs to know about the dataset (sent to every worker)."""

    root: Path
    format: str
    languages: frozenset[str]
    scripts: frozenset[str]
    meta_keys: tuple[str, ...]
    verify_images: bool


@dataclass(slots=True)
class _Checked:
    """Result of the checks on one annotation line. Issues are (code, message) errors in the order they were found."""

    invalid: str | None = None  # schema error; nothing else is set
    id: str = ""
    sha256: str = ""
    width: int = 0
    file_issues: list[tuple[str, str]] = field(default_factory=list)
    usable: bool = False  # False: the image is missing or undecodable, so the content was not checked
    phash: int | None = None
    content_issues: list[tuple[str, str]] = field(default_factory=list)
    languages: list[str] = field(default_factory=list)
    texts: list[str] = field(default_factory=list)
    scripts: Counter[str] = field(default_factory=Counter)
    graphemes: int = 0
    meta: dict[str, str] = field(default_factory=dict)


@functools.lru_cache(maxsize=4096)
def _resolved_dir(path: Path) -> Path:
    return path.resolve()


def _join_image(root: Path, relative: str) -> Path:
    """``safe_join`` that resolves each image directory once. Anything unusual (absolute, ``..``, a symlink, an
    error) takes the full ``safe_join``."""
    rel = Path(relative)
    if not rel.is_absolute() and rel.parts and ".." not in rel.parts:
        parent = _resolved_dir(root / rel.parent)
        if parent == root or root in parent.parents:
            candidate = parent / rel.name
            try:
                if not stat.S_ISLNK(os.lstat(candidate).st_mode):
                    return candidate
            except (OSError, ValueError):
                pass
    return safe_join(root, relative)


@functools.lru_cache(maxsize=1 << 16)
def _text_facts(text: str, allowed: frozenset[str]) -> tuple[tuple[tuple[str, str], ...], Counter[str], int]:
    """(label issues, script histogram, grapheme count). Cached because words repeat; callers must not modify it."""
    issues = tuple((f"label_{i.code}", i.message) for i in validate_label(text, allowed_scripts=set(allowed)))
    return issues, script_histogram(text), len(graphemes(text))


def _check_record(line: str, ctx: _RecordContext) -> _Checked:
    """All checks on one annotation line that do not depend on other records."""
    try:
        raw = json.loads(line)
        rec: LineRecord | PageRecord | PageTextRecord = (
            LineRecord.model_validate(raw) if ctx.format == "strata-lines-jsonl"
            else PageTextRecord.model_validate(raw) if ctx.format == "strata-pagetext-jsonl"
            else PageRecord.model_validate(raw)
        )
    except (json.JSONDecodeError, ValidationError) as exc:
        return _Checked(invalid=str(exc)[:300])
    out = _Checked(id=rec.id, sha256=rec.sha256, width=rec.width)
    try:
        img_path = _join_image(ctx.root, rec.image)
    except InputRejected as exc:
        out.file_issues.append(("path_traversal", exc.message))
        return out
    if not img_path.is_file():
        out.file_issues.append(("image_missing", f"{rec.image} not found"))
        return out
    if ctx.verify_images:
        # Hash and decode the same bytes: one read per file, unless it is too large to hold in memory.
        data = img_path.read_bytes() if img_path.stat().st_size <= READ_ONCE_BYTES else None
        if (sha256_file(img_path) if data is None else sha256_bytes(data)) != rec.sha256:
            out.file_issues.append(("checksum_mismatch", f"{rec.image} sha256 mismatch"))
        hashes: dict[Path, int] = {}
        dims = _check_image(img_path, hashes, data)
        out.phash = hashes.get(img_path)
        if isinstance(dims, str):
            out.file_issues.append(("image_invalid", dims))
            return out
        if dims != (rec.width, rec.height):
            out.file_issues.append(("dimension_mismatch",
                                    f"declared {rec.width}x{rec.height}, actual {dims[0]}x{dims[1]}"))
    out.usable = True

    issues = out.content_issues
    texts: list[tuple[str, str | None]] = []
    if isinstance(rec, LineRecord):
        texts.append((rec.text, rec.language))
        if rec.language not in ctx.languages:
            issues.append(("language_undeclared", f"language {rec.language} not in manifest"))
    elif isinstance(rec, PageTextRecord):
        # Label hygiene per line, but language is a property of the *page*: real pages legitimately
        # carry Latin-only lines (roman page numbers, publisher lines, English titles). The page's own
        # script must dominate its letters (the importer's rule, ADR-0026).
        texts.extend((t, None) for t in rec.lines)
        out.languages.append(rec.language)
        expected = LANGUAGE_SCRIPTS.get(rec.language)
        page_hist = script_histogram(" ".join(rec.lines))
        if expected and page_hist and max(page_hist, key=lambda k: page_hist[k]) != expected:
            issues.append(("script_language_mismatch",
                           f"language {rec.language} but the page's dominant script is "
                           f"{max(page_hist, key=lambda k: page_hist[k])} ({sorted(page_hist)})"))
        if rec.language not in ctx.languages:
            issues.append(("language_undeclared", f"language {rec.language} not in manifest"))
    else:
        for k, region in enumerate(rec.regions):
            if region.text is not None:
                texts.append((region.text, region.language))
            pts = region.polygon
            if any(not (0 <= x <= rec.width and 0 <= y <= rec.height) for x, y in pts):
                issues.append(("polygon_out_of_bounds", f"region {k} outside page"))
            if abs(_polygon_area(pts)) < 1.0:
                issues.append(("polygon_degenerate", f"region {k} has ~zero area"))
    for text, lang in texts:
        label_issues, hist, n_graphemes = _text_facts(text, ctx.scripts)
        issues.extend(label_issues)
        if lang is not None:
            out.languages.append(lang)
            expected = LANGUAGE_SCRIPTS.get(lang)
            if expected and hist and expected not in hist:
                issues.append(("script_language_mismatch", f"language {lang} but text has scripts {sorted(hist)}"))
        for script, cnt in hist.items():
            out.scripts[script] += cnt
        out.graphemes += n_graphemes
        out.texts.append(text)
    for key in ctx.meta_keys:
        value = rec.meta.get(key)
        if value is None and key == "source_document":
            value = rec.meta.get("cluster")  # page and word sets store the book (scan file) as meta.cluster
        if value is not None:
            out.meta[key] = str(value)
    return out


def _check_records(lines: list[str], ctx: _RecordContext) -> list[_Checked]:
    return [_check_record(line, ctx) for line in lines]


def _init_worker() -> None:
    import cv2

    cv2.setNumThreads(1)
    threading.Thread(target=_exit_with_parent, daemon=True).start()


def _exit_with_parent() -> None:
    """A worker must not outlive a training process that was killed."""
    parent = multiprocessing.parent_process()
    if parent is not None:
        parent.join()
        os._exit(1)


def _checked_records(lines: Iterable[tuple[int, str]], ctx: _RecordContext, pool: ProcessPoolExecutor | None,
                     workers: int) -> Iterator[tuple[int, _Checked]]:
    """(line number, checked record) in file order. A worker failure is raised here, never skipped."""
    if pool is None:
        for lineno, line in lines:
            yield lineno, _check_record(line, ctx)
        return
    pending: deque[tuple[list[int], Future[list[_Checked]]]] = deque()
    source = iter(lines)
    while True:
        while len(pending) < 4 * workers and (chunk := list(itertools.islice(source, CHUNK_RECORDS))):
            pending.append(([n for n, _ in chunk], pool.submit(_check_records, [t for _, t in chunk], ctx)))
        if not pending:
            return
        numbers, future = pending.popleft()
        yield from zip(numbers, future.result(), strict=True)


def validate_dataset(
    manifest_path: str | Path,
    *,
    purpose: Purpose = "training-commercial",
    verify_images: bool = True,
    workers: int = 0,
) -> ValidationReport:
    """Validate a dataset. ``workers`` > 1 checks the records of a large dataset in that many processes; the report is
    the same as with one process. Callers that use it need an importable ``__main__`` (as for DataLoader workers)."""
    manifest_path = Path(manifest_path)
    report = ValidationReport(manifest_path=str(manifest_path), purpose=purpose)
    try:
        report.manifest_sha256 = sha256_file(manifest_path)
        manifest = load_manifest(manifest_path)
    except (ValidationFailed, OSError) as exc:
        report.add("error", "manifest_invalid", str(exc))
        return report
    report.dataset_id = manifest.dataset.id
    report.dataset_version = manifest.dataset.version

    decision = evaluate_license(manifest, purpose)
    report.license = decision.to_dict()
    for reason in decision.reasons:
        report.add("error", "license_rejected", reason)

    root = manifest_data_root(manifest_path, manifest)
    if not root.is_dir():
        report.add("error", "root_missing", "data root directory does not exist")
        return report

    if workers > 1 and sum(e.count for e in manifest.splits.values()) >= PARALLEL_MIN_RECORDS:
        pool = ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn"), initializer=_init_worker)
        try:
            _validate_records(manifest, root, report, verify_images, pool, workers)
        finally:
            pool.shutdown(cancel_futures=True)
    else:
        _validate_records(manifest, root, report, verify_images)
    return report


def _validate_records(manifest: DatasetManifest, root: Path, report: ValidationReport, verify_images: bool,
                      pool: ProcessPoolExecutor | None = None, workers: int = 0) -> None:
    _resolved_dir.cache_clear()  # directories may have changed since an earlier validation in this process
    ctx = _RecordContext(root, manifest.annotation.format, frozenset(manifest.languages), frozenset(manifest.scripts),
                         tuple(k for k in manifest.split_policy.isolate_by if k not in ("image", "text")),
                         verify_images)
    image_hash_split: dict[str, set[str]] = defaultdict(set)
    text_split: dict[str, set[str]] = defaultdict(set)
    meta_split: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    seen_ids: dict[str, str] = {}
    phash_keys: list[tuple[str, int]] = []  # ("split/id", hash) for near-duplicate detection
    text_items: list[tuple[str, str]] = []  # ("split/id#k", text) of long texts for near-duplicate text detection
    record_sha: dict[str, str] = {}
    lang_counts: dict[str, Counter] = defaultdict(Counter)
    script_counts: dict[str, Counter] = defaultdict(Counter)
    split_stats: dict[str, dict[str, Any]] = {}

    for split, entry in manifest.splits.items():
        try:
            ann_path = safe_join(root, entry.annotations)
        except InputRejected as exc:
            report.add("error", "path_traversal", exc.message, split)
            continue
        if not ann_path.is_file():
            report.add("error", "annotations_missing", f"{entry.annotations} not found", split)
            continue
        actual = sha256_file(ann_path)
        if actual != entry.sha256:
            report.add("error", "checksum_mismatch", f"{entry.annotations} sha256 mismatch", split)
        n = 0
        chars = 0
        grapheme_total = 0
        widths: list[int] = []
        with open(ann_path, encoding="utf-8") as fh:
            lines = ((lineno, line) for lineno, line in enumerate(fh, 1) if line.strip())
            for lineno, rec in _checked_records(lines, ctx, pool, workers):
                n += 1
                if rec.invalid is not None:
                    report.add("error", "record_invalid", f"line {lineno}: {rec.invalid}", split)
                    continue
                rid = rec.id
                if rid in seen_ids:
                    report.add("error", "duplicate_id", f"id also in split {seen_ids[rid]}", split, rid)
                seen_ids[rid] = split
                for code, message in rec.file_issues:
                    report.add("error", code, message, split, rid)
                if not rec.usable:
                    continue
                if rec.phash is not None:
                    phash_keys.append((f"{split}/{rid}", rec.phash))
                    record_sha[f"{split}/{rid}"] = rec.sha256
                if rec.sha256 in image_hash_split and split not in image_hash_split[rec.sha256]:
                    report.add("error", "leakage_image", "identical image appears in another split", split, rid)
                elif split in image_hash_split.get(rec.sha256, set()):
                    report.add("warning", "duplicate_image", "identical image repeated within split", split, rid)
                image_hash_split[rec.sha256].add(split)
                widths.append(rec.width)

                for code, message in rec.content_issues:
                    report.add("error", code, message, split, rid)
                for lang in rec.languages:
                    lang_counts[split][lang] += 1
                for script, cnt in rec.scripts.items():
                    script_counts[split][script] += cnt
                grapheme_total += rec.graphemes
                for text in rec.texts:
                    chars += len(text)
                    text_split[text].add(split)
                    if len(text) >= TEXT_MIN_CHARS:
                        text_items.append((f"{split}/{rid}#{len(text_items)}", text))
                for key, value in rec.meta.items():
                    meta_split[key][value].add(split)
        if n != entry.count:
            report.add("error", "count_mismatch", f"manifest declares {entry.count}, found {n}", split)
        if n == 0:
            report.add("error", "split_empty", "split has no records", split)
        split_stats[split] = {
            "records": n,
            "code_points": chars,
            "graphemes": grapheme_total,
            "mean_width": round(sum(widths) / len(widths), 1) if widths else 0,
            "languages": dict(lang_counts[split]),
            "scripts_code_points": dict(script_counts[split]),
        }

    # Leakage across splits.
    if "text" in manifest.split_policy.isolate_by:
        for _text, splits in text_split.items():
            if len(splits) > 1:
                report.add("error", "leakage_text", f"identical text in splits {sorted(splits)}")
    else:
        shared = sum(1 for s in text_split.values() if len(s) > 1)
        if shared:
            report.add("warning", "text_shared_across_splits", f"{shared} transcriptions occur in >1 split")
    for key in manifest.split_policy.isolate_by:
        if key not in ("image", "text") and len(manifest.splits) > 1 and key not in meta_split:
            report.add("warning", "isolation_unchecked", f"no record has {key}: overlap between splits is not checked")
    for meta_key, values in meta_split.items():
        for value, splits in values.items():
            if len(splits) > 1:
                report.add("error", f"leakage_{meta_key}", f"{meta_key}={value} occurs in splits {sorted(splits)}")

    near = _near_duplicates(report, phash_keys, record_sha)
    near_text = _near_duplicate_texts(report, text_items)

    for declared in manifest.languages:
        if not any(declared in c for c in lang_counts.values()):
            report.add("warning", "language_without_samples", f"declared language {declared} has no samples")
    for split in ("train", "validation", "test"):
        if split not in manifest.splits:
            report.add("warning", "split_absent", f"no {split} split declared")
    report.stats = {"splits": split_stats, "unique_images": len(image_hash_split), "unique_texts": len(text_split),
                    "near_duplicates": near, "near_duplicate_texts": near_text}
