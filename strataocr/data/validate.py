"""Dataset validation: schema, license, checksums, corruption, Unicode, geometry, splits, leakage.

The validator never mutates data. It produces a ValidationReport; ``passed`` is False whenever any
error was recorded. Training entry points must call ``validate_dataset`` and refuse to proceed on
failure (fail closed).
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from pydantic import ValidationError

from strataocr.core.errors import InputRejected, ValidationFailed
from strataocr.core.hashing import sha256_file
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


def _check_image(path: Path, hashes: dict[Path, int] | None = None) -> tuple[int, int] | str:
    """Return (width, height) or an error string. Guards against decompression bombs. With ``hashes``, also stores
    the image's perceptual hash (``strataocr.data.dedup.phash``) under ``path``."""
    try:
        with Image.open(path) as im:
            w, h = im.size
            if w * h > MAX_PIXELS or max(w, h) > MAX_SIDE:
                return f"image too large ({w}x{h})"
            im.verify()
        with Image.open(path) as im:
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


def _near_duplicates(report: ValidationReport, keys: list[tuple[str, int]], record_sha: dict[str, str]) -> dict:
    """Cross-split perceptual near-duplicates become warnings (a perceptual hash can match two different pages of one
    template, so a human decides); within-split ones are counted. Byte-identical images are ``leakage_image``."""
    from strataocr.data.dedup import MAX_HAMMING, near_duplicate_pairs

    if not keys:
        return {"method": "pHash-64", "checked": 0}
    pairs, skipped = near_duplicate_pairs(keys)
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


def validate_dataset(
    manifest_path: str | Path,
    *,
    purpose: Purpose = "training-commercial",
    verify_images: bool = True,
) -> ValidationReport:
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

    _validate_records(manifest, root, report, verify_images)
    return report


def _validate_records(manifest: DatasetManifest, root: Path, report: ValidationReport, verify_images: bool):
    is_lines = manifest.annotation.format == "strata-lines-jsonl"
    is_pagetext = manifest.annotation.format == "strata-pagetext-jsonl"
    allowed_scripts = set(manifest.scripts)
    image_hash_split: dict[str, set[str]] = defaultdict(set)
    text_split: dict[str, set[str]] = defaultdict(set)
    meta_split: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    seen_ids: dict[str, str] = {}
    phashes: dict[Path, int] = {}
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
            for lineno, line in enumerate(fh, 1):
                if not line.strip():
                    continue
                n += 1
                try:
                    raw = json.loads(line)
                    rec: LineRecord | PageRecord | PageTextRecord = (
                        LineRecord.model_validate(raw) if is_lines
                        else PageTextRecord.model_validate(raw) if is_pagetext
                        else PageRecord.model_validate(raw)
                    )
                except (json.JSONDecodeError, ValidationError) as exc:
                    report.add("error", "record_invalid", f"line {lineno}: {str(exc)[:300]}", split)
                    continue
                rid = rec.id
                if rid in seen_ids:
                    report.add("error", "duplicate_id", f"id also in split {seen_ids[rid]}", split, rid)
                seen_ids[rid] = split
                try:
                    img_path = safe_join(root, rec.image)
                except InputRejected as exc:
                    report.add("error", "path_traversal", exc.message, split, rid)
                    continue
                if not img_path.is_file():
                    report.add("error", "image_missing", f"{rec.image} not found", split, rid)
                    continue
                if verify_images:
                    if sha256_file(img_path) != rec.sha256:
                        report.add("error", "checksum_mismatch", f"{rec.image} sha256 mismatch", split, rid)
                    dims = _check_image(img_path, phashes)
                    if isinstance(dims, str):
                        report.add("error", "image_invalid", dims, split, rid)
                        continue
                    if img_path in phashes:
                        phash_keys.append((f"{split}/{rid}", phashes.pop(img_path)))
                        record_sha[f"{split}/{rid}"] = rec.sha256
                    if dims != (rec.width, rec.height):
                        report.add(
                            "error",
                            "dimension_mismatch",
                            f"declared {rec.width}x{rec.height}, actual {dims[0]}x{dims[1]}",
                            split,
                            rid,
                        )
                if rec.sha256 in image_hash_split and split not in image_hash_split[rec.sha256]:
                    report.add("error", "leakage_image", "identical image appears in another split", split, rid)
                elif split in image_hash_split.get(rec.sha256, set()):
                    report.add("warning", "duplicate_image", "identical image repeated within split", split, rid)
                image_hash_split[rec.sha256].add(split)
                widths.append(rec.width)

                texts: list[tuple[str, str | None]] = []
                if isinstance(rec, LineRecord):
                    texts.append((rec.text, rec.language))
                    if rec.language not in manifest.languages:
                        report.add(
                            "error", "language_undeclared", f"language {rec.language} not in manifest", split, rid
                        )
                elif isinstance(rec, PageTextRecord):
                    # Label hygiene per line, but language is a property of the *page*: real pages legitimately
                    # carry Latin-only lines (roman page numbers, publisher lines, English titles). The page's own
                    # script must dominate its letters (the importer's rule, ADR-0026).
                    texts.extend((line, None) for line in rec.lines)
                    lang_counts[split][rec.language] += 1
                    expected = LANGUAGE_SCRIPTS.get(rec.language)
                    page_hist = script_histogram(" ".join(rec.lines))
                    if expected and page_hist and max(page_hist, key=lambda k: page_hist[k]) != expected:
                        report.add("error", "script_language_mismatch",
                                   f"language {rec.language} but the page's dominant script is "
                                   f"{max(page_hist, key=lambda k: page_hist[k])} ({sorted(page_hist)})", split, rid)
                    if rec.language not in manifest.languages:
                        report.add(
                            "error", "language_undeclared", f"language {rec.language} not in manifest", split, rid
                        )
                else:
                    for k, region in enumerate(rec.regions):
                        if region.text is not None:
                            texts.append((region.text, region.language))
                        pts = region.polygon
                        if any(not (0 <= x <= rec.width and 0 <= y <= rec.height) for x, y in pts):
                            report.add("error", "polygon_out_of_bounds", f"region {k} outside page", split, rid)
                        if abs(_polygon_area(pts)) < 1.0:
                            report.add("error", "polygon_degenerate", f"region {k} has ~zero area", split, rid)
                for text, lang in texts:
                    for issue in validate_label(text, allowed_scripts=allowed_scripts):
                        report.add("error", f"label_{issue.code}", issue.message, split, rid)
                    if lang is not None:
                        lang_counts[split][lang] += 1
                        expected = LANGUAGE_SCRIPTS.get(lang)
                        hist = script_histogram(text)
                        if expected and hist and expected not in hist:
                            report.add(
                                "error",
                                "script_language_mismatch",
                                f"language {lang} but text has scripts {sorted(hist)}",
                                split,
                                rid,
                            )
                    for script, cnt in script_histogram(text).items():
                        script_counts[split][script] += cnt
                    chars += len(text)
                    grapheme_total += len(graphemes(text))
                    text_split[text].add(split)
                    if len(text) >= TEXT_MIN_CHARS:
                        text_items.append((f"{split}/{rid}#{len(text_items)}", text))
                for key in manifest.split_policy.isolate_by:
                    if key in ("image", "text"):
                        continue
                    value = rec.meta.get(key)
                    if value is not None:
                        meta_split[key][str(value)].add(split)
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
