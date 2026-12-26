"""Versioned dataset manifest schema (see docs/data-governance/dataset-manifest.md).

A manifest describes one dataset version: provenance, license evidence, privacy status,
languages/scripts/tasks, split policy and the annotation files with checksums. Annotation
records live in JSONL files referenced by the manifest.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from datetime import date
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from strataocr.core.errors import IntegrityError, ValidationFailed
from strataocr.core.hashing import sha256_bytes
from strataocr.core.io import safe_join
from strataocr.core.unicode import LANGUAGE_SCRIPTS, SUPPORTED_SCRIPTS

MANIFEST_VERSION = 1


class Permission(StrEnum):
    allowed = "allowed"
    prohibited = "prohibited"
    unknown = "unknown"


class OriginType(StrEnum):
    synthetic = "synthetic"
    public = "public"
    internal = "internal"
    user_provided = "user_provided"


class Task(StrEnum):
    recognition = "recognition"
    detection = "detection"
    handwriting = "handwriting"
    layout = "layout"
    table = "table"
    classification = "classification"
    key_value = "key_value"


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Origin(_Strict):
    type: OriginType
    source_description: str = Field(min_length=3)
    source_url: str | None = None
    generator: str | None = None  # e.g. "strataocr.synthetic 0.1.0" for synthetic data
    generator_config_sha256: str | None = None


class LicenseInfo(_Strict):
    spdx: str = Field(min_length=1, description="SPDX id, LicenseRef-*, or UNVERIFIED")
    license_url: str | None = None
    evidence: str | None = Field(default=None, description="Where/how the license was verified")
    verified: bool = False
    verified_by: str | None = None
    verified_on: date | None = None
    commercial_use: Permission = Permission.unknown
    redistribution: Permission = Permission.unknown
    derivatives: Permission = Permission.unknown
    model_weights_redistribution: Permission = Permission.unknown
    attribution_required: bool | None = None
    attribution_text: str | None = None
    components: list[str] = Field(
        default_factory=list,
        description="Licenses of embedded components (e.g. fonts, text sources) for synthetic data",
    )


class Privacy(_Strict):
    contains_personal_data: bool | None = None
    consent_status: Literal["not_applicable", "obtained", "unknown"] = "unknown"
    notes: str | None = None


IsolateKey = Literal["image", "text", "font", "writer", "template", "source_document"]


def _default_isolation() -> list[IsolateKey]:
    return ["image"]


class SplitPolicy(_Strict):
    description: str
    isolate_by: list[IsolateKey] = Field(default_factory=_default_isolation)


class SplitEntry(_Strict):
    annotations: str = Field(description="Path to JSONL annotation file, relative to the data root")
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    count: int = Field(ge=0)


class AnnotationFormat(_Strict):
    format: Literal["strata-lines-jsonl", "strata-pages-jsonl", "strata-pagetext-jsonl"]
    version: int = 1


class PageScoring(_Strict):
    """What page-level evaluation of a dataset version does in another way than for versions without this field."""

    drop_drawn_rules: bool = Field(default=False, description="words made only of three or more rule characters "
                                   "(such as ____ or ----) are left out of the reference and of the text read")


class DatasetInfo(_Strict):
    id: str = Field(pattern=r"^[a-z0-9][a-z0-9._-]{2,79}$")
    name: str
    version: str = Field(pattern=r"^\d+\.\d+\.\d+$")
    description: str
    maintainer: str
    collection_date: date | None = None


class DatasetManifest(_Strict):
    manifest_version: int = MANIFEST_VERSION
    dataset: DatasetInfo
    origin: Origin
    license: LicenseInfo
    privacy: Privacy
    tasks: list[Task] = Field(min_length=1)
    languages: list[str] = Field(min_length=1)
    scripts: list[str] = Field(min_length=1)
    annotation: AnnotationFormat
    split_policy: SplitPolicy
    root: str = Field(default=".", description="Data root, relative to the manifest file")
    splits: dict[str, SplitEntry] = Field(min_length=1)
    scoring: PageScoring | None = None
    notes: str | None = None
    known_limitations: list[str] = Field(default_factory=list)

    @field_validator("manifest_version")
    @classmethod
    def _version(cls, v: int) -> int:
        if v != MANIFEST_VERSION:
            raise ValueError(f"unsupported manifest_version {v}; expected {MANIFEST_VERSION}")
        return v

    @field_validator("splits")
    @classmethod
    def _split_names(cls, v: dict[str, SplitEntry]) -> dict[str, SplitEntry]:
        bad = sorted(set(v) - {"train", "validation", "test"})
        if bad:
            raise ValueError(f"unknown split names {bad}; allowed: train, validation, test")
        return v

    @field_validator("languages")
    @classmethod
    def _languages(cls, v: list[str]) -> list[str]:
        unknown = [lang for lang in v if lang not in LANGUAGE_SCRIPTS]
        if unknown:
            raise ValueError(f"unknown language codes {unknown}; known: {sorted(LANGUAGE_SCRIPTS)}")
        return v

    @field_validator("scripts")
    @classmethod
    def _scripts(cls, v: list[str]) -> list[str]:
        unknown = [s for s in v if s not in SUPPORTED_SCRIPTS]
        if unknown:
            raise ValueError(f"unknown scripts {unknown}; known: {list(SUPPORTED_SCRIPTS)}")
        return v

    @model_validator(mode="after")
    def _consistency(self) -> DatasetManifest:
        for lang in self.languages:
            if LANGUAGE_SCRIPTS[lang] not in self.scripts:
                raise ValueError(f"language {lang} uses script {LANGUAGE_SCRIPTS[lang]} not listed in scripts")
        return self


class LineRecord(_Strict):
    """One text-line sample (format strata-lines-jsonl v1)."""

    id: str = Field(min_length=1)
    image: str
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    text: str
    language: str
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    meta: dict = Field(default_factory=dict)


class Region(_Strict):
    polygon: list[tuple[float, float]] = Field(min_length=3)
    level: Literal["word", "line", "block"] = "line"
    text: str | None = None
    language: str | None = None
    ignore: bool = False
    category: str | None = Field(default=None, description="layout role, e.g. paragraph, title, table_cell, key")
    group: str | None = Field(default=None, description="grouping key, e.g. 'b3-l2' = block 3, line 2")
    order: int | None = Field(default=None, ge=0, description="reading order of block-level regions")


class IgnoreRegion(_Strict):
    """Print or writing on the scan that the reference does not have, for example the stamp of a library. Page-level
    evaluation does not score a line that is read there (ADR-0049)."""

    box: tuple[int, int, int, int] = Field(description="left, top, right, bottom in pixels of the page image")
    kind: str = Field(pattern=r"^[a-z][a-z_]{2,39}$", description="for example stamp, handwriting, picture")
    reason: str = Field(min_length=3, max_length=200)

    @field_validator("box")
    @classmethod
    def _box(cls, v: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
        if not (0 <= v[0] < v[2] and 0 <= v[1] < v[3]):
            raise ValueError(f"not a box (left, top, right, bottom): {v}")
        return v


class PageTextRecord(_Strict):
    """A page image with its full transcription and NO geometry (format strata-pagetext-jsonl v1).

    For real documents whose ground truth is proofread page text (e.g. Wikisource). Only page-level end-to-end
    evaluation may use it. Detection/recognition loaders refuse the format, so the text can never be mistaken for
    line or word geometry."""

    id: str = Field(min_length=1)
    image: str
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    language: str
    lines: list[str] = Field(min_length=1, description="transcription lines in reading order")
    ignore: list[IgnoreRegion] = Field(default_factory=list)
    meta: dict = Field(default_factory=dict, description="source, attribution, license evidence, cluster key")

    @model_validator(mode="after")
    def _regions_on_page(self) -> PageTextRecord:
        for r in self.ignore:
            if r.box[2] > self.width or r.box[3] > self.height:
                raise ValueError(f"ignore region {r.box} is not on the {self.width}x{self.height} page")
        return self


class PageRecord(_Strict):
    """One page sample with text regions (format strata-pages-jsonl v1)."""

    id: str = Field(min_length=1)
    image: str
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    regions: list[Region]
    meta: dict = Field(default_factory=dict)


def load_manifest(path: str | Path) -> DatasetManifest:
    path = Path(path)
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise ValidationFailed(f"cannot read manifest: {exc}") from exc
    if not isinstance(raw, dict):
        raise ValidationFailed("manifest must be a YAML mapping")
    try:
        return DatasetManifest.model_validate(raw)
    except Exception as exc:  # pydantic.ValidationError
        raise ValidationFailed(f"manifest schema invalid: {exc}") from exc


def manifest_data_root(manifest_path: str | Path, manifest: DatasetManifest) -> Path:
    return (Path(manifest_path).resolve().parent / manifest.root).resolve()


def annotation_rows(manifest_path: str | Path, split: str | None = None) -> Iterator[dict[str, Any]]:
    """The annotation rows of one split, or of every split. A file that does not match the manifest is refused: a guard
    that reads a damaged evaluation set would miss some of its books."""
    manifest = load_manifest(manifest_path)
    root = manifest_data_root(manifest_path, manifest)
    for name in manifest.splits if split is None else (split,):
        data = safe_join(root, manifest.splits[name].annotations).read_bytes()
        if sha256_bytes(data) != manifest.splits[name].sha256:
            raise IntegrityError(f"{manifest.dataset.id}: the {name} annotations do not match the manifest")
        # not splitlines(): JSON may hold U+2028, U+2029 or U+0085 inside a string
        yield from (json.loads(row) for row in data.decode("utf-8").split("\n") if row.strip())


def dump_manifest(manifest: DatasetManifest) -> str:
    unset = {"scoring"} if manifest.scoring is None else None  # manifests without it stay as they were, byte for byte
    return yaml.safe_dump(manifest.model_dump(mode="json", exclude=unset), sort_keys=False, allow_unicode=True)
