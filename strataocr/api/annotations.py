"""Human annotations (corrections) of OCR pages and their export as a dataset (T-035, ADR-0022).

Rules:
- Annotation content is **untrusted input**: strict schema (``extra=forbid``), bounded sizes and counts, finite
  in-page coordinates, NFC text without control characters, known languages and categories, unique ids, and
  table cells that tile their grid exactly.
- Corrections **never enter training automatically**. An export is an explicit admin action that only includes
  approved annotations, writes a ``strata-pages-jsonl`` dataset with full provenance, and marks the license
  ``UNVERIFIED``, so ``strataocr dataset validate`` blocks every training/evaluation purpose until a human
  records the license and consent evidence in the manifest.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import unicodedata
from datetime import UTC, date, datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from strataocr.core.errors import ValidationFailed
from strataocr.core.unicode import (
    LANGUAGE_SCRIPTS,
    SCRIPT_LANGUAGES,
    SUPPORTED_SCRIPTS,
    script_histogram,
    validate_label,
)

SCHEMA_VERSION = 1
MAX_REGIONS = 20_000
MAX_TABLES = 50
MAX_CELLS = 20_000
MAX_POLYGON_POINTS = 64
MAX_TEXT = 4_000
MAX_BODY_BYTES = 8 * 1024 * 1024
MAX_EXPORT_PAGES = 2_000
ID_RE = r"^[A-Za-z0-9_.-]{1,64}$"
CATEGORIES = frozenset({
    "title", "paragraph", "list", "table", "figure", "caption", "header", "footer", "footnote", "page_number", "form",
    "key", "value", "text", "table_cell", "stamp", "signature", "handwriting",
})
STATUSES = ("draft", "submitted", "approved", "rejected")
_WS = re.compile(r"\s+")


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class AnnRegion(_Strict):
    id: str = Field(pattern=ID_RE)
    level: Literal["word", "line", "block"]
    polygon: list[tuple[float, float]] = Field(min_length=3, max_length=MAX_POLYGON_POINTS)
    text: str | None = Field(None, max_length=MAX_TEXT)
    language: str | None = None
    category: str | None = None
    group: str | None = Field(None, pattern=ID_RE)
    order: int | None = Field(None, ge=0, le=1_000_000)
    ignore: bool = Field(False, description="illegible / do-not-care region (excluded from text metrics)")

    @field_validator("text")
    @classmethod
    def _text(cls, v: str | None) -> str | None:
        """Canonical label: NFC (ADR-0004), whitespace runs collapsed, trimmed; empty -> None. Then the *same*
        label rules the dataset validator applies, so anything that can be saved can also be exported."""
        if v is None:
            return None
        v = _WS.sub(" ", unicodedata.normalize("NFC", v)).strip()
        if not v:
            return None
        issues = validate_label(v)
        if issues:
            raise ValueError(f"text rejected: {issues[0].message}")
        bad = sorted(set(script_histogram(v)) - set(SUPPORTED_SCRIPTS))
        if bad:
            raise ValueError(f"text uses unsupported scripts {bad}; supported: {list(SUPPORTED_SCRIPTS)}")
        return v

    @field_validator("language")
    @classmethod
    def _language(cls, v: str | None) -> str | None:
        if v is not None and v not in LANGUAGE_SCRIPTS:
            raise ValueError(f"unknown language {v!r}; known: {sorted(LANGUAGE_SCRIPTS)}")
        return v

    @field_validator("category")
    @classmethod
    def _category(cls, v: str | None) -> str | None:
        if v is not None and v not in CATEGORIES:
            raise ValueError(f"unknown category {v!r}; allowed: {sorted(CATEGORIES)}")
        return v

    @field_validator("polygon")
    @classmethod
    def _finite(cls, v: list[tuple[float, float]]) -> list[tuple[float, float]]:
        if not all(math.isfinite(x) and math.isfinite(y) for x, y in v):
            raise ValueError("polygon coordinates must be finite numbers")
        pts = [(round(float(x), 2), round(float(y), 2)) for x, y in v]
        area = 0.5 * abs(sum(x0 * y1 - x1 * y0 for (x0, y0), (x1, y1) in zip(pts, pts[1:] + pts[:1], strict=True)))
        if area < 1.0:
            raise ValueError("polygon has (almost) zero area")
        return pts

    @model_validator(mode="after")
    def _language_matches_text(self) -> AnnRegion:
        if self.language and self.text:
            hist = script_histogram(self.text)
            if hist and LANGUAGE_SCRIPTS[self.language] not in hist:
                raise ValueError(f"region {self.id}: language {self.language} does not match the text's scripts "
                                 f"{sorted(hist)}")
        return self


class AnnCell(_Strict):
    row: int = Field(ge=0, le=999)
    col: int = Field(ge=0, le=999)
    row_span: int = Field(1, ge=1, le=1000)
    col_span: int = Field(1, ge=1, le=1000)
    region_id: str = Field(pattern=ID_RE, description="block-level region holding the cell polygon")


class AnnTable(_Strict):
    id: str = Field(pattern=r"^t\d{1,4}$")
    region_id: str | None = Field(None, pattern=ID_RE, description="the table's block region")
    n_rows: int = Field(ge=1, le=1000)
    n_cols: int = Field(ge=1, le=1000)
    cells: list[AnnCell] = Field(max_length=MAX_CELLS)

    @model_validator(mode="after")
    def _tiles(self) -> AnnTable:
        if self.n_rows * self.n_cols > 200_000:
            raise ValueError("table grid too large")
        cover: dict[tuple[int, int], int] = {}
        for c in self.cells:
            if c.row + c.row_span > self.n_rows or c.col + c.col_span > self.n_cols:
                raise ValueError(f"table {self.id}: cell ({c.row},{c.col}) extends beyond the grid")
            for r in range(c.row, c.row + c.row_span):
                for k in range(c.col, c.col + c.col_span):
                    if (r, k) in cover:
                        raise ValueError(f"table {self.id}: cells overlap at ({r},{k})")
                    cover[(r, k)] = 1
        if len(cover) != self.n_rows * self.n_cols:
            raise ValueError(f"table {self.id}: cells must cover the whole {self.n_rows}x{self.n_cols} grid")
        return self


class PageAnnotation(_Strict):
    schema_version: Literal[1] = 1
    width: int = Field(gt=0, le=100_000)
    height: int = Field(gt=0, le=100_000)
    regions: list[AnnRegion] = Field(max_length=MAX_REGIONS)
    tables: list[AnnTable] = Field(default_factory=list, max_length=MAX_TABLES)

    @model_validator(mode="after")
    def _consistency(self) -> PageAnnotation:
        ids = [r.id for r in self.regions]
        if len(ids) != len(set(ids)):
            raise ValueError("region ids must be unique")
        for r in self.regions:
            for x, y in r.polygon:
                if not (0 <= x <= self.width and 0 <= y <= self.height):
                    raise ValueError(f"region {r.id}: polygon point ({x}, {y}) is outside the page")
        by_id = {r.id: r for r in self.regions}
        tids = [t.id for t in self.tables]
        if len(tids) != len(set(tids)):
            raise ValueError("table ids must be unique")
        used: set[str] = set()
        for t in self.tables:
            for c in t.cells:
                reg = by_id.get(c.region_id)
                if reg is None or reg.level != "block":
                    raise ValueError(f"table {t.id}: cell region {c.region_id!r} must be an existing block region")
                if c.region_id in used:
                    raise ValueError(f"region {c.region_id!r} is used by more than one cell")
                used.add(c.region_id)
            if t.region_id is not None and t.region_id not in by_id:
                raise ValueError(f"table {t.id}: region {t.region_id!r} does not exist")
        return self


def parse_annotation(data: object) -> PageAnnotation:
    try:
        return PageAnnotation.model_validate(data)
    except Exception as exc:  # pydantic ValidationError -> safe, bounded message
        msg = str(exc)
        raise ValidationFailed(f"invalid annotation: {msg[:2000]}") from exc


def canonical_json(ann: PageAnnotation) -> bytes:
    return json.dumps(ann.model_dump(mode="json"), ensure_ascii=False, sort_keys=True,
                      separators=(",", ":")).encode("utf-8")


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def diff_stats(old: PageAnnotation | None, new: PageAnnotation) -> dict:
    """What changed between revisions (by region id): counts only, never text."""
    if old is None:
        return {"regions": len(new.regions), "tables": len(new.tables)}
    a, b = {r.id: r for r in old.regions}, {r.id: r for r in new.regions}
    common = a.keys() & b.keys()
    return {
        "added": len(b.keys() - a.keys()),
        "removed": len(a.keys() - b.keys()),
        "text_changed": sum(1 for k in common if a[k].text != b[k].text),
        "geometry_changed": sum(1 for k in common if a[k].polygon != b[k].polygon),
        "attributes_changed": sum(1 for k in common if (a[k].language, a[k].category, a[k].ignore, a[k].order,
                                                         a[k].group, a[k].level)
                                  != (b[k].language, b[k].category, b[k].ignore, b[k].order, b[k].group,
                                      b[k].level)),
        "tables_changed": int(old.tables != new.tables),
    }


def prefill_from_result(page: dict) -> PageAnnotation:
    """Seed an annotation from one page of an OCR result (model output to be corrected by a human)."""
    regions: list[dict] = []
    tables: list[dict] = []
    wn = 0
    w, h = float(page["width"]), float(page["height"])

    def clamp(poly) -> list[tuple[float, float]]:  # model polygons may poke a pixel past the page edge
        return [(min(max(float(x), 0.0), w), min(max(float(y), 0.0), h)) for x, y in poly]

    for bi, block in enumerate(page.get("blocks") or []):
        bid = f"b{bi}"
        cat = block.get("type") if block.get("type") in CATEGORIES else None
        regions.append({"id": bid, "level": "block", "polygon": clamp(block["polygon"]), "category": cat,
                        "order": block.get("reading_order"), "group": bid})
        for li, line in enumerate(block.get("lines") or []):
            gid = f"b{bi}-l{li}"
            regions.append({"id": gid, "level": "line", "polygon": clamp(line["polygon"]), "text": line.get("text"),
                            "group": gid})
            for word in line.get("words") or []:
                regions.append({"id": f"w{wn}", "level": "word", "polygon": clamp(word["polygon"]),
                                "text": word.get("text"), "group": gid})
                wn += 1
        t = block.get("table")
        if t and t.get("cells"):
            tid = f"t{len(tables)}"
            cells = []
            for ci, c in enumerate(t["cells"]):
                rid = f"{tid}-c{ci}"
                regions.append({"id": rid, "level": "block", "polygon": clamp(c["polygon"]), "text": c.get("text"),
                                "category": "table_cell", "group": tid})
                cells.append({"row": c["row"], "col": c["col"], "row_span": c.get("row_span", 1),
                              "col_span": c.get("col_span", 1), "region_id": rid})
            tables.append({"id": tid, "region_id": bid, "n_rows": t["n_rows"], "n_cols": t["n_cols"], "cells": cells})
    data = {"width": page["width"], "height": page["height"], "regions": regions, "tables": tables}
    try:
        return PageAnnotation.model_validate(data)
    except Exception:  # model tables that do not tile (should not happen) are dropped rather than failing
        data["tables"] = []
        return parse_annotation(data)


def page_record(ann: PageAnnotation, record_id: str, image: str, image_sha256: str, meta: dict) -> dict:
    """Export one annotation as a ``strata-pages-jsonl`` v1 record. Table cells use the generator's
    ``t<k>-r<r>-c<c>-rs<rs>-cs<cs>`` group convention so table tooling reads them unchanged."""
    cell_group: dict[str, str] = {}
    for t in ann.tables:
        for c in t.cells:
            cell_group[c.region_id] = f"{t.id}-r{c.row}-c{c.col}-rs{c.row_span}-cs{c.col_span}"
    regions = []
    for r in ann.regions:
        reg = {"polygon": [list(p) for p in r.polygon], "level": r.level, "text": r.text, "language": r.language,
               "ignore": r.ignore, "category": r.category, "group": r.group, "order": r.order}
        if r.id in cell_group:
            reg["category"], reg["group"] = "table_cell", cell_group[r.id]
        regions.append(reg)
    return {"id": record_id, "image": image, "sha256": image_sha256, "width": ann.width, "height": ann.height,
            "regions": regions, "meta": meta}


def content_languages_scripts(contents: list[PageAnnotation]) -> tuple[list[str], list[str], list[str]]:
    """(languages, scripts, limitations) to declare for exported content. Scripts are those actually present in
    the text plus those of annotated languages. Languages are the annotated ones; when none are annotated they are
    the *candidate* languages of the scripts present, and that is stated as a limitation (no language claim)."""
    langs = {r.language for a in contents for r in a.regions if r.language}
    text_scripts = {s for a in contents for r in a.regions if r.text for s in script_histogram(r.text)}
    limitations = []
    missing = sorted(s for s in text_scripts if not any(LANGUAGE_SCRIPTS[x] == s for x in langs))
    if missing:
        langs |= {x for s in missing for x in SCRIPT_LANGUAGES.get(s, [])}
        limitations.append(f"Languages for scripts {missing} were not annotated; the manifest lists their candidate "
                           "languages. This is not a language identification result.")
    if not langs:
        langs = {"en"}
        limitations.append("No transcriptions: the language field is a placeholder (geometry-only dataset).")
    scripts = sorted(text_scripts | {LANGUAGE_SCRIPTS[x] for x in langs})
    return sorted(langs), scripts, limitations


def export_manifest(dataset_id: str, version: str, description: str, split: str, count: int,
                    annotations_file: str, annotations_sha256: str, contents: list[PageAnnotation],
                    maintainer: str) -> dict:
    langs, scripts, extra_limits = content_languages_scripts(contents)
    return {
        "manifest_version": 1,
        "dataset": {"id": dataset_id, "name": f"StrataOCR human annotations [{dataset_id} {version}]",
                    "version": version, "description": description, "maintainer": maintainer,
                    "collection_date": date.today().isoformat()},
        "origin": {"type": "user_provided",
                   "source_description": "Pages uploaded to a StrataOCR server and corrected/approved by its users "
                                         "(see PROVENANCE.json for documents, revisions, authors and approvers).",
                   "source_url": None, "generator": "strataocr.api.annotations export v1"},
        # Fail closed: a human must record the rights to these documents before any use (ADR-0007, ADR-0022).
        "license": {"spdx": "UNVERIFIED", "license_url": None,
                    "evidence": None, "verified": False, "verified_by": None, "verified_on": None,
                    "commercial_use": "unknown", "redistribution": "unknown", "derivatives": "unknown",
                    "model_weights_redistribution": "unknown", "attribution_required": None,
                    "attribution_text": None, "components": []},
        "privacy": {"contains_personal_data": None, "consent_status": "unknown",
                    "notes": "Uploaded documents may contain personal data. Review before any use."},
        "tasks": ["detection", "recognition", "layout"],
        "languages": langs,
        "scripts": scripts,
        "annotation": {"format": "strata-pages-jsonl", "version": 1},
        "split_policy": {"description": "All exported pages are in one split chosen at export time; pages of one "
                                        "document never span splits.", "isolate_by": ["source_document"]},
        "root": ".",
        "splits": {split: {"annotations": annotations_file, "sha256": annotations_sha256, "count": count}},
        "notes": "Exported human corrections. Not usable for training or evaluation until the license, consent and "
                 "privacy fields are completed with evidence.",
        "known_limitations": ["Annotations start from model output; unreviewed regions may keep model errors.",
                              *extra_limits],
    }


def now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")
