"""A new version of the Wikisource evaluation set with repaired references (ADR-0049).

The text of every page is made again from the import cache, so that a repair of the importer reaches pages imported
before it. Then the review file is applied: reference lines that are not printed on the page are removed, and print that
the reference does not have (the stamp of a library) becomes an ignore region. Pages, images, splits and their order
stay.

Nothing is downloaded, no model is run, and the source version is only read. The build stops before it writes anything
when
- the cache holds another revision of a page, or its text differs from the source version by more than added lines;
- a page was reviewed against another reference text, or the review names a page or a line that does not exist.
"""

from __future__ import annotations

import json
import shutil
from collections import Counter
from datetime import date
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from strataocr.core.errors import ValidationFailed
from strataocr.core.hashing import sha256_bytes, sha256_file
from strataocr.core.io import atomic_write_bytes, atomic_write_text, safe_join
from strataocr.data.manifest import (
    DatasetManifest,
    IgnoreRegion,
    PageScoring,
    PageTextRecord,
    annotation_rows,
    dump_manifest,
    load_manifest,
    manifest_data_root,
)
from strataocr.data.wikisource import WIKIS, WikiClient, editorial_names, rendered_page, site_info


class PageReview(BaseModel):
    """What a reviewer found when comparing the reference of one page with its scan."""

    model_config = ConfigDict(extra="forbid")

    lines_sha256: str = Field(pattern=r"^[0-9a-f]{64}$", description="``lines_sha256`` of the reviewed reference")
    ignore: list[IgnoreRegion] = Field(default_factory=list)
    remove_lines: list[int] = Field(default_factory=list, description="lines not printed on the page; 1 is the first")

    @field_validator("remove_lines")
    @classmethod
    def _numbers(cls, v: list[int]) -> list[int]:
        if len(set(v)) != len(v) or any(n < 1 for n in v):
            raise ValueError(f"line numbers start at 1 and are given once: {v}")
        return v


class ReferenceReview(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reviewed: date | None = None
    pages: dict[str, PageReview]


def lines_sha256(lines: list[str]) -> str:
    """Identity of a reference text: SHA-256 of its lines joined by newlines (UTF-8)."""
    return sha256_bytes("\n".join(lines).encode("utf-8"))


def load_reference_review(path: Path) -> tuple[dict[str, PageReview], str]:
    """({page id: review}, SHA-256 of the file)."""
    try:
        raw = path.read_bytes()
        return ReferenceReview.model_validate(yaml.safe_load(raw)).pages, sha256_bytes(raw)
    except (OSError, yaml.YAMLError, ValidationError) as exc:
        raise ValidationFailed(f"cannot use the reference review {path}: {exc}") from exc


def _added_lines(page: str, old: list[str], new: list[str]) -> list[str]:
    """The lines that ``new`` has and ``old`` has not. Any other difference is refused."""
    added, rest = [], list(old)
    for line in new:
        if rest and line == rest[0]:
            rest.pop(0)
        else:
            added.append(line)
    if rest:
        raise ValidationFailed(f"{page}: the text in the cache lacks or changes a line of the source version")
    return added


def _apply(page: str, lines: list[str], review: PageReview) -> tuple[list[str], list[str]]:
    """(lines that stay, lines removed by the review)."""
    if lines_sha256(lines) != review.lines_sha256:
        raise ValidationFailed(f"{page}: the reference text is not the one that was reviewed; review the page again")
    if max(review.remove_lines, default=0) > len(lines):
        raise ValidationFailed(f"{page}: the review removes line {max(review.remove_lines)} of {len(lines)}")
    drop = set(review.remove_lines)
    return ([x for n, x in enumerate(lines, 1) if n not in drop], [x for n, x in enumerate(lines, 1) if n in drop])


def repair_references(source: Path, out: Path, version: str, *, cache: Path, review: Path) -> Path:
    """Write ``version`` of the imported dataset ``source`` to the new directory ``out`` and return its manifest."""
    if out.exists() and any(out.iterdir()):
        raise ValidationFailed(f"{out} is not empty; choose a new directory")
    manifest = load_manifest(source)
    old = manifest.dataset.version
    if manifest.annotation.format != "strata-pagetext-jsonl" or manifest.scoring is not None or version == old:
        raise ValidationFailed("the source must be an imported page-text dataset, and the version a new one")
    root = manifest_data_root(source, manifest)
    reviews, review_sha = load_reference_review(review)
    waiting = dict(reviews)
    sites: dict[str, tuple[WikiClient, tuple[str, ...]]] = {}
    records: dict[str, list[dict[str, Any]]] = {}
    changes: dict[str, dict[str, Any]] = {}
    for split in manifest.splits:
        records[split] = []
        count: Counter[str] = Counter()
        kinds: Counter[str] = Counter()
        for row in annotation_rows(source, split):
            page, lang, meta = row["id"], row["language"], row["meta"]
            if lang not in sites:
                client = WikiClient(WIKIS[lang], cache / WIKIS[lang], offline=True)
                sites[lang] = client, editorial_names(site_info(client)["namespaces"])
            lines, revision = rendered_page(sites[lang][0], meta["page_title"], sites[lang][1])
            if revision != meta["revision_id"]:
                raise ValidationFailed(f"{page}: the cache holds revision {revision}, not {meta['revision_id']}")
            added = _added_lines(page, row["lines"], lines)
            removed: list[str] = []
            if page in waiting:
                found = waiting.pop(page)
                lines, removed = _apply(page, lines, found)
                row["ignore"] = [r.model_dump(mode="json") for r in found.ignore]
                kinds.update(r.kind for r in found.ignore)
                count["pages_reviewed"] += 1
            if added or removed:
                row["meta"] = meta | {"reference_changes": {"added": added, "removed": removed}}
            row["lines"] = lines
            try:
                PageTextRecord.model_validate(row)
            except ValidationError as exc:
                raise ValidationFailed(f"{page}: {exc}") from exc
            count.update(pages=1, lines_added=len(added), lines_removed=len(removed))
            records[split].append(row)
        changes[split] = {**{k: count[k] for k in ("pages", "lines_added", "pages_reviewed", "lines_removed")},
                          "ignore_regions": dict(sorted(kinds.items()))}
    if waiting:
        raise ValidationFailed(f"the review names pages that are not in the dataset: {', '.join(sorted(waiting)[:5])}")

    doc = manifest.model_dump(mode="json")
    for split, rows in records.items():
        for row in rows:
            target = safe_join(out, row["image"])
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(safe_join(root, row["image"]), target)
        data = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows).encode("utf-8")
        atomic_write_bytes(out / f"{split}.jsonl", data)
        doc["splits"][split] = {"annotations": f"{split}.jsonl", "sha256": sha256_bytes(data), "count": len(rows)}
    doc["root"] = "."
    doc["dataset"] |= {"version": version, "description": f"{manifest.dataset.description} Made from version {old} "
                       "with repaired references (ADR-0049; see the notes)."}
    doc["license"]["attribution_text"] = (
        f"{manifest.license.attribution_text or ''} Changed by StrataOCR: lines added to and removed from the "
        "transcription of a page are in its meta.reference_changes.").strip()
    doc["scoring"] = PageScoring(drop_drawn_rules=True).model_dump(mode="json")
    doc["notes"] = json.dumps({**json.loads(manifest.notes or "{}"), "repaired": {
        "from_version": old, "from_manifest_sha256": sha256_file(source), "review_sha256": review_sha,
        "splits": changes}}, ensure_ascii=False)
    doc["known_limitations"] += [
        f"Differs from version {old}: printed footnotes are in the reference, reviewed lines that are not printed are "
        "removed, words read in an ignore region are not scored, and drawn rules are not scored. Scores of the two "
        "versions are not comparable.",
        *(f"The {split} split has no reviewed pages and no ignore regions: only the importer repair changed it."
          for split, c in changes.items() if not c["pages_reviewed"])]
    path = out / "manifest.yaml"
    atomic_write_text(path, dump_manifest(DatasetManifest.model_validate(doc)))
    return path
