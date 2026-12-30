"""Detector training set from real pages that have a transcription but no geometry (T-090 follow-up, ADR-0042).

Our own pipeline reads each page of a ``strata-pagetext-jsonl`` training set; ``page_boxes`` keeps the word boxes the
transcription confirms and marks everything doubtful as ``ignore``, which the detector's loss leaves out. The result is
a ``strata-pages-jsonl`` set. Pages keep their credits and their book (``meta.cluster``), splits stay book-disjoint, and
no book or running text of the evaluation set gets in. Images are hard links to the source pages, so the set takes
almost no disk space and stays valid when the source set is deleted.

A stopped run continues where it was: every finished page is one line of ``pages.jsonl`` in the partial directory.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import asdict
from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from strataocr.core.errors import StrataError, ValidationFailed
from strataocr.core.hashing import sha256_file
from strataocr.core.io import atomic_write_json, atomic_write_text, safe_join
from strataocr.core.unicode import LANGUAGE_SCRIPTS, script_histogram, validate_label
from strataocr.data.manifest import Region
from strataocr.data.page_alignment import CREDIT_FIELDS, evaluation_grams, page_ids, shares_text
from strataocr.data.page_boxes import LABEL_RULES, PageBoxes, page_regions
from strataocr.detection.geometry import polygon_area

if TYPE_CHECKING:
    from strataocr.pipeline.ocr import OCRPipeline, PipelineConfig

PUBLIC_DOMAIN = "public domain"
VALIDATION_SHARE = 50  # one validation page per 50 training pages: the detector trainer looks at 40 of them


def reader_config(**options: Any) -> PipelineConfig:
    """Pipeline settings for labelling: dandas keep the box the detector gave them. The served pipeline joins a danda
    to the word before it, across a gap as wide as a word space, and the detector should not learn that."""
    from strataocr.pipeline.ocr import pipeline_config_with

    try:
        return pipeline_config_with({"attach_dandas": False, **options})
    except ValueError as exc:
        raise ValidationFailed(str(exc)) from exc


def _key(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def pick_pages(rows: Sequence[dict[str, Any]], per_language: int | None) -> list[dict[str, Any]]:
    """Up to ``per_language`` pages of every language, one from each book in turn, so no book or language dominates.

    The languages take turns too: a run that is stopped early, or one shard, is still a fair sample."""
    books: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        books[row["language"]][str(row["meta"]["cluster"])].append(row)
    turns: list[tuple[int, str, dict[str, Any]]] = []
    for lang, by_book in books.items():
        ordered: list[tuple[int, str, dict[str, Any]]] = []
        for book, pages in by_book.items():
            pages.sort(key=lambda r: _key(str(r["id"])))
            ordered += [(n, _key(book), r) for n, r in enumerate(pages)]
        ordered.sort(key=lambda t: t[:2])
        turns += [(n, lang, r) for n, (_, _, r) in enumerate(ordered[:per_language])]
    turns.sort(key=lambda t: t[:2])
    return [r for _, _, r in turns]


def clean_region(region: Region, page_language: str) -> Region | None:
    """``region`` as the validator accepts it: without a label it would refuse, and None when it has no area."""
    if polygon_area(np.array(region.polygon)) < 1.0:
        return None
    text = region.text
    if text is None:
        return region if region.language is None else region.model_copy(update={"language": None})
    if validate_label(text, allowed_scripts={LANGUAGE_SCRIPTS[page_language], "Latin"}):
        return region.model_copy(update={"text": None, "language": None})  # the box is right, only the text is odd
    # an English word on an Indic page is an English word
    language = "en" if set(script_histogram(text)) == {"Latin"} else page_language
    return region.model_copy(update={"language": language})


def label_page(pipe: OCRPipeline, data: bytes, row: dict[str, Any]) -> PageBoxes:
    """Word boxes and ignore regions of one source page."""
    from strataocr.preprocessing.input import InputLimits, decode_image

    gray = decode_image(data, InputLimits())
    if gray.shape != (row["height"], row["width"]):
        return PageBoxes([], "size_mismatch")
    out = page_regions(pipe.process_bytes(data).pages[0], gray, row["lines"], row["language"])
    out.regions = [r for r in (clean_region(x, row["language"]) for x in out.regions) if r is not None]
    return out


def labelled_pages(manifest: Path) -> set[str]:
    """Ids of the pages an earlier detector set kept. Pages it rejected are missing: a later round tries them again."""
    from strataocr.data.manifest import load_manifest

    if load_manifest(manifest).annotation.format != "strata-pages-jsonl":  # a page-text set also names rejected pages
        raise ValidationFailed(f"{manifest} is not a set of labelled pages (label-pages)")
    return page_ids(manifest)


def _finished(path: Path) -> list[dict[str, Any]]:
    """Pages already done. A last line cut off by a crash is dropped."""
    if not path.exists():
        return []
    raw = path.read_bytes()
    whole = raw[:raw.rfind(b"\n") + 1]
    if whole != raw:
        atomic_write_text(path, whole.decode("utf-8"))
    return [json.loads(line) for line in whole.decode("utf-8").split("\n") if line]


def _same_run(stored: dict[str, Any], settings: dict[str, Any]) -> bool:
    """True when a run started with ``stored`` may continue with ``settings``. Optional pipeline stages that are off
    in both do not count, so a stage added to the pipeline since then stops the run only when it is on. Runs from before
    the checksums were stored are told apart by the versions of their readers alone."""
    from strataocr.pipeline.calibration import settings_in_use

    a, b = ({**s, "pipeline": settings_in_use(s["pipeline"])} for s in (stored, settings))
    return a == (b if "checksums" in a else {k: v for k, v in b.items() if k != "checksums"})


def _place(src: Path, dst: Path) -> None:
    """``dst`` as a hard link to ``src``; a copy where the file system has no links between the two."""
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copyfile(src, dst)


def _record(row: dict[str, Any], split: str, regions: Sequence[Region]) -> dict[str, Any]:
    meta = {"cluster": row["meta"]["cluster"], "language": row["language"],
            **{k: row["meta"].get(k) for k in CREDIT_FIELDS}}
    return {"id": row["id"], "image": f"images/{split}/{Path(row['image']).name}", "sha256": row["sha256"],
            "width": row["width"], "height": row["height"], "meta": meta,
            "regions": [r.model_dump(mode="json", exclude_defaults=True) for r in regions]}


def build_detector_pages(pages_manifest: Path, out: Path, pipe: OCRPipeline, dataset_id: str, version: str, *,
                         evaluation_manifest: Path, pages_per_language: int | None = None,
                         shard: tuple[int, int] = (0, 1), skip_manifests: Sequence[Path] = ()) -> Path:
    """Write a ``strata-pages-jsonl`` set of word boxes from a training page-text set. Rerun to continue a stopped run.

    ``pipe``: a pipeline with ``reader_config()``. ``pages_per_language``: training pages read per language (validation:
    one per 50); pages without good labels are left out afterwards. Pages that share running text with
    ``evaluation_manifest`` are dropped; a book of it is an error. ``skip_manifests``: earlier sets made by this
    function; the pages they kept are left out."""
    from strataocr.data.manifest import DatasetManifest, dump_manifest, load_manifest, manifest_data_root
    from strataocr.data.validate import validate_dataset
    from strataocr.data.wikisource import blocked_books, book_key

    src = load_manifest(pages_manifest)
    if src.annotation.format != "strata-pagetext-jsonl":
        raise ValidationFailed("page labelling needs a strata-pagetext-jsonl dataset")
    if out.exists():
        raise ValidationFailed(f"{out} exists; choose a new directory or version")
    readers = {k: v.version for k, v in (("recognizer", pipe.rec_ref), ("detector", pipe.det_ref)) if v}
    readers |= {k.removeprefix("recognizer_"): v.version for k, v in pipe.partner_refs.items()}
    checksums: dict[str, str | None] = {
        k: v.checkpoint_sha256 for k, v in (("recognizer", pipe.rec_ref), ("detector", pipe.det_ref)) if v}
    checksums |= {k: v.checkpoint_sha256 for k, v in pipe.partner_refs.items()}
    counts = pipe.word_counts_ref
    checksums |= {"layout": pipe.layout_sha256, "word_counts": counts.sha256 if counts is not None else None}
    # through JSON, so that it can be compared with the stored copy
    settings = json.loads(json.dumps({
        "source": sha256_file(pages_manifest), "evaluation": sha256_file(evaluation_manifest),
        "pages_per_language": pages_per_language, "shard": shard, "readers": readers, "checksums": checksums,
        "pipeline": asdict(pipe.cfg),
        "rules": LABEL_RULES, "skip": [sha256_file(m) for m in skip_manifests]}, default=str))
    part = out.parent / f".{out.name}.partial"
    part.mkdir(parents=True, exist_ok=True)
    if not (part / "settings.json").exists():
        if any(part.iterdir()):
            raise ValidationFailed(f"{part} holds files of something else; look at it and delete it")
        atomic_write_json(part / "settings.json", settings)
    elif not _same_run(json.loads((part / "settings.json").read_text("utf-8")), settings):
        raise ValidationFailed(f"{part} was started with other settings or models; delete it to start over")
    done = _finished(part / "pages.jsonl")
    root = manifest_data_root(pages_manifest, src)
    if any(sha256_file(safe_join(root, e.annotations)) != e.sha256 for e in src.splits.values()):
        raise ValidationFailed("the source pages do not match their manifest")
    if not (part / "source-checked").exists():  # takes minutes for a large set, so a continued run does not repeat it
        print(f"checking {pages_manifest}", flush=True)
        # images are checked when the new set is validated
        if "test" in src.splits or not validate_dataset(pages_manifest, purpose="training-commercial",
                                                        verify_images=False).passed:
            raise ValidationFailed("only a dataset that validates for training can be turned into detector pages")
        atomic_write_text(part / "source-checked", settings["source"])
    blocked, held_out = blocked_books(evaluation_manifest), evaluation_grams(evaluation_manifest)
    earlier = {pid for m in skip_manifests for pid in labelled_pages(m)}
    seen = {str(d["id"]) for d in done}
    with open(part / "pages.jsonl", "a", encoding="utf-8") as log:
        for split, entry in sorted(src.splits.items()):
            (part / "images" / split).mkdir(parents=True, exist_ok=True)
            rows = [json.loads(x) for x in safe_join(root, entry.annotations).read_text("utf-8").split("\n")
                    if x.strip()]
            for row in rows:
                if book_key(row["meta"]["scan_file"]) in blocked:
                    raise ValidationFailed(f"page {row['id']} is from a book of the evaluation set")
                if row["meta"].get("scan_license") != PUBLIC_DOMAIN:
                    raise ValidationFailed(f"page {row['id']}: the scan is not marked public domain")
            limit = pages_per_language
            if limit and split == "validation":
                limit = max(1, limit // VALIDATION_SHARE)
            picked = pick_pages([r for r in rows if r["id"] not in earlier], limit)[shard[0]::shard[1]]
            for n, row in enumerate(picked):
                if row["id"] in seen:
                    continue
                source = safe_join(root, row["image"])
                if shares_text(row["lines"], held_out):
                    boxes = PageBoxes([], "evaluation_text")
                else:
                    try:
                        boxes = label_page(pipe, source.read_bytes(), row)
                    except StrataError as exc:
                        boxes = PageBoxes([], type(exc).__name__)
                record = None
                if boxes.reason is None:
                    record = _record(row, split, boxes.regions)
                    _place(source, safe_join(part, record["image"]))
                item = {"id": row["id"], "split": split, "language": row["language"], "reason": boxes.reason,
                        "stats": dict(boxes.stats), "record": record}
                log.write(json.dumps(item, ensure_ascii=False, sort_keys=True) + "\n")
                log.flush()
                done.append(item)
                if n % 50 == 0:
                    print(f"{split} page {n}/{len(picked)}: {sum(d['record'] is not None for d in done)} pages kept",
                          flush=True)
    return _finish(part, out, src, done, dataset_id, version, readers, dump_manifest, DatasetManifest)


def summary(done: Sequence[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Per language: pages read and kept, why pages were left out, and what became of the transcribed words."""
    out: dict[str, dict[str, Any]] = {}
    for lang in sorted({d["language"] for d in done}):
        pages = [d for d in done if d["language"] == lang]
        words: Counter[str] = Counter()
        for d in pages:
            if d["record"] is not None:
                words.update(d["stats"])
        out[lang] = {"pages_read": len(pages), "pages_kept": sum(d["record"] is not None for d in pages),
                     "left_out": dict(sorted(Counter(d["reason"] for d in pages if d["reason"]).items())),
                     "words": dict(sorted(words.items()))}
    return out


def _finish(part: Path, out: Path, src: Any, done: list[dict[str, Any]], dataset_id: str, version: str,
            readers: dict[str, str], dump: Any, model: Any) -> Path:
    splits: dict[str, dict[str, Any]] = {}
    languages: set[str] = set()
    for split in sorted(src.splits):
        # fixed shuffled order: the first n records are then a fair sample of all languages and books
        records = sorted((d["record"] for d in done if d["split"] == split and d["record"] is not None),
                         key=lambda r: _key(str(r["id"])))
        if not records:
            shutil.rmtree(part / "images" / split, ignore_errors=True)
            continue
        languages |= {r["meta"]["language"] for r in records}
        languages |= {g["language"] for r in records for g in r["regions"] if g.get("language")}
        ann = part / f"{split}.jsonl"
        atomic_write_text(ann, "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in records))
        splits[split] = {"annotations": ann.name, "sha256": sha256_file(ann), "count": len(records)}
    if "train" not in splits:
        raise ValidationFailed(f"no training page got usable labels: {dict(Counter(d['reason'] for d in done))}")
    doc = src.model_dump(mode="json")
    doc["dataset"] |= {"id": dataset_id, "version": version, "collection_date": date.today().isoformat(),
                       "name": "Word boxes on real pages of public-domain books",
                       "description": f"Pages of {src.dataset.id} {src.dataset.version} with word boxes placed by "
                                      "StrataOCR and confirmed by the human transcription; everything unconfirmed is "
                                      "an ignore region (ADR-0042)."}
    doc["license"]["attribution_text"] = ("Transcriptions by Wikisource contributors (CC BY-SA 4.0); page, history and "
                                          "scan links per page in each record's meta.")
    doc["tasks"] = ["detection"]
    doc["annotation"] = {"format": "strata-pages-jsonl", "version": 1}
    doc["split_policy"] = {"description": "Book-disjoint (meta.cluster = scan file), as in the source pages.",
                           "isolate_by": ["image", "source_document"]}
    doc["root"] = "."
    doc["splits"] = splits
    doc["languages"] = sorted(languages)
    doc["scripts"] = sorted({LANGUAGE_SCRIPTS[x] for x in languages} | {"Latin"})
    doc["notes"] = json.dumps({"labels": summary(done), "readers": readers}, ensure_ascii=False)
    doc["known_limitations"] = [
        "Boxes come from our own detector, corrected where the transcription shows a word cut in pieces or two words "
        "joined: text it never finds is an ignore region, not a label.",
        "Drawings, ornaments and dirt the size of text are ignored too, so they give no negative examples.",
        "Pages our reader cannot follow are missing, so hard pages are under-represented.", "Old books only."]
    atomic_write_text(part / "manifest.yaml", dump(model.model_validate(doc)))
    for name in ("pages.jsonl", "settings.json", "source-checked"):
        (part / name).unlink()
    part.rename(out)
    return out / "manifest.yaml"
