"""Page-level end-to-end evaluation on real documents with page-text ground truth (T-016, ADR-0026).

The full product pipeline (detector -> recognizer -> layout -> reading order, as served) reads each page; its
reading-order page text (the same text the TXT export returns) is compared with the proofread transcription.

Metrics (strict mode: NFC, whitespace collapsed, lines joined with single spaces on both sides):
- ``cer`` / ``ger`` / ``aer`` / ``wer``: edit distance over the whole page in code points, grapheme clusters, aksaras
  (the headline Indic unit, spec v2 §13.1) and words, so reading-order mistakes count as errors;
- ``word_recall`` / ``word_precision``: multiset overlap of words, order-free. It separates "did not read it" from
  "read it in another order" and from text the transcription omits (running headers, page numbers);
- per language with **book-clustered** 95% bootstrap intervals (all pages of a scan are one cluster).

Robustness (spec v2 §23.4 "robustness report", REQ-OCR-008): with ``rotate_deg`` every page is rotated by that angle
(counter-clockwise, canvas expanded, white fill) before the pipeline reads it. Pages carry the pipeline's skew estimate;
a rotated run also reports the deskew error ``|estimate + rotate_deg|`` (the pipeline estimates -angle for a page
rotated counter-clockwise by angle). Real scans carry their own small skew, visible in the unrotated report's
``skew_estimate`` values. Compare a rotated report with the unrotated one with ``compare-pages`` (same pages).

Reports are written to ``benchmarks/reports/real/`` and, for release gates M5/P8, to ``evaluations/e2e/`` of the
detector and recognizer artifacts used (a subdirectory, so per-model report readers are not confused).

What a dataset version asks for (ADR-0049): recognised words whose centre lies in an ``ignore`` region of a page are not
scored (the report also has the score of all words), and with ``scoring.drop_drawn_rules`` words made only of rule
characters count on neither side. Every other dataset version is scored as before.

What was read is stored in ``<artifacts>/page-texts/<report name>.jsonl.gz``. ``rescore_pages`` scores such a file
against another version of the same dataset without a model.
"""

from __future__ import annotations

import gzip
import json
import math
import re
import time
import zlib
from collections import Counter
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from strataocr.core.errors import LicenseRejected, ValidationFailed
from strataocr.core.io import atomic_write_bytes, atomic_write_json, safe_join
from strataocr.evaluation.metrics import clustered_breakdown, pair_counts

if TYPE_CHECKING:
    from strataocr.data.manifest import DatasetManifest, PageTextRecord
    from strataocr.pipeline.schema import Page

REPORT_VERSION = "e2e-page-1"
PAGE_TEXTS_FORMAT = "strata-page-texts-1"
REPORT_DIR = "benchmarks/reports/real"
_DRAWN_RULE = re.compile(r"[_=\-\u2013\u2014\u2500-\u257f]{3,}")  # hyphen, en and em dash, box drawing


def _page_string(lines: list[str] | str, drop_rules: bool = False) -> str:
    from strataocr.core.unicode import normalize

    text = " ".join(lines) if isinstance(lines, list) else lines
    return " ".join(w for w in normalize(text).split() if not (drop_rules and _DRAWN_RULE.fullmatch(w)))


def _word_overlap(ref: str, hyp: str) -> tuple[int, int, int]:
    r, h = Counter(ref.split()), Counter(hyp.split())
    return sum((r & h).values()), sum(r.values()), sum(h.values())


def _page_records(manifest_path: Path, split: str) -> tuple[DatasetManifest, Path, list[PageTextRecord]]:
    """(manifest, data root, records of the split) of a page-text dataset that validates for evaluation."""
    from strataocr.data.manifest import PageTextRecord, load_manifest, manifest_data_root
    from strataocr.data.validate import validate_dataset

    manifest = load_manifest(manifest_path)
    if manifest.annotation.format != "strata-pagetext-jsonl":
        raise ValidationFailed("page-level evaluation needs a strata-pagetext-jsonl dataset")
    if split not in manifest.splits:
        raise ValidationFailed(f"split {split!r} not in the dataset")
    vr = validate_dataset(manifest_path, purpose="evaluation")
    if not vr.passed:
        raise LicenseRejected("dataset does not validate for evaluation: "
                              + "; ".join(f"{i.code}: {i.message}" for i in vr.errors[:5]))
    root = manifest_data_root(manifest_path, manifest)
    return manifest, root, [
        PageTextRecord.model_validate(json.loads(line))
        for line in safe_join(root, manifest.splits[split].annotations).read_text(encoding="utf-8").split("\n")
        if line.strip()]


def _dataset_ref(manifest_path: Path, manifest: DatasetManifest, split: str) -> dict[str, Any]:
    from strataocr.core.hashing import sha256_file

    return {"id": manifest.dataset.id, "version": manifest.dataset.version,
            "origin": manifest.origin.type.value, "license": manifest.license.spdx,
            "manifest_sha256": sha256_file(manifest_path),
            "split_annotations_sha256": manifest.splits[split].sha256}


def evaluate_pages(manifest_path: str | Path, split: str = "test", *, artifacts: str | Path = "artifacts",
                   device: str = "auto", max_pages: int | None = None, write_report: bool = True,
                   out_dir: str | Path = REPORT_DIR, recognizer_ref: str | None = None,
                   detector_ref: str | None = None, label: str | None = None, layout_ref: str | None = None,
                   pipeline_options: dict[str, Any] | None = None, rotate_deg: float | None = None,
                   profile: str = "balanced", partner_ref: str | Sequence[str] | None = None) -> dict:
    """Evaluate the served pipeline (active models, or ``recognizer_ref``/``detector_ref``: a registered version or an
    artifact directory) on a page-text split. With a ``label`` the report name gets ``-<label>``; reports for models
    that are not registered are written only to ``out_dir`` (never into an artifact's evaluations).
    ``pipeline_options`` override PipelineConfig fields (an experiment: such reports, like candidate reports, never go
    into an artifact's evaluations, because they do not measure the served configuration). ``partner_ref``: one
    recognizer that reads along, or several, in place of the active ones. A ``profile`` other than
    the default (spec v2 §14.2) gets a ``-<profile>`` report name and is likewise never written there."""
    from strataocr.core.device import detect_device
    from strataocr.core.env import git_commit, runtime_versions
    from strataocr.pipeline.ocr import OCRPipeline, pipeline_config_with

    manifest_path = Path(manifest_path)
    manifest, root, recs = _page_records(manifest_path, split)
    if max_pages:
        recs = recs[:max_pages]

    from strataocr.pipeline.profiles import DEFAULT_PROFILE, profile_config

    try:  # explicit options apply on top of the profile's settings
        config = pipeline_config_with(pipeline_options, profile_config(profile))
    except ValueError as e:
        raise ValidationFailed(str(e)) from e
    pipe = OCRPipeline.from_registry(artifacts, device=device, recognizer_ref=recognizer_ref,
                                     detector_ref=detector_ref, layout_ref=layout_ref, config=config,
                                     partner_ref=partner_ref)
    if partner_ref is not None and not isinstance(partner_ref, str):  # for the report: one is named like before
        partner_ref = list(partner_ref) if len(partner_ref) > 1 else (*partner_ref, None)[0]
    if rotate_deg is not None and not -45 <= rotate_deg <= 45:
        raise ValidationFailed("rotate_deg must be within [-45, 45]")
    readings: list[dict[str, Any]] = []
    timings: list[float] = []
    for r in recs:
        data = safe_join(root, r.image).read_bytes()
        if rotate_deg:
            data = _rotated_png(data, rotate_deg)
        t0 = time.perf_counter()
        result = pipe.process_bytes(data, filename=r.id)
        timings.append(time.perf_counter() - t0)
        readings.append(_reading(r, result.pages[0]))
    scores = _score(manifest, recs, readings, rotate_deg)
    models = {f: {"version": m.version, "checkpoint_sha256": m.checkpoint_sha256, "status": m.status}
              for f, m in (("detector", pipe.det_ref), ("recognizer", pipe.rec_ref),
                           *pipe.partner_refs.items(), ("layout", pipe.layout_ref))
              if m is not None}
    report = {
        "report_version": REPORT_VERSION, "task": "e2e_page", "created_at": datetime.now(UTC).isoformat(),
        "models": models,
        "model_refs": {"recognizer": recognizer_ref, "detector": detector_ref, "layout": layout_ref,
                       "recognizer_partner": partner_ref},  # None = active
        "language_model": {"lm_weight": pipe.cfg.lm_weight, "word_counts": pipe.cfg.word_counts or None,  # as used
                           "lm_letters": (pipe.cfg.word_counts and pipe.cfg.lm_letters) or None},
        "profile": profile,  # spec v2 §14.2; release decisions use the default (balanced)
        "pipeline_options": dict(sorted((pipeline_options or {}).items())),  # {} = the served default configuration
        "perturbation": ({"rotate_deg": rotate_deg, "direction": "counter-clockwise", "canvas": "expanded",
                          "fill": "white", "resample": "bicubic"} if rotate_deg else None),
        "dataset": _dataset_ref(manifest_path, manifest, split), "split": split,
        "hardware": detect_device(device).to_dict(), "runtime": runtime_versions(),
        "evaluator_git_commit": git_commit(),
        "performance": {"seconds_per_page_p50": round(sorted(timings)[len(timings) // 2], 3) if timings else None,
                        "total_seconds": round(sum(timings), 1)},
        **scores,
    }
    if write_report:
        name = (f"{manifest.dataset.id}-{manifest.dataset.version}-{split}" + (f"-{label}" if label else "")
                + (f"-{profile}" if profile != DEFAULT_PROFILE else "")
                + (f"-rot{rotate_deg:+g}" if rotate_deg else ""))
        _write_page_texts(Path(artifacts) / "page-texts" / f"{name}.jsonl.gz",
                          {"format": PAGE_TEXTS_FORMAT, "report_name": name,
                           "report": {k: v for k, v in report.items() if k not in scores}}, readings)
        atomic_write_json(Path(out_dir) / f"{name}.json", report)
        from strataocr.registry.registry import ModelRegistry

        reg = ModelRegistry(artifacts)
        served = not pipeline_options and not rotate_deg and profile == DEFAULT_PROFILE and layout_ref is None \
            and not partner_ref
        for fam_ref in (pipe.det_ref, pipe.rec_ref) if served else ():
            if fam_ref is None or fam_ref.status == "unregistered":
                continue
            entry = reg.get(fam_ref.family, fam_ref.version)
            if entry is None:
                continue
            art = Path(entry["artifact_dir"])
            atomic_write_json(art / "evaluations" / "e2e" / f"{name}.json",
                              {k: v for k, v in report.items() if k != "per_page"})
    return report


def _reading(record: PageTextRecord, page: Page) -> dict[str, Any]:
    """What is kept of a page: all that ``_score`` needs."""
    return {"id": record.id, "image_sha256": record.sha256, "width": page.width, "height": page.height,
            "text": page.text or "",
            "lines": [{"text": x.text, "polygon": x.polygon, "score": x.score,
                       "words": [{"text": w.text, "polygon": w.polygon, "score": w.score} for w in x.words]}
                      for b in page.blocks for x in b.lines],
            "page_error": page.error.code if page.error else None,
            "warnings": sorted({w.code for w in page.warnings})[:10],
            "skew_estimate": page.quality.skew_degrees if not page.error else None}


def _in_ignore_region(polygon: Sequence[Sequence[float]], record: PageTextRecord, reading: dict[str, Any],
                      rotate_deg: float | None) -> bool:
    x, y = (sum(p[k] for p in polygon) / len(polygon) for k in (0, 1))
    if rotate_deg:  # back to the pixels of the dataset's image: ``_rotated_png`` turns a page about its centre
        a = math.radians(rotate_deg)
        dx, dy = x - reading["width"] / 2, y - reading["height"] / 2
        x = record.width / 2 + math.cos(a) * dx - math.sin(a) * dy
        y = record.height / 2 + math.sin(a) * dx + math.cos(a) * dy
    return any(r.box[0] <= x <= r.box[2] and r.box[1] <= y <= r.box[3] for r in record.ignore)


def _outside_regions(record: PageTextRecord, reading: dict[str, Any],
                     rotate_deg: float | None) -> tuple[list[str], int]:
    """(text of every line without the words in an ignore region, number of words left out). Word by word, because a
    region can cover a part of a line: a sentence that the transcriber skipped."""
    kept, ignored = [], 0
    for line in reading["lines"]:
        words = line["words"] or [line]
        left = [w["text"] for w in words if not _in_ignore_region(w["polygon"], record, reading, rotate_deg)]
        ignored += len(words) - len(left)
        kept.append(" ".join(left))
    return kept, ignored


def _counts(ref: str, hyp: str) -> dict[str, int]:
    matched, n_ref, n_hyp = _word_overlap(ref, hyp)
    return {**pair_counts(ref, hyp), "words_matched": matched, "ref_words": n_ref, "hyp_words": n_hyp}


def _metrics(per_page: list[dict[str, Any]]) -> dict[str, Any]:
    """Overall numbers and numbers per language with their intervals over books."""
    def agg(items: list[dict[str, Any]]) -> dict[str, Any]:
        s = {k: sum(p[k] for p in items) for k in ("char_err", "chars", "graph_err", "graphs", "aks_err", "aks",
                                                    "word_err", "words", "words_matched", "ref_words", "hyp_words",
                                                    "exact")}
        return {"pages": len(items), "clusters": len({p["cluster"] for p in items}),
                "cer": round(s["char_err"] / s["chars"], 6) if s["chars"] else None,
                "ger": round(s["graph_err"] / s["graphs"], 6) if s["graphs"] else None,
                "aer": round(s["aks_err"] / s["aks"], 6) if s["aks"] else None,
                "wer": round(s["word_err"] / s["words"], 6) if s["words"] else None,
                "word_recall": round(s["words_matched"] / s["ref_words"], 6) if s["ref_words"] else None,
                "word_precision": round(s["words_matched"] / s["hyp_words"], 6) if s["hyp_words"] else None,
                "pages_failed": sum(1 for p in items if p["page_error"]), "chars": s["chars"]}

    by_lang: dict[str, dict[str, Any]] = {lang: agg([p for p in per_page if p["language"] == lang])
               for lang in sorted({p["language"] for p in per_page})}
    uncertainty = clustered_breakdown([{"group": p["language"], **{k: p[k] for k in (
        "cluster", "char_err", "chars", "graph_err", "graphs", "aks_err", "aks")}} for p in per_page])
    for lang, u in uncertainty.items():
        by_lang[lang] |= {"cer_ci95": u["cer_ci95"], "ger_ci95": u["ger_ci95"], "aer_ci95": u["aer_ci95"],
                          "comparable": u["comparable"]}
    return {"overall": agg(per_page), "by_language": by_lang}


def _score(manifest: DatasetManifest, recs: list[PageTextRecord], readings: list[dict[str, Any]],
           rotate_deg: float | None) -> dict[str, Any]:
    """Every part of a page report that follows from the references and from what was read."""
    drop_rules = manifest.scoring is not None and manifest.scoring.drop_drawn_rules
    regions = [g for r in recs for g in r.ignore]
    per_page: list[dict[str, Any]] = []
    all_words: list[dict[str, Any]] = []  # the same rows, scored without the ignore regions
    for r, read in zip(recs, readings, strict=True):
        ref, skew = _page_string(r.lines, drop_rules), read["skew_estimate"]
        kept, ignored = _outside_regions(r, read, rotate_deg) if r.ignore else ([], 0)
        row = {"id": r.id, "language": r.language, "cluster": str(r.meta.get("cluster") or r.id),
               **_counts(ref, _page_string(read["text"], drop_rules)), "page_error": read["page_error"],
               "warnings": read["warnings"], "skew_estimate": skew,
               **({"skew_error": round(abs(skew + rotate_deg), 3) if skew is not None else None}
                  if rotate_deg else {}),
               **({"words_ignored": ignored} if regions else {})}
        all_words.append(row)
        per_page.append(row | _counts(ref, _page_string(kept, drop_rules)) if ignored else row)
    metrics = _metrics(per_page)
    few = [k for k, v in metrics["by_language"].items() if not v["comparable"]]
    out: dict[str, Any] = {
        "samples": len(per_page),
        "methodology": {
            "pipeline": "OCRPipeline.from_registry (active models, default config: orientation, deskew, layout, "
                        "reading order, script-consistent greedy decoding)",
            "normalization": "NFC; whitespace collapsed; reference lines joined with single spaces; hypothesis = "
                             "the page text in reading order (TXT export)",
            "cer": "Levenshtein over the whole page string (reading-order errors count); GER over grapheme "
                   "clusters, AER over aksaras (strataocr.core.aksara, UCD 15.1 Indic_Syllabic_Category)",
            "word_overlap": "multiset intersection of whitespace tokens (order-free)",
            "uncertainty": "percentile bootstrap over books (meta.cluster), 95%, 2000 resamples",
        },
        "metrics": metrics,
        "skew": _skew_summary(per_page, rotate_deg),
        "limitations": [
            "Real scanned books (Wikisource, mostly older typography): not representative of forms, receipts, "
            "invoices or photographs.",
            "Transcriptions can omit running headers/page numbers and join hyphenated words; strict CER counts "
            "those as errors, word recall does not penalise extra recognised text.",
            *([f"Too few books to compare: {', '.join(few)}"] if few else []),
        ],
        "per_page": per_page,
    }
    if drop_rules:
        out["methodology"]["drawn_rules"] = (
            "words made only of three or more rule characters (_ - = en dash, em dash, box drawing) are left out of "
            "the reference and of the hypothesis")
    if regions:
        out["methodology"]["ignore_regions"] = (
            "metrics and per_page: recognised words whose centre lies in an ignore region of the dataset are not "
            "scored; metrics_without_ignore_regions: every recognised word is scored")
        out["ignore_regions"] = {"pages": sum(bool(r.ignore) for r in recs), "regions": len(regions),
                                 "by_kind": dict(sorted(Counter(g.kind for g in regions).items())),
                                 "words_ignored": sum(p["words_ignored"] for p in per_page)}
        out["metrics_without_ignore_regions"] = _metrics(all_words)
    return out


def _write_page_texts(path: Path, header: dict[str, Any], readings: list[dict[str, Any]]) -> None:
    rows = "".join(json.dumps(x, ensure_ascii=False, sort_keys=True, default=str) + "\n" for x in (header, *readings))
    atomic_write_bytes(path, gzip.compress(rows.encode("utf-8"), mtime=0))


def rescore_pages(page_texts: str | Path, manifest_path: str | Path, *, write_report: bool = True,
                  out_dir: str | Path = REPORT_DIR) -> dict:
    """Score what ``evaluate_pages`` stored in ``page_texts`` against a version of the same dataset, without a model.
    The report has the same format; ``rescored`` names the reading. It gets ``-rescored`` in its name and is never
    written to a model's evaluations, which release gates read."""
    from strataocr.core.env import git_commit
    from strataocr.core.hashing import sha256_bytes

    manifest_path = Path(manifest_path)
    try:
        raw = Path(page_texts).read_bytes()
        header, *readings = (json.loads(x) for x in gzip.decompress(raw).decode("utf-8").split("\n") if x)
        if header["format"] != PAGE_TEXTS_FORMAT:
            raise ValueError(f"unknown format {header['format']!r}")
    except (OSError, EOFError, zlib.error, ValueError, KeyError, TypeError) as exc:
        raise ValidationFailed(f"{page_texts} is not a file of page texts: {exc}") from exc
    source = header["report"]
    read_from, split = source["dataset"], source["split"]
    manifest, _, recs = _page_records(manifest_path, split)
    by_id = {r.id: r for r in recs}
    if manifest.dataset.id != read_from["id"] or any(
            x["id"] not in by_id or by_id[x["id"]].sha256 != x["image_sha256"] for x in readings):
        raise ValidationFailed("the page texts were not read from the pages of this dataset and split")
    report = source | {
        "created_at": datetime.now(UTC).isoformat(), "dataset": _dataset_ref(manifest_path, manifest, split),
        "evaluator_git_commit": git_commit(),
        "rescored": {"page_texts": Path(page_texts).name, "page_texts_sha256": sha256_bytes(raw),
                     "report_name": header["report_name"], "report_created_at": source["created_at"],
                     "evaluator_git_commit": source["evaluator_git_commit"], "dataset": read_from,
                     "pages_not_read": len(recs) - len(readings)},
        **_score(manifest, [by_id[x["id"]] for x in readings], readings,
                 (source["perturbation"] or {}).get("rotate_deg")),
    }
    if write_report:
        suffix = header["report_name"].removeprefix(f"{read_from['id']}-{read_from['version']}-{split}")
        name = f"{manifest.dataset.id}-{manifest.dataset.version}-{split}{suffix}-rescored"
        atomic_write_json(Path(out_dir) / f"{name}.json", report)
    return report


def _rotated_png(data: bytes, angle: float) -> bytes:
    """A dataset page (trusted local file) rotated counter-clockwise by ``angle`` degrees, expanded white canvas."""
    import io

    from PIL import Image

    with Image.open(io.BytesIO(data)) as im:
        gray = im.convert("L")
    rot = gray.rotate(angle, resample=Image.Resampling.BICUBIC, expand=True, fillcolor=255)
    buf = io.BytesIO()
    rot.save(buf, format="PNG")
    return buf.getvalue()


def _skew_summary(per_page: list[dict[str, Any]], rotate_deg: float | None) -> dict[str, Any]:
    import numpy as np

    est = np.array([abs(p["skew_estimate"]) for p in per_page if p.get("skew_estimate") is not None])
    out: dict[str, Any] = {"pages": int(len(est)),
                           "abs_estimate_p50": round(float(np.percentile(est, 50)), 3) if len(est) else None,
                           "abs_estimate_p95": round(float(np.percentile(est, 95)), 3) if len(est) else None}
    if rotate_deg:
        err = np.array([p["skew_error"] for p in per_page if p.get("skew_error") is not None])
        if len(err):
            out |= {"rotate_deg": rotate_deg, "error_p50": round(float(np.percentile(err, 50)), 3),
                    "error_p95": round(float(np.percentile(err, 95)), 3), "error_max": round(float(err.max()), 3),
                    "within_1deg": round(float((err <= 1.0).mean()), 4),
                    "within_2deg": round(float((err <= 2.0).mean()), 4)}
    return out


def _book_rows(report: dict, language: str | None, aksaras: bool = False) -> dict[str, dict[str, int]]:
    rows: dict[str, dict[str, int]] = {}
    keys = ("char_err", "chars", "words_matched", "ref_words") + (("aks_err", "aks") if aksaras else ())
    for p in report["per_page"]:
        if language is not None and p["language"] != language:
            continue
        r = rows.setdefault(p["cluster"], dict.fromkeys(keys, 0))
        for k in r:
            r[k] += int(p[k])
    return rows


def compare_page_reports(ra: dict, rb: dict) -> dict:
    """Paired, book-clustered comparison of two page-level reports on the same pages: B minus A for page CER, word
    recall and (when both reports carry aksara counts) AER, overall and per language (percentile bootstrap over books,
    95%). Lower CER / higher recall is better. The verdict is decided by page CER (ADR-0026)."""
    import numpy as np

    from strataocr.evaluation.samples import paired_bootstrap

    for key in ("id", "version"):
        if ra["dataset"][key] != rb["dataset"][key]:
            raise ValidationFailed(f"reports are on different datasets ({ra['dataset'][key]} vs {rb['dataset'][key]})")
    if ra["split"] != rb["split"] or {p["id"] for p in ra["per_page"]} != {p["id"] for p in rb["per_page"]}:
        raise ValidationFailed("reports do not cover the same pages of the same split")

    def cer(s: dict) -> np.ndarray:
        return s["char_err"] / np.maximum(s["chars"], 1)

    def recall(s: dict) -> np.ndarray:
        return s["words_matched"] / np.maximum(s["ref_words"], 1)

    def aer(s: dict) -> np.ndarray:
        return s["aks_err"] / np.maximum(s["aks"], 1)

    with_aks = all("aks" in p and "aks_err" in p for p in (*ra["per_page"], *rb["per_page"]))
    stats = (("cer", cer), ("word_recall", recall), *((("aer", aer),) if with_aks else ()))

    out: dict[str, Any] = {"dataset": ra["dataset"]["id"] + "-" + ra["dataset"]["version"], "split": ra["split"],
                           "a": ra.get("models", {}), "b": rb.get("models", {}),
                           "method": "paired percentile bootstrap over books (meta.cluster), 95%; delta = B - A",
                           "groups": {}}
    langs = sorted({p["language"] for p in ra["per_page"]})
    for group in (None, *langs):
        a, b = _book_rows(ra, group, with_aks), _book_rows(rb, group, with_aks)
        books = sorted(a)
        rows_a, rows_b = [a[k] for k in books], [b[k] for k in books]
        res: dict[str, Any] = {"books": len(books)}
        for name, stat in stats:
            res[name] = paired_bootstrap(stat, rows_a, rows_b)
        c = res["cer"]
        res["verdict"] = (None if c is None else "better" if c["ci95"][1] < 0 else "worse" if c["ci95"][0] > 0
                          else "within_noise")
        out["groups"][group or "overall"] = res
    return out
