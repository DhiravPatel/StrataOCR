"""Key-value extraction evaluation on synthetic pages (GT rows of words with categories key/value)."""

from __future__ import annotations

from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

from strataocr.core.io import atomic_write_json, safe_join
from strataocr.preprocessing.input import read_gray
from strataocr.training.detection import load_page_records


def gt_pairs(rec) -> set[tuple[str, str]]:
    rows: dict[str, dict[str, list[str]]] = defaultdict(lambda: {"key": [], "value": []})
    for g in rec.regions:
        if g.level == "word" and g.category in ("key", "value") and g.group and g.text:
            rows[g.group][g.category].append(g.text)
    out = set()
    for row in rows.values():
        if row["key"]:
            key = " ".join(row["key"]).rstrip(":").strip().casefold()
            out.add((key, " ".join(row["value"]).casefold()))
    return out


def evaluate_fields(
    pipe, manifest: str | Path, split: str = "test", *, max_pages: int | None = None, out_file: Path | None = None
) -> dict:
    """End-to-end: detection + recognition + layout + extraction against GT key/value rows (exact match,
    case-insensitive). Pages without GT key/value rows are skipped."""
    root, recs = load_page_records(Path(manifest), split, max_pages)
    tp = fp = fn = keys_found = n_pages = 0
    samples: list[dict] = []
    for r in recs:
        gt = gt_pairs(r)
        if not gt:
            continue
        n_pages += 1
        res = pipe.process_pages([read_gray(safe_join(root, r.image))], source={})
        pred = {(kv.key.casefold(), (kv.value or "").casefold()) for kv in res.document.fields.key_values}
        tp += len(gt & pred)
        fp += len(pred - gt)
        fn += len(gt - pred)
        keys_found += len({k for k, _ in gt} & {k for k, _ in pred})
        for miss in list(gt - pred)[:2]:
            if len(samples) < 20:
                samples.append({"page": r.id, "gt": miss, "pred_same_key": [p for p in pred if p[0] == miss[0]]})
    p = tp / (tp + fp) if tp + fp else 0.0
    rr = tp / (tp + fn) if tp + fn else 0.0
    out = {
        "task": "key_value_extraction",
        "created_at": datetime.now(UTC).isoformat(),
        "split": split,
        "pages": n_pages,
        "precision": round(p, 6),
        "recall": round(rr, 6),
        "f_score": round(2 * p * rr / (p + rr), 6) if p + rr else 0.0,
        "key_recall": round(keys_found / (tp + fn), 6) if tp + fn else None,
        "gt_pairs": tp + fn,
        "pred_pairs": tp + fp,
        "models": {k: v.model_dump() for k, v in pipe.process_pages([], source={}).models.items()},
        "methodology": "exact (key, value) match after casefold; key strips trailing ':'; values joined by spaces",
        "error_samples": samples,
    }
    if out_file:
        atomic_write_json(out_file, out)
    return out


# ----------------------------------------------------------------------------- oracle (T-039)
def oracle_result(rec):
    """An OCRResult built from GROUND TRUTH (true blocks, lines, words and texts) so extraction can be measured
    without OCR, detection or layout errors. Words are grouped into lines by their GT row group and ordered by x;
    a line belongs to the block whose GT group equals the row group or its block prefix (``b2`` for ``b2-l0``)."""
    import numpy as np

    from strataocr.pipeline.schema import Block, Line, OCRResult, Page, PageQuality, Word

    def poly(g) -> list[tuple[float, float]]:
        return [(float(x), float(y)) for x, y in g.polygon]

    blocks_gt = {g.group: g for g in rec.regions if g.level == "block" and g.group}
    rows: dict[str, list] = defaultdict(list)
    for g in rec.regions:
        if g.level == "word" and g.group and g.text:
            rows[g.group].append(g)
    by_block: dict[str, list[Line]] = defaultdict(list)
    for order, gid in enumerate(sorted(rows, key=lambda k: min(np.asarray(w.polygon)[:, 1].min() for w in rows[k]))):
        ws = sorted(rows[gid], key=lambda w: np.asarray(w.polygon)[:, 0].min())
        words = [Word(polygon=poly(w), text=w.text, score=1.0, detection_score=1.0, script=None) for w in ws]
        pts = np.concatenate([np.asarray(w.polygon) for w in ws])
        x0, y0, x1, y1 = pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max()
        bid = gid if gid in blocks_gt else gid.split("-")[0]
        by_block[bid].append(Line(id=f"gt-{gid}", polygon=[(x0, y0), (x1, y0), (x1, y1), (x0, y1)],
                                  text=" ".join(w.text for w in words), words=words, reading_order=order,
                                  script=None, language_hints=[], score=1.0, low_confidence=False))
    blocks = []
    for i, (bid, lines) in enumerate(by_block.items()):
        g = blocks_gt.get(bid)
        blocks.append(Block(id=f"gt-{bid}", type=(g.category if g is not None and g.category else "text"),
                            polygon=poly(g) if g is not None else lines[0].polygon, reading_order=i, lines=lines))
    page = Page(index=0, width=rec.width, height=rec.height, quality=PageQuality(blur_variance=0, contrast=0,
                skew_degrees=0), blocks=blocks, text="", warnings=[], timings_ms={})
    return OCRResult(request_id="oracle", created_at=datetime.now(UTC), source={}, models={},
                     preprocessing_version="oracle-gt", pages=[page], warnings=[], timings_ms={})


def evaluate_fields_oracle(manifest: str | Path, split: str = "test", *, gap_factor: float = 2.0,
                           out_file: Path | None = None) -> dict:
    """Key-value extraction on ground-truth OCR: the ceiling of the extraction logic alone. Same metric as
    ``evaluate_fields``; misses are classified as ``key_not_found`` or ``value_mismatch``."""
    from strataocr.document.fields import extract_fields

    _, recs = load_page_records(Path(manifest), split)
    tp = fp = fn = n_pages = 0
    kinds = {"key_not_found": 0, "value_mismatch": 0}
    by_layout: dict[str, dict[str, int]] = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0})
    samples: list[dict] = []
    for r in recs:
        gt = gt_pairs(r)
        if not gt:
            continue
        n_pages += 1
        f = extract_fields(oracle_result(r), gap_factor=gap_factor)
        pred = {(kv.key.casefold(), (kv.value or "").casefold()) for kv in f.key_values}
        lay = by_layout[str((r.meta or {}).get("layout", "unknown"))]
        tp += len(gt & pred)
        fp += len(pred - gt)
        fn += len(gt - pred)
        lay["tp"] += len(gt & pred)
        lay["fp"] += len(pred - gt)
        lay["fn"] += len(gt - pred)
        for miss in sorted(gt - pred):
            same = sorted(p for p in pred if p[0] == miss[0])
            kinds["value_mismatch" if same else "key_not_found"] += 1
            if len(samples) < 30:
                samples.append({"page": r.id, "layout": (r.meta or {}).get("layout"), "gt": miss,
                                "pred_same_key": same, "pred_on_page": sorted(pred)[:6]})

    def prf(t: int, p_: int, n: int) -> dict:
        p = t / (t + p_) if t + p_ else 0.0
        rr = t / (t + n) if t + n else 0.0
        return {"precision": round(p, 6), "recall": round(rr, 6),
                "f_score": round(2 * p * rr / (p + rr), 6) if p + rr else 0.0}

    out = {"task": "key_value_extraction_oracle", "created_at": datetime.now(UTC).isoformat(), "split": split,
           "pages": n_pages, **prf(tp, fp, fn), "gt_pairs": tp + fn, "pred_pairs": tp + fp, "misses": kinds,
           "by_layout": {k: prf(v["tp"], v["fp"], v["fn"]) for k, v in sorted(by_layout.items())},
           "methodology": "GROUND-TRUTH words/lines/blocks (no OCR, detection or layout errors) through the unchanged "
                          "extractor; exact (key, value) match after casefold, as evaluate_fields",
           "error_samples": samples}
    if out_file:
        atomic_write_json(out_file, out)
    return out
