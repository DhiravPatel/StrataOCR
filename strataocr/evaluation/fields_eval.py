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
