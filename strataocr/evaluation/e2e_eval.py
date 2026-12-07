"""End-to-end (detect + recognize) word-level evaluation against page annotations.

Each GT word is matched to the predicted word with the highest IoU (>= 0.5, one-to-one). Matched pairs
contribute their Levenshtein distance. Unmatched GT words count as fully deleted and unmatched predictions
as fully inserted. Reports end-to-end CER (code points), word accuracy, and detection P/R.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from strataocr.core.io import atomic_write_json, safe_join
from strataocr.data.manifest import load_manifest
from strataocr.detection.geometry import polygon_iou
from strataocr.evaluation.metrics import levenshtein
from strataocr.pipeline.ocr import OCRPipeline
from strataocr.preprocessing.input import read_gray
from strataocr.training.detection import load_page_records


def gt_word_rank(g, block_order: dict[str, int | None]) -> tuple | None:
    """Ground-truth reading rank of a word: (block order, line or table row, table column, x)."""
    from strataocr.synthetic.pages import _block_key

    if not g.group or not g.category:
        return None
    bo = block_order.get(_block_key(g.category, g.group))
    if bo is None:
        return None
    parts = g.group.split("-")
    a = b = 0
    for part in parts[1:]:
        if part[:1] in ("l", "r"):
            a = int(part[1:])
        elif part[:1] == "c":
            b = int(part[1:])
    return (bo, a, b, float(min(x for x, _ in g.polygon)))


def pairwise_order_agreement(pairs: list[tuple[tuple, tuple]]) -> tuple[int, int]:
    """Count word pairs whose predicted order agrees with the ground truth (ties in GT are skipped)."""
    if len(pairs) < 2:
        return 0, 0

    def ranks(key: int) -> np.ndarray:
        order = sorted(range(len(pairs)), key=lambda i: pairs[i][key])
        out = np.empty(len(pairs), dtype=np.int64)
        prev, rank = None, -1
        for pos, i in enumerate(order):
            if pairs[i][key] != prev:  # equal keys share a rank (a GT tie is skipped below)
                rank, prev = pos, pairs[i][key]
            out[i] = rank
        return out

    gt, pr = ranks(0), ranks(1)
    dg = np.sign(gt[:, None] - gt[None, :])
    dp = np.sign(pr[:, None] - pr[None, :])
    upper = np.triu(np.ones_like(dg, dtype=bool), 1) & (dg != 0)
    return int(((dg == dp) & upper).sum()), int(upper.sum())


def evaluate_end_to_end(
    pipe: OCRPipeline,
    manifest_path: str | Path,
    split: str = "test",
    *,
    languages: set[str] | None = None,
    max_pages: int | None = None,
    out_file: Path | None = None,
) -> dict:
    manifest_path = Path(manifest_path)
    m = load_manifest(manifest_path)
    root, records = load_page_records(manifest_path, split)
    if languages:
        records = [r for r in records if r.meta.get("language") in languages]
    records = records[:max_pages] if max_pages else records
    edits = ref_chars = hyp_extra = correct = gt_words = pred_words = matched = 0
    samples: list[dict] = []
    order_conc = order_total = 0
    for r in records:
        gray = read_gray(safe_join(root, r.image))
        res = pipe.process_pages([gray], source={"dataset": m.dataset.id, "record": r.id})
        preds = [w for b in res.pages[0].blocks for ln in b.lines for w in ln.words]
        pred_rank = [(ln.reading_order, k) for b in res.pages[0].blocks for ln in b.lines for k in range(len(ln.words))]
        block_order = {g.group: g.order for g in r.regions if g.level == "block" and g.group is not None}
        page_pairs: list[tuple[tuple, tuple]] = []
        gts = [g for g in r.regions if not g.ignore and g.text and g.level == "word"]
        used: set[int] = set()
        gt_words += len(gts)
        pred_words += len(preds)
        # Axis-aligned boxes of the predictions: polygons whose boxes do not overlap have IoU 0, so only candidates
        # are scored (same order and tie rule as a full scan; newspapers have thousands of words per page).
        pb = np.array([[min(x for x, _ in w.polygon), min(y for _, y in w.polygon),
                        max(x for x, _ in w.polygon), max(y for _, y in w.polygon)] for w in preds]).reshape(-1, 4)
        for g in gts:
            gp = np.array(g.polygon)
            best, best_iou = None, 0.5
            gx0, gy0 = gp[:, 0].min(), gp[:, 1].min()
            gx1, gy1 = gp[:, 0].max(), gp[:, 1].max()
            cand = np.flatnonzero((pb[:, 0] < gx1) & (pb[:, 2] > gx0) & (pb[:, 1] < gy1) & (pb[:, 3] > gy0))
            for j in cand.tolist():
                if j in used:
                    continue
                iou = polygon_iou(gp, np.array(preds[j].polygon))
                if iou >= best_iou:
                    best, best_iou = j, iou
            ref_chars += len(g.text or "")
            if best is None:
                edits += len(g.text or "")
                continue
            used.add(best)
            matched += 1
            gr = gt_word_rank(g, block_order)
            if gr is not None:
                page_pairs.append((gr, pred_rank[best]))
            d = levenshtein(g.text or "", preds[best].text)
            edits += d
            correct += int(d == 0)
            if d and len(samples) < 30:
                samples.append({"page": r.id, "ref": g.text, "hyp": preds[best].text})
        hyp_extra += sum(len(w.text) for j, w in enumerate(preds) if j not in used)
        conc, total = pairwise_order_agreement(page_pairs)
        order_conc += conc
        order_total += total
    out = {
        "task": "end_to_end",
        "created_at": datetime.now(UTC).isoformat(),
        "dataset": {"id": m.dataset.id, "version": m.dataset.version, "origin": m.origin.type.value},
        "split": split,
        "pages": len(records),
        "language_filter": sorted(languages) if languages else None,
        "models": {k: v.model_dump() for k, v in pipe.process_pages([], source={}).models.items()},
        "metrics": {
            "e2e_cer": round((edits + hyp_extra) / ref_chars, 6) if ref_chars else None,
            "word_accuracy": round(correct / gt_words, 6) if gt_words else None,
            "matched_word_accuracy": round(correct / matched, 6) if matched else None,
            "detection_recall": round(matched / gt_words, 6) if gt_words else None,
            "detection_precision": round(matched / pred_words, 6) if pred_words else None,
            "reading_order_accuracy": round(order_conc / order_total, 6) if order_total else None,
            "reading_order_pairs": order_total,
            "gt_words": gt_words,
            "pred_words": pred_words,
        },
        "methodology": "word-level IoU>=0.5 one-to-one matching; unmatched GT = deletions; "
        "reading order = fraction of matched word pairs ordered as in GT (block order, line/row, column, x); "
        "unmatched preds = insertions",
        "error_samples": samples,
    }
    if out_file:
        atomic_write_json(out_file, out)
    return out
