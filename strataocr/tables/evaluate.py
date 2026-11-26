"""Table structure evaluation against synthetic ground truth (groups ``t<k>-r<row>-c<col>``)."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np

from strataocr.core.io import safe_join
from strataocr.preprocessing.input import read_gray
from strataocr.tables.structure import recognize_table
from strataocr.training.detection import load_page_records


def gt_tables(rec) -> dict[str, dict]:
    tables: dict[str, dict] = defaultdict(lambda: {"words": []})
    for g in rec.regions:
        if g.level == "word" and g.group and g.group.startswith("t") and g.text:
            t, rr, cc = g.group.split("-")
            tables[t]["words"].append((int(rr[1:]), int(cc[1:]), g))
    for t in list(tables):
        ws = tables[t]["words"]
        pts = np.array([p for _, _, g in ws for p in g.polygon])
        tables[t]["box"] = (
            float(pts[:, 0].min()),
            float(pts[:, 1].min()),
            float(pts[:, 0].max()),
            float(pts[:, 1].max()),
        )
        tables[t]["n_rows"] = max(r for r, _, _ in ws) + 1
        tables[t]["n_cols"] = max(c for _, c, _ in ws) + 1
    return dict(tables)


def evaluate_table_structure(manifest: str | Path, split: str = "test", max_pages: int | None = None) -> dict:
    """Uses GT table regions and GT word boxes/texts, isolating structure recognition from detection/OCR."""
    root, recs = load_page_records(Path(manifest), split, max_pages)
    n = shape_ok = rows_ok = cols_ok = words = words_ok = cells = cells_ok = 0
    failures = []
    for r in recs:
        tabs = gt_tables(r)
        if not tabs:
            continue
        gray = read_gray(safe_join(root, r.image))
        for tid, t in tabs.items():
            n += 1
            ws = t["words"]
            boxes = []
            for _, _, g in ws:
                p = np.array(g.polygon)
                boxes.append((p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max()))
            try:
                s = recognize_table(gray, t["box"], boxes, [g.text for _, _, g in ws])
            except Exception as exc:  # noqa: BLE001 - count as failure
                failures.append({"page": r.id, "table": tid, "error": type(exc).__name__})
                continue
            rows_ok += int(s.n_rows == t["n_rows"])
            cols_ok += int(s.n_cols == t["n_cols"])
            shape_ok += int(s.n_rows == t["n_rows"] and s.n_cols == t["n_cols"])
            where = {wi: (c.row, c.col) for c in s.cells for wi in c.word_indices}
            gt_cell_text: dict[tuple[int, int], list] = defaultdict(list)
            for wi, (rr, cc, g) in enumerate(ws):
                words += 1
                words_ok += int(where.get(wi) == (rr, cc))
                gt_cell_text[(rr, cc)].append(g)
            pred_text = {(c.row, c.col): c.text for c in s.cells}
            for (rr, cc), gws in gt_cell_text.items():
                cells += 1
                cells_ok += int(pred_text.get((rr, cc)) == " ".join(g.text for g in gws))
            if not (s.n_rows == t["n_rows"] and s.n_cols == t["n_cols"]) and len(failures) < 20:
                failures.append(
                    {
                        "page": r.id,
                        "table": tid,
                        "gt": [t["n_rows"], t["n_cols"]],
                        "pred": [s.n_rows, s.n_cols],
                        "warnings": s.warnings,
                    }
                )

    def rate(a, b):
        return round(a / b, 6) if b else None

    return {
        "tables": n,
        "shape_accuracy": rate(shape_ok, n),
        "row_count_accuracy": rate(rows_ok, n),
        "col_count_accuracy": rate(cols_ok, n),
        "text_to_cell_accuracy": rate(words_ok, words),
        "cell_text_exact_accuracy": rate(cells_ok, cells),
        "words": words,
        "cells": cells,
        "failures": failures,
        "methodology": "GT table regions and GT word boxes/texts are given; measures structure recognition only.",
    }


def evaluate_tables_end_to_end(pipe, manifest: str | Path, split: str = "test", max_pages: int | None = None) -> dict:
    """Full pipeline (detect + recognize + layout + structure). A GT table is found if a predicted table block
    overlaps it with IoU >= 0.5; then grid shape and exact cell text (by row, col) are compared."""
    from strataocr.detection.geometry import polygon_iou

    root, recs = load_page_records(Path(manifest), split, max_pages)
    n = found = shape_ok = cells = cells_ok = pred_tables = 0
    for r in recs:
        tabs = gt_tables(r)
        if not tabs:
            continue
        res = pipe.process_pages([read_gray(safe_join(root, r.image))], source={})
        preds = [b for b in res.pages[0].blocks if b.table is not None]
        pred_tables += len(preds)
        for t in tabs.values():
            n += 1
            x0, y0, x1, y1 = t["box"]
            gpoly = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
            best = max(preds, key=lambda b: polygon_iou(gpoly, np.array(b.polygon)), default=None)
            if best is None or polygon_iou(gpoly, np.array(best.polygon)) < 0.5:
                continue
            found += 1
            tab = best.table
            shape_ok += int((tab.n_rows, tab.n_cols) == (t["n_rows"], t["n_cols"]))
            gt_text: dict[tuple[int, int], list[str]] = defaultdict(list)
            for rr, cc, g in t["words"]:
                gt_text[(rr, cc)].append(g.text)
            pred_text = {(c.row, c.col): c.text for c in tab.cells}
            for key, words in gt_text.items():
                cells += 1
                cells_ok += int(pred_text.get(key) == " ".join(words))

    def rate(a, b):
        return round(a / b, 6) if b else None

    return {
        "gt_tables": n,
        "pred_tables": pred_tables,
        "table_detection_recall": rate(found, n),
        "shape_accuracy_of_found": rate(shape_ok, found),
        "cell_text_exact_accuracy": rate(cells_ok, cells),
        "methodology": "end-to-end; cell text includes OCR errors; cells of missed tables count as wrong",
    }
