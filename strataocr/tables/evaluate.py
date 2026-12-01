"""Table structure evaluation against synthetic ground truth.

Word groups ``t<k>-r<row>-c<col>`` give each word's (anchor) cell. Datasets generated with table variety
(T-038) also carry per-cell regions (``level: block``, ``category: table_cell``,
``group: t<k>-r<r>-c<c>-rs<rowspan>-cs<colspan>``) and page meta ``tables`` (ruling style per table); without them
every cell that holds a word is assumed to be 1x1 and the ruling style is ``unspecified``.
"""

from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from strataocr.core.io import safe_join
from strataocr.preprocessing.input import read_gray
from strataocr.tables.structure import recognize_table
from strataocr.training.detection import load_page_records

_CELL_GROUP = re.compile(r"^(t\d+)-r(\d+)-c(\d+)-rs(\d+)-cs(\d+)$")


GEOMETRIC_OPS = ("rotate", "perspective", "shear")
DESKEW_MIN_DEGREES = 1.0  # same threshold as the pipeline (PipelineConfig.deskew_min_degrees)


def _deskew_from_gt(gray: np.ndarray, rec) -> tuple[np.ndarray, np.ndarray | None]:
    """Mirror the pipeline's deskew (median word angle, applied when >= 1 degree with >= 5 words), using GT word
    polygons instead of detections. Returns the (possibly) rotated image and the 2x3 affine matrix or None."""
    angles = []
    for g in rec.regions:
        if g.level != "word" or g.ignore:
            continue
        (_, _), (bw, bh), a = cv2.minAreaRect(np.array(g.polygon, np.float32))
        if bw < bh:
            a -= 90
        angles.append(((a + 45) % 90) - 45)
    skew = float(np.median(angles)) if angles else 0.0
    if abs(skew) < DESKEW_MIN_DEGREES or len(angles) < 5:
        return gray, None
    h, w = gray.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), skew, 1.0)
    return cv2.warpAffine(gray, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE), m


def _transform(poly, m: np.ndarray | None) -> np.ndarray:
    p = np.array(poly, np.float64)
    return p if m is None else p @ m[:, :2].T + m[:, 2]


def gt_tables(rec, matrix: np.ndarray | None = None) -> dict[str, dict]:
    tables: dict[str, dict] = defaultdict(lambda: {"words": []})
    cell_regions: dict[str, dict[tuple[int, int], tuple[int, int]]] = defaultdict(dict)
    for g in rec.regions:
        if g.level == "word" and g.group and g.group.startswith("t") and g.text:
            t, rr, cc = g.group.split("-")
            tables[t]["words"].append((int(rr[1:]), int(cc[1:]), g))
        elif g.level == "block" and g.category == "table_cell" and g.group:
            m = _CELL_GROUP.match(g.group)
            if m:
                cell_regions[m[1]][(int(m[2]), int(m[3]))] = (int(m[4]), int(m[5]))
    metas = {t["id"]: t for t in (rec.meta or {}).get("tables", [])}
    styles = {k: v.get("ruling", "unspecified") for k, v in metas.items()}
    for t in list(tables):
        ws = tables[t]["words"]
        pts = np.concatenate([_transform(g.polygon, matrix) for _, _, g in ws])
        tables[t]["box"] = (
            float(pts[:, 0].min()),
            float(pts[:, 1].min()),
            float(pts[:, 0].max()),
            float(pts[:, 1].max()),
        )
        cells = cell_regions.get(t) or {(r, c): (1, 1) for r, c, _ in ws}
        tables[t]["cells"] = cells
        tables[t]["n_rows"] = max(r + rs for (r, _), (rs, _) in cells.items())
        tables[t]["n_cols"] = max(c + cs for (_, c), (_, cs) in cells.items())
        tables[t]["ruling"] = styles.get(t, "unspecified")
        tables[t]["variety"] = _variety_tags(metas.get(t, {}))
        tables[t]["has_spans"] = any(rs > 1 or cs > 1 for rs, cs in cells.values())
        tables[t]["cells_complete"] = t in cell_regions  # else empty cells are unknown to the GT
    return dict(tables)


UNRULED_STYLES = ("header", "none", "booktabs", "stripes")  # booktabs/stripes: T-047 varied unruled tables


def _variety_tags(meta: dict) -> list[str]:
    """Breakdown tags of a T-047 varied unruled table (absent from older datasets, so their reports are unchanged)."""
    tags = []
    if meta.get("multiline"):
        tags.append("multiline")
    if meta.get("ragged"):
        tags.append("ragged")
    if any(a != "left" for a in meta.get("align", [])):
        tags.append("aligned")
    if "gutter_body" in meta and float(meta["gutter_body"]) < 1.0:
        tags.append("narrow_gap")
    return tags


_COUNTERS = (
    "tables",
    "shape_ok",
    "rows_ok",
    "cols_ok",
    "words",
    "words_ok",
    "cells",
    "cells_ok",
    "gt_cells",
    "pred_cells",
    "struct_ok",
    "tables_exact",
    "gt_span_cells",
    "span_cells_ok",
    "pred_span_cells",
    "failed",
)


def _summary(k: dict[str, int]) -> dict:
    def rate(a, b):
        return round(a / b, 6) if b else None

    p, r = rate(k["struct_ok"], k["pred_cells"]), rate(k["struct_ok"], k["gt_cells"])
    return {
        "tables": k["tables"],
        "shape_accuracy": rate(k["shape_ok"], k["tables"]),
        "row_count_accuracy": rate(k["rows_ok"], k["tables"]),
        "col_count_accuracy": rate(k["cols_ok"], k["tables"]),
        "text_to_cell_accuracy": rate(k["words_ok"], k["words"]),
        "cell_text_exact_accuracy": rate(k["cells_ok"], k["cells"]),
        "cell_structure_accuracy": r,  # recall of GT cells with exact (row, col, row_span, col_span)
        "cell_structure_precision": p,
        "cell_structure_f1": round(2 * p * r / (p + r), 6) if p and r else (0.0 if p is not None else None),
        "table_structure_exact_accuracy": rate(k["tables_exact"], k["tables"]),
        "span_cell_recall": rate(k["span_cells_ok"], k["gt_span_cells"]),
        "span_cell_precision": rate(k["span_cells_ok"], k["pred_span_cells"]),
        "gt_span_cells": k["gt_span_cells"],
        "pred_span_cells": k["pred_span_cells"],
        "recognition_failures": k["failed"],
    }


def evaluate_table_structure(
    manifest: str | Path, split: str = "test", max_pages: int | None = None, *, deskew: bool = True,
    structure_fn=None, rows: list | None = None,
) -> dict:
    """Uses GT table regions and GT word boxes/texts, isolating structure recognition from detection/OCR.

    Besides the original keys, reports cell-level structure accuracy including spans (a predicted cell matches a
    GT cell only if row, col, row_span and col_span all match) and a breakdown by ruling style, spans and
    geometric degradation. With ``deskew`` (default) pages are deskewed like the pipeline does before table
    recognition (median word angle >= 1 degree), using GT word polygons."""
    root, recs = load_page_records(Path(manifest), split, max_pages)
    groups: dict[str, dict[str, int]] = defaultdict(lambda: dict.fromkeys(_COUNTERS, 0))
    failures: list[dict] = []
    for r in recs:
        if not gt_tables(r):
            continue
        gray = read_gray(safe_join(root, r.image))
        matrix = None
        if deskew:
            gray, matrix = _deskew_from_gt(gray, r)
        tabs = gt_tables(r, matrix)
        geometric = any(op in GEOMETRIC_OPS for op in (r.meta or {}).get("degradations", []))
        for tid, t in tabs.items():
            unruled = t["ruling"] in UNRULED_STYLES
            keys = ["all", "ruled" if t["ruling"] == "full" else "unruled" if unruled else "unspecified_ruling"]
            keys.append("with_spans" if t["has_spans"] else "without_spans")
            keys.append("geometric" if geometric else "no_geometric")
            if unruled:
                keys.append(f"unruled_{t['ruling']}")
                keys += [f"unruled_{tag}" for tag in t.get("variety", [])]
            ks = [groups[k] for k in keys]
            row: dict = {"id": f"{r.id}/{tid}", "groups": [k for k in keys if k != "all"]}
            if rows is not None:  # per-table counts (report_version 2); filled by add() below
                rows.append(row)

            def add(name: str, v: int, ks=ks, row=row) -> None:
                for k in ks:
                    k[name] += v
                row[name] = row.get(name, 0) + v

            add("tables", 1)
            ws = t["words"]
            gt_cells = t["cells"]
            add("gt_cells", len(gt_cells))
            add("gt_span_cells", sum(1 for rs, cs in gt_cells.values() if rs > 1 or cs > 1))
            boxes = []
            for _, _, g in ws:
                p = _transform(g.polygon, matrix)
                boxes.append((p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max()))
            gt_cell_text: dict[tuple[int, int], list] = defaultdict(list)
            for rr, cc, g in ws:
                gt_cell_text[(rr, cc)].append(g)
            try:
                fn: Any = structure_fn or recognize_table
                if getattr(fn, "wants_record", False):  # oracle/diagnostic functions may need the GT record
                    s = fn(gray, t["box"], boxes, [g.text for _, _, g in ws], record=r, table_id=tid, matrix=matrix)
                else:
                    s = fn(gray, t["box"], boxes, [g.text for _, _, g in ws])
            except Exception as exc:  # noqa: BLE001 - count as failure; its words and cells count as wrong
                add("failed", 1)
                add("words", len(ws))
                add("cells", len(gt_cell_text))
                failures.append({"page": r.id, "table": tid, "error": type(exc).__name__})
                continue
            shape = s.n_rows == t["n_rows"] and s.n_cols == t["n_cols"]
            add("rows_ok", int(s.n_rows == t["n_rows"]))
            add("cols_ok", int(s.n_cols == t["n_cols"]))
            add("shape_ok", int(shape))
            where = {wi: (c.row, c.col) for c in s.cells for wi in c.word_indices}
            add("words", len(ws))
            add("words_ok", sum(int(where.get(wi) == (rr, cc)) for wi, (rr, cc, _) in enumerate(ws)))
            pred_text = {(c.row, c.col): c.text for c in s.cells}
            add("cells", len(gt_cell_text))
            add(
                "cells_ok",
                sum(int(pred_text.get(key) == " ".join(g.text for g in gws)) for key, gws in gt_cell_text.items()),
            )
            pred_cells = {(c.row, c.col): (c.row_span, c.col_span) for c in s.cells}
            ok = sum(int(pred_cells.get(key) == span) for key, span in gt_cells.items())
            add("pred_cells", len(pred_cells))
            add("struct_ok", ok)
            if t["cells_complete"]:
                exact = pred_cells == gt_cells
            else:  # legacy GT: every known cell right and no predicted spans (legacy tables have none)
                exact = ok == len(gt_cells) and all(v == (1, 1) for v in pred_cells.values())
            add("tables_exact", int(exact))
            add("pred_span_cells", sum(1 for rs, cs in pred_cells.values() if rs > 1 or cs > 1))
            add(
                "span_cells_ok",
                sum(int(pred_cells.get(key) == span) for key, span in gt_cells.items() if span[0] > 1 or span[1] > 1),
            )
            if (not shape or not exact) and len(failures) < 20:
                failures.append(
                    {
                        "page": r.id,
                        "table": tid,
                        "ruling": t["ruling"],
                        "gt": [t["n_rows"], t["n_cols"]],
                        "pred": [s.n_rows, s.n_cols],
                        "gt_spans": sorted([*k, *v] for k, v in gt_cells.items() if v != (1, 1)),
                        "pred_spans": sorted([*k, *v] for k, v in pred_cells.items() if v != (1, 1)),
                        "warnings": s.warnings,
                    }
                )

    allk = groups["all"] if "all" in groups else dict.fromkeys(_COUNTERS, 0)
    out = _summary(allk)
    out.update(
        {
            "words": allk["words"],
            "cells": allk["cells"],
            "breakdown": {
                k: _summary(groups[k])
                for k in (
                    "ruled",
                    "unruled",
                    "unruled_header",
                    "unruled_none",
                    "unruled_booktabs",
                    "unruled_stripes",
                    "unruled_multiline",
                    "unruled_ragged",
                    "unruled_aligned",
                    "unruled_narrow_gap",
                    "unspecified_ruling",
                    "with_spans",
                    "without_spans",
                    "geometric",
                    "no_geometric",
                )
                if k in groups
            },
            "failures": failures,
            "methodology": "GT table regions and GT word boxes/texts are given; measures structure recognition only. "
            "cell_structure_*: a predicted cell matches a GT cell iff (row, col, row_span, col_span) all match; "
            "GT spans come from table_cell regions when present (else all cells are 1x1). Tables whose "
            "recognition raised count as wrong for words and cells. "
            + (
                "Pages were deskewed like the pipeline (GT median word angle >= 1 degree); perspective/shear and "
                "residual skew < 1 degree are not corrected."
                if deskew
                else "No deskew: tables are read from the raw (possibly rotated) page."
            ),
        }
    )
    return out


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
