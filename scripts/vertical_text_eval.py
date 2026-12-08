"""Vertical text evaluation (T-097, ADR-0035): word detection recall and word accuracy of the served pipeline on
synthetic pages with phrases printed sideways, separately for vertical and horizontal words.

    .venv/bin/python scripts/vertical_text_eval.py --split validation --set vertical_min_aspect=2.0 --out report.json
"""

from __future__ import annotations

import argparse
import json
import unicodedata
from pathlib import Path

import numpy as np

from strataocr.core.io import atomic_write_json, safe_join
from strataocr.detection.geometry import polygon_iou
from strataocr.pipeline.ocr import OCRPipeline, pipeline_config_with
from strataocr.preprocessing.input import read_gray
from strataocr.training.detection import load_page_records


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="datasets/synthetic/strata-synth-pages-v4-vertical/manifest.yaml")
    ap.add_argument("--split", default="validation")
    ap.add_argument("--detector")
    ap.add_argument("--recognizer")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="pipeline option (JSON value)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    options = {k: json.loads(v) for k, v in (kv.split("=", 1) for kv in args.set)}
    pipe = OCRPipeline.from_registry(detector_ref=args.detector, recognizer_ref=args.recognizer,
                                     config=pipeline_config_with(options))
    root, records = load_page_records(Path(args.manifest), args.split)
    count = {g: {"words": 0, "detected": 0, "correct": 0} for g in ("vertical_up", "vertical_down", "horizontal")}
    false_vertical = predicted = 0
    for rec in records:
        page = pipe.process_pages([read_gray(safe_join(root, rec.image))], source={}).pages[0]
        if page.error is not None:
            raise SystemExit(f"{rec.id}: {page.error.message}")
        words = [(np.array(w.polygon), w.text, ln.rotation) for b in page.blocks for ln in b.lines for w in ln.words]
        predicted += len(words)
        centres = np.array([p.mean(axis=0) for p, _, _ in words]).reshape(-1, 2)
        truth = [r for r in rec.regions if r.level == "word"]
        near_vertical: set[int] = set()
        for r in truth:
            poly = np.array(r.polygon)
            group = r.category if r.category in count else "horizontal"
            reach = float(np.ptp(poly, axis=0).max())
            cand = np.flatnonzero(np.abs(centres - poly.mean(axis=0)).max(axis=1) <= reach) if len(centres) else []
            ious = [(polygon_iou(words[k][0], poly), int(k)) for k in cand]
            iou, k = max(ious, default=(0.0, -1))
            c = count[group]
            c["words"] += 1
            if group != "horizontal":
                near_vertical |= {j for v, j in ious if v > 0}
            if iou >= 0.5:
                c["detected"] += 1
                c["correct"] += words[k][1] == unicodedata.normalize("NFC", r.text or "").strip()
        false_vertical += sum(1 for k, (_, _, turn) in enumerate(words) if turn and k not in near_vertical)
    for c in count.values():
        c["detection_recall"] = round(c["detected"] / max(1, c["words"]), 4)  # type: ignore[assignment]
        c["word_accuracy"] = round(c["correct"] / max(1, c["words"]), 4)  # type: ignore[assignment]
    report = {"manifest": args.manifest, "split": args.split, "pages": len(records), "synthetic": True,
              "detector": pipe.det_ref.version, "recognizer": pipe.rec_ref.version, "options": options,
              "predicted_words": predicted, "horizontal_words_read_as_vertical": false_vertical, "groups": count}
    atomic_write_json(Path(args.out), report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
