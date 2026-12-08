"""Orientation check for candidate models (T-030): rotate synthetic pages by 0/90/180/270 degrees and count how often
the pipeline undoes the rotation. Run it for every new detector or recognizer: their scores pick the direction.

    .venv/bin/python scripts/orientation_eval.py --split validation --pages 40 --out report.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from strataocr.core.io import atomic_write_json, safe_join
from strataocr.pipeline.ocr import OCRPipeline, pipeline_config_with, rotate_page
from strataocr.preprocessing.input import read_gray
from strataocr.training.detection import load_page_records


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="datasets/synthetic/strata-synth-pages-r2/manifest.yaml")
    ap.add_argument("--split", default="validation")
    ap.add_argument("--pages", type=int, default=40)
    ap.add_argument("--detector")
    ap.add_argument("--recognizer")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    pipe = OCRPipeline.from_registry(detector_ref=args.detector, recognizer_ref=args.recognizer,
                                     config=pipeline_config_with({"use_layout": False}))
    root, records = load_page_records(Path(args.manifest), args.split)
    correct = {k: 0 for k in (0, 90, 180, 270)}
    wrong = []
    records = records[: args.pages]
    for rec in records:
        gray = read_gray(safe_join(root, rec.image))
        for k in correct:
            page = pipe.process_pages([rotate_page(gray, k)], source={}).pages[0]
            if page.error is not None:
                raise SystemExit(f"{rec.id}: {page.error.message}")
            quarter = round(page.rotation_applied / 90) * 90  # rotation_applied also holds the small deskew angle
            if (quarter + k) % 360 == 0:
                correct[k] += 1
            else:
                wrong.append({"page": rec.id, "rotation": k, "applied": page.rotation_applied})
    report = {"manifest": args.manifest, "split": args.split, "pages": len(records), "synthetic": True,
              "detector": pipe.det_ref.version, "recognizer": pipe.rec_ref.version, "correct": correct,
              "trials": 4 * len(records), "accuracy": round(sum(correct.values()) / max(1, 4 * len(records)), 4),
              "wrong": wrong}
    atomic_write_json(Path(args.out), report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
