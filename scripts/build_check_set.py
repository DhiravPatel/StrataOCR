"""Second evaluation set from held-out pages that are already in the training import cache (``data/check_pages.py``).

Nothing is downloaded. Give every training import made so far, or a page may come from a book a model has learned from.

Build:  python scripts/build_check_set.py build --out <new directory> --tuned tuned-pages.txt \\
            --source datasets/real/strata-train-wikisource/manifest.yaml \\
            --source datasets/real/strata-train-wikisource-r2/manifest.yaml \\
            --source datasets/real/strata-train-wikisource-r3/manifest.yaml \\
            --readings <evaluate-pages report>.json --review configs/datasets/wikisource-check-review.yaml
Read:   strataocr evaluate-pages --manifest <new directory>/manifest.yaml --split validation
Scores: python scripts/build_check_set.py scores --set <new directory>/manifest.yaml --report <report>.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from strataocr.data.check_pages import build_check_set, group_scores


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build")
    b.add_argument("--source", action="append", required=True, type=Path, help="manifest of a training import")
    b.add_argument("--cache", type=Path, default=Path("datasets/real/_cache/wikisource-train"))
    b.add_argument("--out", type=Path, required=True)
    b.add_argument("--id", default="strata-check-wikisource")
    b.add_argument("--version", default="0.1.0")
    b.add_argument("--pages-per-language", type=int, default=20)
    b.add_argument("--tuned", type=Path, required=True, help="text file: ids of pages used for tuning, one a line")
    b.add_argument("--readings", action="append", default=[], type=Path, help="evaluate-pages report (repeatable)")
    b.add_argument("--review", type=Path, help="pages and scan files left out after looking at the scan")
    s = sub.add_parser("scores")
    s.add_argument("--set", type=Path, required=True, help="manifest of the check set")
    s.add_argument("--report", type=Path, required=True)
    args = ap.parse_args()
    if args.command == "scores":
        for name, r in group_scores(args.set, json.loads(args.report.read_text("utf-8"))).items():
            low, high = r["cer_ci95"]
            print(f"{name:34} {r['pages']:4} pages {r['clusters']:3} books  CER {r['cer']:.4f} [{low:.4f}, {high:.4f}]")
        return 0

    from strataocr.data.manifest import load_manifest
    from strataocr.data.validate import validate_dataset

    path = build_check_set(args.source, args.cache, args.out, args.id, args.version,
                           per_language=args.pages_per_language, tuned=set(args.tuned.read_text("utf-8").split()),
                           readings=args.readings, review=args.review)
    for rep in json.loads(load_manifest(path).notes or "{}")["import"]:
        print(json.dumps(rep, ensure_ascii=False))
    result = validate_dataset(path, purpose="evaluation")
    print(f"{path}: {'PASS' if result.passed else 'FAIL'} (evaluation purpose)")
    for issue in result.issues:
        print(f"  {issue}")
    return 0 if result.passed else 4


if __name__ == "__main__":
    raise SystemExit(main())
