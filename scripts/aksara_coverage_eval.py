"""Diagnostic for ADR-0033: recognizer CER on labelled word crops, split by hybrid-vocabulary coverage.

Runs each recognizer through the serving code (``Recognizer.recognize``) and groups the words by whether every
multi-code-point Indic aksara in the label has its own token in ``--vocab``. Synthetic data: explains a result, and is
never a quality claim.

    .venv/bin/python scripts/aksara_coverage_eval.py --recognizer <dir> --recognizer <dir> \\
        --manifest datasets/synthetic/strata-synth-crops-v4-r6/manifest.yaml --out report.json
"""

from __future__ import annotations

import argparse
import json
import unicodedata
from collections import defaultdict
from pathlib import Path

import cv2

from strataocr.core.aksara import aksaras
from strataocr.core.errors import ValidationFailed
from strataocr.core.io import atomic_write_json, safe_join
from strataocr.core.unicode import char_script
from strataocr.evaluation.metrics import levenshtein
from strataocr.recognition.inference import Recognizer
from strataocr.recognition.tokenizer import AKSARA_SCRIPTS, load_tokenizer
from strataocr.training.data import load_line_records


def coverage_group(text: str, tokens: set[str]) -> str:
    if not any(char_script(c) in AKSARA_SCRIPTS for c in text):
        return "non_indic"
    multi = [a for a in aksaras(text) if len(a) > 1 and char_script(a[0]) in AKSARA_SCRIPTS]
    if not multi:
        return "indic_single_codepoints"
    return "all_aksaras_have_a_token" if all(a in tokens for a in multi) else "some_aksara_has_no_token"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--recognizer", action="append", required=True, help="artifact directory (repeatable)")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--split", default="validation")
    ap.add_argument("--vocab", default="configs/recognition/vocab-hybrid-v1.json")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    tokens = set(load_tokenizer(args.vocab).tokens)
    root, records = load_line_records(args.manifest, args.split)
    texts = [unicodedata.normalize("NFC", r.text) for r in records]
    images = []
    for r in records:
        image = cv2.imread(str(safe_join(root, r.image)), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise ValidationFailed(f"cannot read {r.image}")
        images.append(image)
    report: dict = {"manifest": args.manifest, "split": args.split, "vocab": args.vocab, "synthetic": True,
                    "recognizers": {}}
    for path in args.recognizer:
        groups: dict[str, dict[str, int]] = defaultdict(lambda: {"words": 0, "chars": 0, "char_errors": 0, "exact": 0})
        for out, text in zip(Recognizer.from_artifact(path).recognize(images), texts, strict=True):
            for name in (coverage_group(text, tokens), "all"):
                g = groups[name]
                g["words"] += 1
                g["chars"] += len(text)
                g["char_errors"] += levenshtein(out.text, text)
                g["exact"] += out.text == text
        report["recognizers"][Path(path).name] = {
            k: {**g, "cer": round(g["char_errors"] / max(1, g["chars"]), 6),
                "exact_rate": round(g["exact"] / g["words"], 6)} for k, g in sorted(groups.items())}
    atomic_write_json(Path(args.out), report)
    print(json.dumps(report["recognizers"], indent=2))


if __name__ == "__main__":
    main()
