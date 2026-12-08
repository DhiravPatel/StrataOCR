"""Build a hybrid aksara vocabulary (spec v2 §3.3, ADR-0033) from the TRAINING splits of a recognition config.

Reads every training split the config trains on (``data.train_manifest`` + ``data.extra_train``; never validation or
test data), keeps each multi-code-point Indic aksara that occurs at least ``--min-count`` times, and writes the
vocabulary plus a coverage report next to it. Deterministic: the same labels give the same file.

    .venv/bin/python scripts/build_aksara_vocab.py --config configs/recognition/v5-book.yaml --min-count 50 \\
        --base configs/recognition/vocab-v1.json --out configs/recognition/vocab-hybrid-v1.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from strataocr.core.io import atomic_write_json
from strataocr.recognition.tokenizer import CodepointTokenizer, build_hybrid_vocab
from strataocr.training.data import load_line_records


def training_texts(cfg: dict, overrides: dict[str, str]):
    data = cfg["data"]
    splits = [(data["train_manifest"], data.get("train_split", "train"))]
    splits += [(e["manifest"], e.get("split", "train")) for e in data.get("extra_train", [])]
    for manifest, split in splits:
        manifest = overrides.get(manifest, manifest)
        _, records = load_line_records(manifest, split)
        print(f"{manifest} [{split}]: {len(records)} labels", flush=True)
        for r in records:
            yield r.text


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--base", default="configs/recognition/vocab-v1.json")
    ap.add_argument("--min-count", type=int, default=50)
    ap.add_argument("--name", default="strata-vocab-hybrid-v1")
    ap.add_argument("--out", required=True)
    ap.add_argument("--manifest-override", action="append", default=[], metavar="FROM=TO",
                    help="read TO instead of FROM (e.g. a release candidate's regenerated dataset)")
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text(encoding="utf-8"))
    overrides = dict(kv.split("=", 1) for kv in a.manifest_override)
    base = CodepointTokenizer.load(a.base)
    tok, report = build_hybrid_vocab(base, training_texts(cfg, overrides), a.min_count, name=a.name)
    tok.save(a.out)
    report.update({"config": a.config, "manifest_overrides": overrides, "vocab_sha256": tok.sha256,
                   "tokens": len(tok)})
    atomic_write_json(Path(a.out).with_suffix(".report.json"), report)
    print(json.dumps({k: v for k, v in report.items() if k != "scripts"}, ensure_ascii=False))
    for sc, r in report["scripts"].items():
        print(f"  {sc:11s} tokens {r['tokens']:4d}  multi-code-point clusters covered {r['multi_codepoint_covered']}")


if __name__ == "__main__":
    main()
