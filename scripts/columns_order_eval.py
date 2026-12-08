"""Reading order on synthetic multi-column pages with the column handling off and on (ADR-0030).

Runs the served pipeline (active models) end to end on the pages of one layout of a page dataset and writes one
E2E report per setting. Used on the strata-synth-layout-v3 VALIDATION split (journal, newspaper) to measure what the
real book set cannot: these layouts are rare there.

    .venv/bin/python scripts/columns_order_eval.py --layout journal --split validation
    .venv/bin/python scripts/columns_order_eval.py --layout newspaper --settings on --set region_merge_overlap=0.5 \
        --label=-merge50   # extra pipeline options on top of every setting (ADR-0031)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from strataocr.evaluation import e2e_eval
from strataocr.pipeline.ocr import OCRPipeline, pipeline_config_with

SETTINGS = {
    # the reading order before ADR-0030 and ADR-0031
    "off": {"gutter_split": False, "region_column_order": False, "column_gap": 1.5, "region_merge_overlap": None,
            "region_merge_line_share": None},
    "on": {},
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="datasets/synthetic/strata-synth-layout-v3/manifest.yaml")
    ap.add_argument("--split", default="validation")
    ap.add_argument("--layout", required=True)
    ap.add_argument("--artifacts", default="artifacts")
    ap.add_argument("--layout-model", default=None, help="layout artifact dir (default: the active model)")
    ap.add_argument("--label", default="")
    ap.add_argument("--out-dir", default="benchmarks/reports/columns")
    ap.add_argument("--within-article", action="store_true",
                    help="newspapers: count only word pairs of the same article (a<n>...); the order BETWEEN articles "
                         "is the generator's packing order, which is not a reading order readers share")
    ap.add_argument("--settings", nargs="+", choices=sorted(SETTINGS), default=list(SETTINGS))
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="extra pipeline option applied on top of every setting (YAML value)")
    a = ap.parse_args()
    import yaml

    extra = {}
    for kv in a.set:
        k, _, v = kv.partition("=")
        extra[k.strip()] = yaml.safe_load(v)
    orig = e2e_eval.load_page_records
    if a.within_article:
        import re

        from strataocr.synthetic.pages import _block_key

        rank, agree = e2e_eval.gt_word_rank, e2e_eval.pairwise_order_agreement

        def article_rank(g, block_order):
            r = rank(g, block_order)
            m = re.match(r"a\d+", _block_key(g.category, g.group)) if r is not None else None
            return None if m is None else (m.group(0), *r)

        def per_article(pairs):
            groups: dict[str, list] = {}
            for gr, pr in pairs:
                groups.setdefault(gr[0], []).append((gr[1:], pr))
            c = t = 0
            for ps in groups.values():
                ci, ti = agree(ps)
                c, t = c + ci, t + ti
            return c, t

        e2e_eval.gt_word_rank, e2e_eval.pairwise_order_agreement = article_rank, per_article
        a.label += "-within-article"

    def only_layout(path, split):
        root, recs = orig(path, split)
        return root, [r for r in recs if r.meta.get("layout") == a.layout]

    e2e_eval.load_page_records = only_layout
    for name in a.settings:
        opts = {**SETTINGS[name], **extra}
        out = Path(a.out_dir) / f"{a.layout}-{a.split}-{name}{a.label}.json"
        if out.is_file():  # already measured (reports are immutable evidence)
            rep = json.loads(out.read_text(encoding="utf-8"))
        else:
            pipe = OCRPipeline.from_registry(a.artifacts, layout_ref=a.layout_model,
                                             config=pipeline_config_with(opts))
            rep = e2e_eval.evaluate_end_to_end(pipe, a.manifest, a.split, out_file=out)
        m = rep["metrics"]
        print(f"{a.layout} {name}: reading_order {m['reading_order_accuracy']} e2e_cer {m['e2e_cer']} "
              f"word_acc {m['word_accuracy']} pages {rep.get('pages')}", flush=True)


if __name__ == "__main__":
    main()
