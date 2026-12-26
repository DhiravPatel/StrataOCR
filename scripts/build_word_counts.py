"""Count the words of real training pages for the language model (``PipelineConfig.word_counts``).

Pages of evaluation books and pages with their text are left out, and a manifest that may not be used for training is
refused. The result goes to ``artifacts/word-counts/<name>/`` and is used with ``--set word_counts=<name>``; an existing
name is never overwritten.

Usage: python scripts/build_word_counts.py --name old-books-v1 \\
           --manifest datasets/real/strata-train-wikisource-r3/manifest.yaml \\
           --evaluation datasets/real/strata-real-wikisource/manifest.yaml
"""

from __future__ import annotations

import argparse

from strataocr.recognition.word_counts import build_word_counts, counts_dir


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--manifest", action="append", required=True, help="training pages (repeatable)")
    ap.add_argument("--evaluation", action="append", required=True, help="evaluation set (repeatable)")
    ap.add_argument("--min-count", type=int, default=1, help="leave out words seen less often than this")
    ap.add_argument("--artifacts", default="artifacts")
    args = ap.parse_args()
    out = counts_dir(args.artifacts, args.name)
    if out.exists():
        ap.error(f"{out} already exists; choose another name")
    index = build_word_counts(args.manifest, args.evaluation, out, args.min_count)
    for lang, f in index["files"].items():
        print(f"{lang}: {f['words']} words, {f['running_words']} running words")
    print(f"{out}: {sum(s['pages'] for s in index['sources'])} pages, {index['pages_left_out']} left out by title, "
          f"{index['pages_with_evaluation_text']} by text")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
