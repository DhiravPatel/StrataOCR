"""Build ``strataocr/synthetic/lexicon/words/<lang>.txt`` from CC0-1.0 text (T-104, ADR-0039).

Keeps single word forms in frequency order, never sentences. Sources, licence evidence and the download commands are in
``strataocr/synthetic/lexicon/words/README.md``. Input layout:

    <common-voice>/<language>/*.txt       one sentence per line
    <wikidata>/<lang>.labels.txt          article names and descriptions (CSV)
    <wikidata>/<lang>.lexemes.txt         one word form per line

Usage: python scripts/build_word_lexicon.py <common-voice> <wikidata> [--out DIR]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import unicodedata
from collections import Counter
from collections.abc import Iterator
from itertools import pairwise
from pathlib import Path

from strataocr.core.aksara import aksaras, category
from strataocr.core.unicode import LANGUAGE_SCRIPTS, normalize, scripts_in
from strataocr.synthetic.words import UNUSED, _visible

ROOT = Path(__file__).resolve().parents[1]
MAX_WORDS = 25_000  # per language
MAX_CHARS = 24
COMMON_VOICE_DIR = {"pa": "pa-IN"}
# Text copied from Wikisource: the real evaluation pages come from there, so it must never be a training source.
EXCLUDED = "wikisource"
# Older encoding of the Malayalam chillu letters and the Bengali khanda ta: consonant, virama, joiner.
OLD_FORMS = {"ണ്\u200d": "ൺ", "ന്\u200d": "ൻ", "ര്\u200d": "ർ", "ല്\u200d": "ൽ", "ള്\u200d": "ൾ",
             "ত্\u200d": "ৎ"}


def well_formed(word: str) -> bool:
    """False for typing errors that cannot be a word: a vowel sign without its letter, or two on one letter."""
    if unicodedata.category(word[0]).startswith("M"):
        return False
    if any(category(a) == category(b) == "Vowel_Dependent" for a, b in pairwise(word)):
        return False
    return word.isascii() or not any(unicodedata.category(u[0]).startswith("M") for u in aksaras(word))


def words_of(text: str, lang: str, allowed: frozenset[str]) -> Iterator[str]:
    """Words written only in letters and signs of the language's script, without surrounding punctuation."""
    text = normalize(text)
    if "\u200d" in text:
        for old, new in OLD_FORMS.items():
            text = text.replace(old, new)
    for raw in text.replace(",", " ").split():
        word = _visible(raw.strip("\"'“”‘’()[]{}<>.;:?!।॥|-–—…*/"))
        if 0 < len(word) <= MAX_CHARS and set(word) <= allowed and set(scripts_in(word)) == {LANGUAGE_SCRIPTS[lang]} \
                and well_formed(word):
            yield word


def allowed_chars(lang: str) -> frozenset[str]:
    vocab = json.loads((ROOT / "configs/recognition/vocab-v1.json").read_text(encoding="utf-8"))["tokens"]
    unused = UNUSED.get(lang, "")
    letters = {c for c in vocab if len(c) == 1 and not c.isnumeric() and c not in unused and c not in "।॥ "
               and (scripts_in(c) or c in "\u200c\u200d")}
    return frozenset(letters | (set("'’") if lang == "en" else set()))


def _count(files: list[Path], lang: str, allowed: frozenset[str]) -> Counter[str]:
    counts: Counter[str] = Counter()
    for path in files:
        if path.exists():
            with path.open(encoding="utf-8") as lines:
                for line in lines:
                    counts.update(words_of(line, lang, allowed))
    return counts


def build(lang: str, common_voice: Path, wikidata: Path) -> list[str]:
    allowed = allowed_chars(lang)
    files = sorted((common_voice / COMMON_VOICE_DIR.get(lang, lang)).glob("*.txt"))
    corpus = _count([f for f in files if EXCLUDED not in f.name], lang, allowed)
    ranked = sorted(corpus, key=lambda w: (-corpus[w], w))
    # A word seen once in a large corpus is often a typing error; small corpora need every word.
    frequent = [w for w in ranked if corpus[w] > 1]
    ranked = frequent if len(frequent) >= MAX_WORDS else ranked
    # Small corpora are filled up with names and descriptions by frequency, then with lexeme forms, which have no
    # frequency: those are ordered by hash, a reproducible random sample.
    labels = _count([wikidata / f"{lang}.labels.txt"], lang, allowed)
    ranked += sorted(labels.keys() - corpus.keys(), key=lambda w: (-labels[w], w))
    lexemes = _count([wikidata / f"{lang}.lexemes.txt"], lang, allowed)
    ranked += sorted(lexemes.keys() - corpus.keys() - labels.keys(),
                     key=lambda w: hashlib.sha256(w.encode()).digest())
    return ranked[:MAX_WORDS]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("common_voice", type=Path)
    ap.add_argument("wikidata", type=Path)
    ap.add_argument("--out", type=Path, default=ROOT / "strataocr/synthetic/lexicon/words")
    ap.add_argument("--lang", action="append", choices=sorted(LANGUAGE_SCRIPTS), help="only these (default: all)")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for lang in args.lang or sorted(LANGUAGE_SCRIPTS):
        words = build(lang, args.common_voice, args.wikidata)
        (args.out / f"{lang}.txt").write_text("\n".join(words) + "\n", encoding="utf-8")
        print(f"{lang}: {len(words)} words")


if __name__ == "__main__":
    main()
