"""Varied words for recognizer training data (ADR-0037 ``text: v2`` and ``v3``, ADR-0039 ``v4``).

Up to RC7 about two thirds of all training words came from lists of about 50 words per language (106 for English), so
the recognizer hardly saw normal letter sequences. ``WordSampler`` draws from four sources instead:

- real words: ``lexicon/v2`` and ``lexicon/*.txt`` (authored, CC0-1.0) and ``lexicon/cldr`` (Unicode-3.0);
- new words from a chain over the units of those words (aksaras for Indic scripts, letters for English), so they follow
  the language's own spelling patterns;
- evenly spread syllables or letters, so rare characters keep their share;
- numbers, dates and prices (``corpus.TextSampler.numeric_token``).

Punctuation is attached as in running text. ``v3`` fixes what the v2-trained model got wrong on real validation pages:
it adds dandas (also as separate marks, as they are printed), verse numbers and dashes, never draws letters the language
does not use (Hindi was read with the South Indian short e and o), and draws fewer evenly spread syllables, which made
rare letters look common. ``v4`` adds ``lexicon/words``: 25,000 real words per language in frequency order (CC0-1.0),
which become the main source and also teach the chain its spelling patterns. Evaluation text (Wikisource) is never a
source.
"""

from __future__ import annotations

from collections import defaultdict
from functools import cache

import numpy as np

from strataocr.core.aksara import aksaras, category
from strataocr.core.unicode import LANGUAGE_SCRIPTS, ZWJ, ZWNJ, normalize
from strataocr.synthetic.corpus import DANDA_LANGS, LEXICON_DIR, TextSampler, lexicon, script_inventory

SOURCES = ("real", "chain", "spread", "number")
SOURCE_P = (0.37, 0.40, 0.15, 0.08)
SOURCE_P_V3 = (0.40, 0.45, 0.07, 0.08)
SOURCE_P_V4 = (0.62, 0.23, 0.07, 0.08)
LARGE_SHARE = 0.85  # v4: of real words; the rest are drawn as in v3
AUTHORED_SHARE = 0.65  # of real words; the rest are CLDR names
FREE_STEP = 0.25  # chance that a chain step ignores the preceding unit: new combinations
JOIN_P = {"ta": 0.15, "te": 0.2, "kn": 0.2, "ml": 0.25}  # two words written as one; 0.05 for other Indic languages
MAX_UNITS = 12
AFTER = ((",", 0.40), (".", 0.24), (";", 0.06), (":", 0.05), ("?", 0.05), ("!", 0.04), ("-", 0.06), ("”", 0.03),
         ('"', 0.03), ("’", 0.015), (")", 0.025))
BEFORE = (("“", 0.3), ('"', 0.25), ("‘", 0.15), ("(", 0.3))
DASHES = (("—", 0.6), ("–", 0.2), ("-", 0.2))
VERSE_LANGS = frozenset(("hi", "bn", "pa"))  # dandas are everyday punctuation; elsewhere only in quoted verse
MARK_P = 0.035  # v3: share of words that are a separate mark (0.01 outside VERSE_LANGS)
# Letters of the Unicode block that the language does not write, or only in names that the real words already cover.
UNUSED = {
    "hi": "ऄऌऍऎऒऩऱऴॄॅॆॊ", "mr": "ऄऌऍऎऒऩऴॄॅॆॊ", "bn": "ঌৄ", "gu": "ઌઍૄૅ", "te": "ఌఴౄ", "kn": "ಌೄ", "ml": "ഌഩഺൄ",
}
LATIN = "abcdefghijklmnopqrstuvwxyz"


def _visible(word: str) -> str:
    """Without joiners that draw nothing: at the edges of a word, or not next to a virama."""
    word = word.strip(ZWNJ + ZWJ)
    return "".join(c for i, c in enumerate(word)
                   if c not in (ZWNJ, ZWJ) or "Virama" in (category(word[i - 1]), category(word[i + 1])))


def _read(name: str, lang: str) -> list[str]:
    return [_visible(normalize(w)) for w in (LEXICON_DIR / name / f"{lang}.txt").read_text(encoding="utf-8").split()]


@cache
def word_lists(lang: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """(authored words, CLDR words), sorted so that draws are reproducible."""
    old = [w for entry in lexicon(lang) for w in entry.split()]
    return tuple(sorted({*old, *_read("v2", lang)})), tuple(sorted(set(_read("cldr", lang))))


@cache
def large_list(lang: str) -> tuple[tuple[str, ...], np.ndarray]:
    """(words in frequency order, cumulative chance). Weights fall with the square root of the rank: common words stay
    more frequent, but far less so than in running text, so most draws are different words."""
    words = tuple((LEXICON_DIR / "words" / f"{lang}.txt").read_text(encoding="utf-8").split())
    p = 1 / np.sqrt(np.arange(len(words)) + 10.0)
    return words, np.cumsum(p / p.sum())


class _Chain:
    """Unit-by-unit word generator with one unit of context (two for English letters)."""

    def __init__(self, words: list[list[str]], order: int):
        self.order = order
        follow: dict[tuple[str, ...], list[str]] = defaultdict(list)
        for units in words:
            ctx = ("^",) * order
            for u in [*units, "$"]:
                follow[ctx].append(u)
                ctx = (*ctx, u)[1:]
        self.follow = dict(follow)
        self.inner = [u for units in words for u in [*units[1:], "$"]]  # keeps the natural word length

    def draw(self, rng: np.random.Generator, free: float) -> str:
        ctx = ("^",) * self.order
        out: list[str] = []
        while len(out) < MAX_UNITS:
            options = self.follow.get(ctx)
            if options is None or (out and rng.random() < free):
                u = self.inner[int(rng.integers(0, len(self.inner)))]
            else:
                u = options[int(rng.integers(0, len(options)))]
            if u == "$":
                break
            out.append(u)
            ctx = (*ctx, u)[1:]
        return "".join(out)


@cache
def _chain(lang: str, large: bool = False) -> _Chain:
    authored, cldr = word_lists(lang)
    words = [*authored * 4, *cldr]  # CLDR names are mostly foreign; everyday words must set the spelling patterns
    if large:
        words = [*authored, *large_list(lang)[0]]
    if lang == "en":
        return _Chain([list(w.lower()) for w in words if w.isalpha()], 2)
    return _Chain([aksaras(w) for w in words], 1)


def _pick(options: tuple[tuple[str, float], ...], rng: np.random.Generator) -> str:
    p = np.array([w for _, w in options])
    return options[int(rng.choice(len(options), p=p / p.sum()))][0]


class WordSampler(TextSampler):
    """``TextSampler`` with the varied word sources. Numbers keep the v1 rules."""

    def __init__(self, version: str = "v2") -> None:
        if version not in ("v2", "v3", "v4"):
            raise ValueError(f"unknown word rules {version!r}")
        super().__init__(syllables="v2")
        self.v3 = version in ("v3", "v4")  # v4 keeps the v3 rules for marks and letters
        self.v4 = version == "v4"
        self.source_p = {"v2": SOURCE_P, "v3": SOURCE_P_V3, "v4": SOURCE_P_V4}[version]

    def _large(self, lang: str, rng: np.random.Generator) -> str:
        words, cumulative = large_list(lang)
        return words[min(int(np.searchsorted(cumulative, rng.random(), side="right")), len(words) - 1)]

    def _spread(self, lang: str, rng: np.random.Generator) -> str:
        unused = UNUSED.get(lang, "") if self.v3 else ""
        while True:
            w = self.syllable_word(LANGUAGE_SCRIPTS[lang], rng)
            if not any(c in unused for c in w):
                return w

    def _mark(self, lang: str, rng: np.random.Generator) -> str:
        """A mark printed on its own: a danda, a verse number between double dandas, or a dash."""
        r = rng.random()
        if lang == "en" or r < 0.15:
            return _pick(DASHES, rng)
        if r < 0.60:
            return "।"
        if r < 0.82:
            return "॥"
        n = str(int(rng.integers(1, 200)))
        if rng.random() < 0.8:
            n = "".join(script_inventory(LANGUAGE_SCRIPTS[lang]).digits[int(c)] for c in n)
        return f"॥{n}॥"

    def _plain(self, lang: str, rng: np.random.Generator) -> str:
        kind = SOURCES[int(rng.choice(len(SOURCES), p=self.source_p))]
        if kind == "number":
            return self.numeric_token(lang, rng)
        if kind == "real":
            if self.v4 and rng.random() < LARGE_SHARE:
                return self._large(lang, rng)
            authored, cldr = word_lists(lang)
            words = authored if rng.random() < AUTHORED_SHARE else cldr
            return words[int(rng.integers(0, len(words)))]
        if kind == "chain":
            return _chain(lang, self.v4).draw(rng, 0.05 if lang == "en" else FREE_STEP)
        if lang == "en":
            return "".join(LATIN[int(i)] for i in rng.integers(0, len(LATIN), int(rng.integers(1, 8))))
        return "".join(self._spread(lang, rng) for _ in range(1 + int(rng.random() < 0.3)))

    def word(self, lang: str, rng: np.random.Generator) -> str:
        if self.v3 and rng.random() < (MARK_P if lang in VERSE_LANGS else 0.01):
            return self._mark(lang, rng)
        w = self._plain(lang, rng)
        letters = any(c.isalpha() for c in w)
        if lang == "en" and letters:
            r = rng.random()
            w = w[:1].upper() + w[1:] if r < 0.2 else w.upper() if r < 0.3 else w
        elif letters and rng.random() < JOIN_P.get(lang, 0.05):
            if self.v4:
                w += self._large(lang, rng)
            else:
                authored, _ = word_lists(lang)
                w += authored[int(rng.integers(0, len(authored)))]
        r = rng.random()
        if r < 0.17:
            mark = _pick(AFTER, rng)
            if self.v3 and mark == "-" and rng.random() < 0.5:
                mark = _pick(DASHES, rng)
            elif mark == "." and lang in DANDA_LANGS and lang != "mr":
                mark = "॥" if self.v3 and rng.random() < 0.15 else "।"
            w += mark
        elif r < 0.20:
            w = _pick(BEFORE, rng) + w
        return normalize(w)
