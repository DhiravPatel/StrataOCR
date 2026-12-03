"""Text sampling for synthetic data.

Sources (all original to this repository, CC0-1.0):
- authored lexicons in ``lexicon/<lang>.txt``
- script syllable generators derived from Unicode block structure (consonant [+virama+consonant]
  [+vowel sign] [+anusvara]); these give character coverage beyond the lexicon
- structured tokens: numbers, prices, dates, identifiers, phone numbers, percentages

No external corpus text is used, so there is no copyright exposure in the labels.
"""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np

from strataocr.core.unicode import LANGUAGE_SCRIPTS, normalize

LEXICON_DIR = Path(__file__).parent / "lexicon"
CORPUS_VERSION = "corpus-v1"

# Unicode block base for the ISCII-parallel Indic blocks.
INDIC_BLOCK_BASE = {
    "Devanagari": 0x0900,
    "Bengali": 0x0980,
    "Gurmukhi": 0x0A00,
    "Gujarati": 0x0A80,
    "Tamil": 0x0B80,
    "Telugu": 0x0C00,
    "Kannada": 0x0C80,
    "Malayalam": 0x0D00,
}
MALAYALAM_CHILLUS = ("\u0d7a", "\u0d7b", "\u0d7c", "\u0d7d", "\u0d7e")  # ൺ ൻ ർ ൽ ൾ (atomic chillus)
DANDA_LANGS = {"hi", "mr", "bn", "pa"}
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


@cache
def lexicon(lang: str) -> tuple[str, ...]:
    path = LEXICON_DIR / f"{lang}.txt"
    words = [normalize(w.strip()) for w in path.read_text(encoding="utf-8").splitlines() if w.strip()]
    return tuple(words)


@dataclass(frozen=True)
class ScriptInventory:
    script: str
    vowels: tuple[str, ...]
    consonants: tuple[str, ...]
    vowel_signs: tuple[str, ...]
    virama: str
    anusvara: str | None
    digits: tuple[str, ...]


def _assigned(cp: int, *must_contain: str) -> str | None:
    ch = chr(cp)
    name = unicodedata.name(ch, "")
    if not name or not any(m in name for m in must_contain):
        return None
    return ch


@cache
def script_inventory(script: str, cmap: frozenset[int] | None = None) -> ScriptInventory:
    base = INDIC_BLOCK_BASE[script]

    def pick(lo: int, hi: int, *kinds: str) -> tuple[str, ...]:
        out = []
        for off in range(lo, hi + 1):
            ch = _assigned(base + off, *kinds)
            if ch is None or (cmap is not None and ord(ch) not in cmap):
                continue
            # Skip characters whose NFC form differs (composition exclusions such as nukta forms):
            # they are reachable via base+nukta sequences and would make labels non-canonical.
            if normalize(ch) != ch:
                continue
            out.append(ch)
        return tuple(out)

    anusvara = _assigned(base + 0x02, "ANUSVARA")
    return ScriptInventory(
        script=script,
        vowels=pick(0x05, 0x14, "LETTER"),
        consonants=pick(0x15, 0x39, "LETTER"),
        vowel_signs=pick(0x3E, 0x4C, "VOWEL SIGN"),
        virama=chr(base + 0x4D),
        anusvara=anusvara if anusvara and (cmap is None or ord(anusvara) in cmap) else None,
        digits=tuple(chr(base + 0x66 + i) for i in range(10)),
    )


class TextSampler:
    """Draws NFC-normalized text for a language using a numpy Generator (deterministic)."""

    def __init__(
        self,
        lexicon_weight: float = 0.65,
        syllable_weight: float = 0.2,
        numeric_weight: float = 0.15,
        native_digit_prob: float = 0.3,
        cmaps: dict[str, frozenset[int]] | None = None,
        syllables: str = "v1",
    ):
        if syllables not in ("v1", "v2"):
            raise ValueError(f"unknown syllable rules {syllables!r}")
        self.syllables = syllables
        total = lexicon_weight + syllable_weight + numeric_weight
        self.p = np.array([lexicon_weight, syllable_weight, numeric_weight]) / total
        self.native_digit_prob = native_digit_prob
        self.cmaps = cmaps or {}

    def syllable_word(self, script: str, rng: np.random.Generator) -> str:
        inv = script_inventory(script, self.cmaps.get(script))
        if self.syllables == "v2" and script in ("Tamil", "Malayalam"):
            return self._syllable_word_v2(inv, rng)
        out = []
        for i in range(int(rng.integers(1, 4))):
            if i == 0 and inv.vowels and rng.random() < 0.15:
                out.append(str(rng.choice(inv.vowels)))
                continue
            syl = str(rng.choice(inv.consonants))
            if rng.random() < 0.15:
                syl += inv.virama + str(rng.choice(inv.consonants))
            if inv.vowel_signs and rng.random() < 0.6:
                syl += str(rng.choice(inv.vowel_signs))
            if inv.anusvara and rng.random() < 0.1:
                syl += inv.anusvara
            out.append(syl)
        return normalize("".join(out))

    def _syllable_word_v2(self, inv: ScriptInventory, rng: np.random.Generator) -> str:
        """T-066 orthographic syllables for Tamil and Malayalam (v1 is kept byte-identical for earlier datasets).

        - Tamil: no anusvara (U+0B82 is not used in modern Tamil, and it is drawn as a dot above, like the pulli, so
          v1 labelled one glyph two ways); a syllable may end in a dead consonant with pulli (ம், ன்), as most Tamil
          words do.
        - Malayalam: the last syllable may end in an atomic chillu (ൽ ൻ ർ ൾ ൺ) or a virama (ഉണ്ട്).
        """
        n = int(rng.integers(1, 4))
        out = []
        for i in range(n):
            if i == 0 and inv.vowels and rng.random() < 0.15:
                out.append(str(rng.choice(inv.vowels)))
                continue
            syl = str(rng.choice(inv.consonants))
            if rng.random() < 0.15:
                syl += inv.virama + str(rng.choice(inv.consonants))
            r = rng.random()
            if inv.script == "Tamil":
                if r < 0.3:
                    syl += inv.virama
                elif r < 0.85 and inv.vowel_signs:
                    syl += str(rng.choice(inv.vowel_signs))
            else:
                if r < 0.6 and inv.vowel_signs:
                    syl += str(rng.choice(inv.vowel_signs))
                elif inv.anusvara and r < 0.7:
                    syl += inv.anusvara
                if i == n - 1 and rng.random() < 0.25:
                    syl += inv.virama if rng.random() < 0.4 else str(rng.choice(MALAYALAM_CHILLUS))
            out.append(syl)
        return normalize("".join(out))

    def numeric_token(self, lang: str, rng: np.random.Generator) -> str:
        kind = int(rng.integers(0, 8))
        if kind == 0:
            tok = str(int(rng.integers(0, 10_000)))
        elif kind == 1:
            tok = f"{rng.integers(0, 100_000) / 100:.2f}"
        elif kind == 2:
            v = int(rng.integers(1, 10_000_000))
            tok = ("₹" if rng.random() < 0.6 else "$") + f"{v:,}"
        elif kind == 3:
            tok = f"{rng.integers(1, 29):02d}/{rng.integers(1, 13):02d}/{rng.integers(1990, 2031)}"
        elif kind == 4:
            tok = f"{rng.integers(1, 29):02d}-{MONTHS[int(rng.integers(0, 12))]}-{rng.integers(1990, 2031)}"
        elif kind == 5:
            prefix = ["INV", "REF", "ID", "NO", "GST", "PO"][int(rng.integers(0, 6))]
            tok = f"{prefix}-{rng.integers(1000, 99999)}"
        elif kind == 6:
            tok = f"+91 {rng.integers(70000, 99999)} {rng.integers(10000, 99999)}"
        else:
            tok = f"{rng.integers(0, 100)}%"
        script = LANGUAGE_SCRIPTS[lang]
        if script in INDIC_BLOCK_BASE and kind in (0, 1, 3) and rng.random() < self.native_digit_prob:
            digits = script_inventory(script, self.cmaps.get(script)).digits
            tok = "".join(digits[int(c)] if c.isdigit() else c for c in tok)
        return tok

    def word(self, lang: str, rng: np.random.Generator) -> str:
        kind = int(rng.choice(3, p=self.p))
        script = LANGUAGE_SCRIPTS[lang]
        if kind == 1 and script in INDIC_BLOCK_BASE:
            return self.syllable_word(script, rng)
        if kind == 2:
            return self.numeric_token(lang, rng)
        words = lexicon(lang)
        w = words[int(rng.integers(0, len(words)))]
        if lang == "en":
            r = rng.random()
            if r < 0.2:
                w = w.capitalize()
            elif r < 0.27:
                w = w.upper()
        return w

    def line(
        self,
        lang: str,
        rng: np.random.Generator,
        min_words: int = 1,
        max_words: int = 6,
        mix_lang: str | None = None,
        mix_prob: float = 0.0,
    ) -> str:
        n = int(rng.integers(min_words, max_words + 1))
        words = []
        for _ in range(n):
            if mix_lang and rng.random() < mix_prob:
                words.append(self.word(mix_lang, rng))
            else:
                words.append(self.word(lang, rng))
        text = " ".join(words)
        r = rng.random()
        if r < 0.08:
            text += "।" if lang in DANDA_LANGS else "."
        elif r < 0.12:
            text += ":"
        elif r < 0.15:
            text += ","
        return normalize(text)
