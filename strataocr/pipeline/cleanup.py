"""Clean-up of word readings that need the rest of the line or page (ADR-0037).

The recognizer sees one word at a time, so some glyphs are ambiguous: a lone vertical stroke is a danda in a Hindi
line and the letter I in an English one. Ornaments and page borders are read as low-scoring words in some other script.
Rules only, no model; scores are kept (a merged code point gets the lower score).
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

from strataocr.core.unicode import dominant_script, normalize, script_histogram

if TYPE_CHECKING:
    from strataocr.pipeline.reading_order import Box

DANDA_SCRIPTS = frozenset(("Devanagari", "Bengali", "Gurmukhi"))
# Gurmukhi is left out of danda_attachments: its books here mostly print the danda attached already, and joining the
# rest lowered Punjabi word recall on real validation (-0.031 [-0.084, +0.003]).
ATTACH_SCRIPTS = frozenset(("Devanagari", "Bengali"))
NOISE_MAX_SHARE = 0.05
# The detector cuts the long words of these scripts in two. In the others joining helped no page and hurt a few.
CUT_SCRIPTS = frozenset(("Tamil", "Telugu", "Kannada", "Malayalam"))
# Two pieces of one word are closer than this x the word height (the median gap is near 0); joining words that stand
# further apart did more harm than good on real pages, whatever the word counts say.
CUT_GAP = 0.2
# Words printed over a line end (chosen on half of the books of 60 held-out pages, ADR-0045). Without a hyphen only
# books in ``CUT_SCRIPTS`` cut them.
HYPHENS = "-\u2010\u2011"
HYPHEN_LIKE = ".:;?\u2013\u2014"  # dashes, and what the reader takes a hyphen for now and then
HYPHEN_GAIN = 0.0  # a printed hyphen goes when the word counts find the word without it likelier than its two parts
# A cut word stands at the right margin. A line that ends further from it, in line heights, just ends there (verse).
LINE_END_GAP = 1.0
_END = r"(?=[\"'”’)]*$)"
# "II" is left alone (Roman numeral); "I" alone is far more often a danda in these scripts.
_DANDA = (
    (re.compile(r"(?:^|(?<=[ऀ-੿]))[l|।]{2}" + _END), "॥"),
    (re.compile(r"(?:^|(?<=[ऀ-੿]))[lI|]" + _END), "।"),
)
# Two vowel signs on one letter are not valid spelling: the reader saw the two strokes of one sign.
_SIGNS = (
    (re.compile("ેા|ાે"), "ો"), (re.compile("ૈા|ાૈ"), "ૌ"),
    (re.compile("ेा|ाे"), "ो"), (re.compile("ैा|ाै"), "ौ"),
)


def _replace(text: str, scores: list[float], rules: Sequence[tuple[re.Pattern[str], str]]) -> tuple[str, list[float]]:
    for pattern, new in rules:
        for m in reversed(list(pattern.finditer(text))):
            a, b = m.span()
            text, scores = text[:a] + new + text[b:], [*scores[:a], min(scores[a:b]), *scores[b:]]
    return text, scores


def clean_word(text: str, scores: Sequence[float], line_script: str | None) -> tuple[str, list[float]]:
    """``text`` (with one score per code point) as it reads in a line written in ``line_script``."""
    out, sc = _replace(text, list(scores), _SIGNS)
    if line_script in DANDA_SCRIPTS:
        return _replace(out, sc, _DANDA)
    if line_script == "Latin" and out == "।":
        return "I", sc
    return out, sc


_LONE_DANDA = re.compile(r"[।॥]+[\"'”’)]*")


def ends_in_letter(text: str) -> bool:
    """True when ``text`` ends with a letter or sign of the danda scripts (not a digit, danda or other mark)."""
    c = text[-1:] if text else ""
    return "\u0900" <= c <= "\u0a7f" and unicodedata.category(c)[0] in "LM"


def danda_attachments(texts: Sequence[str], line_script: str | None) -> list[int]:
    """Indexes of words that are only a danda (or double danda), to be joined to the word before them in the line.

    Old books print a space before the danda ("थी ।"); standard spelling has none ("थी।"). Only in Devanagari and
    Bengali lines, and only after a word ending in a letter or sign, so verse numbers ("॥ १ ॥") and runs of dandas
    stay apart.
    """
    if line_script not in ATTACH_SCRIPTS:
        return []
    out = []
    for n in range(1, len(texts)):
        if _LONE_DANDA.fullmatch(texts[n]) and n - 1 not in out and ends_in_letter(texts[n - 1]):
            out.append(n)
    return out


def cut_words(texts: Sequence[str], gaps: Sequence[float], line_script: str | None,
              join_gain: Callable[[str, str], float | None], min_gain: float) -> list[int]:
    """Indexes of words to be joined to the word before them in the line: pieces of one word the detector cut in two.

    ``gaps``: the space before each word, in word heights (the first one is not looked at). ``join_gain`` says how much
    likelier two neighbours are as one word than as two (``WordLanguageModel.join_gain``)."""
    if line_script not in CUT_SCRIPTS:
        return []
    out = []
    before = texts[0] if texts else ""
    for n in range(1, len(texts)):
        gain = join_gain(before, texts[n]) if gaps[n] < CUT_GAP else None
        if gain is not None and gain > min_gain:
            out.append(n)
            before += texts[n]
        else:
            before = texts[n]
    return out


def _own_words(first: str, second: str) -> bool:
    """True for a word that is said twice ("ghar-ghar") and for a capital inside a word ("Anglo-Saxon")."""
    a, b = ("".join(c for c in x.lower() if unicodedata.category(c)[0] in "LM") for x in (first, second))
    return a == b or (second[0].isupper() and not (first + second).isupper())


def _over_line_end(left: str, right: str, join_gain: Callable[[str, str], float | None],
                   min_gain: float) -> str | None:
    """The whole word when ``left``, the last of a line, goes on as ``right`` in the next one, else None."""
    mark = left[-1] if left[-1] in HYPHENS + HYPHEN_LIKE else ""
    start = left.removesuffix(mark)
    gain = join_gain(start, right)
    if gain is None:
        return None
    own = _own_words(start, right)
    whole = normalize(start + right)  # the two halves of one vowel sign can meet at the cut
    if mark and mark in HYPHENS:
        return whole if gain > HYPHEN_GAIN and not own else left + right
    if gain <= min_gain or own:
        return None
    cut = mark not in right if mark else dominant_script(left) in CUT_SCRIPTS  # not initials: "i." "e."
    return whole if cut else None


def line_end_words(lines: Sequence[Sequence[str]], boxes: Sequence[Box],
                   join_gain: Callable[[str, str], float | None], min_gain: float) -> dict[int, str]:
    """The words of a block that are printed over a line end: {line: the whole word} for every line whose last word goes
    on in the next one. ``lines``: their words, ``boxes``: where they are; ``join_gain`` as in ``cut_words``.

    A printed hyphen joins the two parts and stays, as in "well-known", unless the word is known better without it.
    Without a hyphen, or with a mark that may be one, the word counts decide (``min_gain``)."""
    out: dict[int, str] = {}
    margin = max((b.x1 for b in boxes), default=0.0)
    for n in range(len(lines) - 1):
        box, below = boxes[n], boxes[n + 1]
        if (box.x1 < margin - LINE_END_GAP * box.h or below.cy < box.y1 or below.x1 <= box.x0  # beside it, not below
                or (n - 1 in out and len(lines[n]) == 1)):  # it already is the end of a word
            continue
        whole = _over_line_end(lines[n][-1], lines[n + 1][0], join_gain, min_gain)
        if whole is not None:
            out[n] = whole
    return out


def noise_words(readings: Sequence[tuple[str, float]], min_score: float, min_letters: int) -> set[int]:
    """Indexes of words to drop as ornament noise: scored below ``min_score`` and written in a non-Latin script that
    holds almost none (< 5 %) of the page's confidently read letters. A real second language on the page has
    confidently read words of its own, so it is kept. Pages with fewer than ``min_letters`` such letters are not judged.
    """
    sure: Counter[str] = Counter()
    for text, score in readings:
        if score >= min_score:
            sure += script_histogram(text)
    total = sum(sure.values())
    if total < min_letters:
        return set()
    out = set()
    for i, (text, score) in enumerate(readings):
        hist = script_histogram(text)
        if score < min_score and hist:
            script = hist.most_common(1)[0][0]
            if script != "Latin" and sure[script] < NOISE_MAX_SHARE * total:
                out.add(i)
    return out
