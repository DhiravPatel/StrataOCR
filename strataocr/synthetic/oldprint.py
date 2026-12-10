"""Old print conventions for synthetic pages (T-103, ``PagesConfig.old_print``).

Many real books in the evaluation set were printed before about 1960, and RC8 misreads what is old about them
(found on the real VALIDATION pages, ADR-0037 amendment of session 38). Words never come from those pages; only the
error types do. Two kinds of change are made on a page set in old print:

Old spellings change the word and its label:
- Telugu: the half nasal ``ఁ`` (arasunna) after a syllable that ends in a vowel, before a consonant or at the end
  of the word (``వాఁడు``). It is in every old Telugu book of the set, and RC8 never reads it.
- Malayalam: the dot reph ``ൎ`` for the chillu ``ർ`` before a consonant (``കൎമ്മം``), and words that end in
  ``ു`` or ``ു്`` where modern spelling ends in a bare virama (``അതു`` for ``അത്``).

Old letter forms change only the drawing, never the label:
- Hindi: the old ("Calcutta") ``अ``, which looks like ``ग्र``. ``आ``, ``ओ`` and ``औ`` were printed as that ``अ`` with a
  vowel sign (``ग्रौर`` for ``और``). RC8 reads them as ``क``, ``ऋ`` or ``ग्र``. No font in the inventory has this form,
  so ``ग्र`` is drawn in its place.
- Gujarati: ``ો`` and ``ૌ`` set as two pieces, the ``ે``/``ૈ`` sign over the consonant and then the ``ા`` bar
  (``હતેા``). Fonts shape that sequence without a dotted circle.
"""

from __future__ import annotations

import numpy as np

from strataocr.core.aksara import aksaras, category

LANGS = frozenset(("hi", "gu", "te", "ml"))
TELUGU_WORD_P = 0.3  # share of words on an old Telugu page that get an arasunna
TELUGU_END_P = 0.4  # of those, at the end of the word (real books: about 40 %)
MALAYALAM_U_VIRAMA_P = 0.25  # old ending written u + virama (the rest plain u)

ARASUNNA = "ఁ"
DOT_REPH = "ൎ"
CHILLU_RR = "ർ"
ML_VIRAMA = "്"
ML_U = "ു"

_DRAW = {
    "hi": str.maketrans({"अ": "ग्र", "आ": "ग्रा", "ओ": "ग्रो", "औ": "ग्रौ"}),
    "gu": str.maketrans({"ો": "ેા", "ૌ": "ૈા"}),
}
_VOWEL_END = frozenset(("Consonant", "Vowel_Dependent", "Vowel_Independent"))


def old_drawing(text: str, lang: str) -> str:
    """The text to draw for ``text`` on an old-print page of ``lang`` (the label stays ``text``)."""
    table = _DRAW.get(lang)
    return text.translate(table) if table else text


def _telugu(word: str, rng: np.random.Generator) -> str:
    units = aksaras(word)
    telugu = [i for i, u in enumerate(units) if "ఀ" <= u[0] <= "౿"]
    if not telugu:
        return word
    last = telugu[-1]  # the end of the word, before any trailing punctuation
    spots = [i for i in telugu[:-1]
             if category(units[i][-1]) in _VOWEL_END and category(units[i + 1][0]) == "Consonant"]
    if category(units[last][-1]) in _VOWEL_END:
        spots.append(last)
    if not spots or rng.random() >= TELUGU_WORD_P:
        return word
    end = [i for i in spots if i == last]
    inner = [i for i in spots if i != last]
    pool = end if end and (not inner or rng.random() < TELUGU_END_P) else inner
    i = pool[int(rng.integers(0, len(pool)))]
    units[i] += ARASUNNA
    return "".join(units)


def _malayalam(word: str, rng: np.random.Generator) -> str:
    out = []
    for i, c in enumerate(word):
        nxt = word[i + 1] if i + 1 < len(word) else ""
        out.append(DOT_REPH if c == CHILLU_RR and nxt and category(nxt) == "Consonant" else c)
    w = "".join(out)
    # A word that ends in consonant + virama ("അത്"); trailing punctuation stays after the new ending.
    core = w.rstrip(".,;:!?\"'”’)-—–")
    tail = w[len(core):]
    if len(core) >= 2 and core[-1] == ML_VIRAMA and category(core[-2]) == "Consonant":
        end = ML_U + ML_VIRAMA if rng.random() < MALAYALAM_U_VIRAMA_P else ML_U
        w = core[:-1] + end + tail
    return w


def old_spelling(word: str, lang: str, rng: np.random.Generator) -> str:
    """``word`` as an old-print page of ``lang`` spells it. Draws from ``rng`` only for Telugu and Malayalam."""
    if lang == "te":
        return _telugu(word, rng)
    if lang == "ml":
        return _malayalam(word, rng)
    return word
