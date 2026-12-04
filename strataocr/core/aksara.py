"""Aksara (orthographic syllable) segmentation for the priority Indic scripts (spec v2 §3.4, ADR-0004 amendment).

An aksara is the visual unit a reader sees: a consonant cluster joined by viramas, with its nuktas, vowel signs and
modifiers. It is the headline unit for Indic error rates (spec v2 §13.1: CER over aksaras, "AER"). Grammar
(Devanagari family, spec v2 §3.4, with the documented refinements below)::

    AKSARA := REPHA? (CONS NUKTA* VIRAMA ZWJ?)* CONS NUKTA* DEPENDENT*
            | (VOWEL_INDEPENDENT | CONSONANT_DEAD | AVAGRAHA | NUMBER | ...) DEPENDENT*
    DEPENDENT := vowel sign | nukta | virama | bindu | visarga | tone/gemination/cantillation mark | medial | joiner

Categories come from the Unicode Indic_Syllabic_Category property (UCD pinned in ``indic_syllabic``, generated from
the vendored UCD file, not hand-typed). Characters outside those tables (Latin, digits, punctuation, spaces) are
segmented as extended grapheme clusters, so for non-Indic text aksaras equal graphemes.

Refinements to the simplified grammar, each because the visual unit differs:
- **ZWNJ after a virama ends the cluster.** It requests the explicit-virama (non-conjunct) form.
- **Malayalam virama + ZWJ ends the cluster.** It is the pre-Unicode-5.1 chillu encoding, a standalone letter.
- **Tamil virama does not join consonants** (the pulli is written and consonants are not stacked), except the two
  ligatures க்ஷ (KSSA) and ஸ்ரீ (SHRI).
- **A Malayalam dot reph (U+0D4E) joins the following consonant**, like a repha.
- Dependent marks with no base (a vowel sign after an independent vowel, or at the start) stay with the preceding
  unit, as in grapheme clustering, so no unit ever starts with a combining mark unless the text does.

Invariants (tests/unit/test_aksara.py, tests/property/test_properties.py): ``"".join(aksaras(s)) == s``; segmentation
is deterministic and independent of the installed ``regex`` version for Indic text.
"""

from __future__ import annotations

from bisect import bisect_right

import regex

from strataocr.core.indic_syllabic import RANGES, UCD_VERSION
from strataocr.core.unicode import ZWJ, ZWNJ, char_script

__all__ = ["UCD_VERSION", "aksaras", "category"]

_STARTS = [r[0] for r in RANGES]
_GRAPHEME_RE = regex.compile(r"\X")

CONSONANTS = frozenset({"Consonant", "Consonant_With_Stacker", "Consonant_Prefixed", "Consonant_Placeholder",
                        "Consonant_Head_Letter"})
REPHA = frozenset({"Consonant_Preceding_Repha"})
LINKERS = frozenset({"Virama", "Invisible_Stacker"})
DEPENDENTS = frozenset({
    "Vowel_Dependent", "Vowel", "Nukta", "Virama", "Pure_Killer", "Invisible_Stacker", "Bindu", "Visarga",
    "Tone_Mark", "Syllable_Modifier", "Gemination_Mark", "Cantillation_Mark", "Register_Shifter",
    "Consonant_Medial", "Consonant_Subjoined", "Consonant_Final", "Consonant_Succeeding_Repha", "Joiner",
    "Non_Joiner",
})
TAMIL_LIGATURES = ("க்ஷ", "ஸ்ரீ")  # க்ஷ, ஸ்ரீ


def category(ch: str) -> str | None:
    """Indic_Syllabic_Category of ``ch`` within the priority Indic blocks and joiners; None outside them."""
    cp = ord(ch)
    i = bisect_right(_STARTS, cp) - 1
    if i >= 0 and RANGES[i][0] <= cp <= RANGES[i][1]:
        return RANGES[i][2]
    return None


def _links(text: str, cons_pos: int, joiner: str | None, script: str) -> bool:
    """Does the virama after the consonant at ``cons_pos`` join it with the next consonant?"""
    if joiner == ZWNJ:
        return False
    if script == "Malayalam" and joiner == ZWJ:
        return False
    if script == "Tamil":
        return any(text.startswith(lig, cons_pos) for lig in TAMIL_LIGATURES)
    return True


def aksaras(text: str) -> list[str]:
    """Split ``text`` (NFC expected; any string accepted) into aksaras. ``"".join(result) == text``."""
    out: list[str] = []
    i, n = 0, len(text)
    while i < n:
        cat = category(text[i])
        if cat is None:
            m = _GRAPHEME_RE.match(text, i)
            j = m.end() if m else i + 1
            out.append(text[i:j])
            i = j
            continue
        j = i + 1
        if cat in REPHA and j < n and category(text[j]) in CONSONANTS:
            cat, j = "Consonant", j + 1
        if cat in CONSONANTS:
            cons_pos, script = j - 1, char_script(text[j - 1])
            while True:
                while j < n and category(text[j]) == "Nukta":
                    j += 1
                if j < n and category(text[j]) in LINKERS:
                    k = j + 1
                    joiner = text[k] if k < n and text[k] in (ZWJ, ZWNJ) else None
                    if joiner:
                        k += 1
                    if (k < n and category(text[k]) in CONSONANTS and char_script(text[k]) == script
                            and _links(text, cons_pos, joiner, script)):
                        cons_pos, j = k, k + 1
                        continue
                break
        while j < n and category(text[j]) in DEPENDENTS:
            j += 1
        out.append(text[i:j])
        i = j
    return out
