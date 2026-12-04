"""Low-confidence spans of a recognized line (spec v2 REQ-OCR-006, §14.4, §17).

Scores are the recognizer's raw per-code-point posteriors (max posterior of the emitted CTC token): they are not
calibrated probabilities. Span offsets are in **extended grapheme clusters** of the line text (spec v2 §17), so a
client can highlight whole visible characters. A grapheme's score is the lowest score of its code points; code points
without a score (the spaces the pipeline inserts between words) never start or extend a span.
"""

from __future__ import annotations

from collections.abc import Sequence

from strataocr.core.unicode import graphemes


def word_char_scores(raw_text: str, char_scores: Sequence[float], word_score: float) -> list[float]:
    """Per-code-point scores of ``raw_text.strip()``. Falls back to the word score for every code point when the
    decoder's scores do not align one-to-one with its text (never invents finer detail than it has)."""
    stripped = raw_text.strip()
    if len(char_scores) != len(raw_text):
        return [word_score] * len(stripped)
    lead = len(raw_text) - len(raw_text.lstrip())
    return [float(s) for s in char_scores[lead:lead + len(stripped)]]


def low_confidence_spans(text: str, cp_scores: Sequence[float | None], threshold: float
                         ) -> tuple[float | None, list[tuple[int, int, float]]]:
    """(lowest score, spans) for ``text`` whose code points carry ``cp_scores`` (None = unscored).

    Spans are maximal runs of graphemes scoring below ``threshold``: ``(start, end_exclusive, min score)``."""
    if len(cp_scores) != len(text):
        raise ValueError("one score per code point is required")
    scored = [s for s in cp_scores if s is not None]
    spans: list[tuple[int, int, float]] = []
    pos, start, low = 0, -1, 1.0
    for gi, g in enumerate(graphemes(text)):
        vals = [s for s in cp_scores[pos:pos + len(g)] if s is not None]
        pos += len(g)
        gscore = min(vals) if vals else None
        if gscore is not None and gscore < threshold:
            if start < 0:
                start, low = gi, gscore
            else:
                low = min(low, gscore)
        elif start >= 0:
            spans.append((start, gi, round(low, 4)))
            start = -1
    if start >= 0:
        spans.append((start, len(graphemes(text)), round(low, 4)))
    return (round(min(scored), 4) if scored else None), spans
