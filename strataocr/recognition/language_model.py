"""Letter-sequence language model that re-ranks uncertain word readings (T-105, ADR-0040).

The recognizer reads each word from its picture alone, so when two readings look almost alike it cannot know which one
is spelled like the language. ``WordLanguageModel`` re-ranks the recognizer's own best readings of a word by

    log P(reading | picture) + weight * log P(letters) + LENGTH_BONUS * letters + WORD_BONUS * known words

where P(letters) is an interpolated (Witten-Bell) five-gram model over the CC0-1.0 word lists in
``synthetic/lexicon/words``. It never proposes a reading the recognizer did not produce. Words read with high
confidence, words with digits and words that mix scripts are left alone. Languages that share a script share one
model, because the language of a page is not known. No network, no model file: the lists ship with the package and load
on first use.
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from collections.abc import Sequence
from functools import cache
from pathlib import Path

import torch

from strataocr.core.unicode import LANGUAGE_SCRIPTS, char_script

WORDS_DIR = Path(__file__).resolve().parents[1] / "synthetic" / "lexicon" / "words"
ORDER = 5
BEAM = 16
MIN_LOG_PROB = -7.0  # tokens less likely than this at a time step are not searched
CONFIDENT = 0.98  # a word whose weakest letter reaches this score is kept as read
# Chosen on the REAL validation split, with a weight (``PipelineConfig.lm_weight``) of 0.5; the result is flat around
# them (weight 0.5-0.8, length bonus 0.8-1.25, word bonus 1-2.5).
LENGTH_BONUS = 1.0
WORD_BONUS = 1.0
UNSEEN = 1 / 120  # chance of a letter in a context never seen: about one over the letters of a script
_SEGMENT = re.compile(r"[^\W\d_](?:[^\W\d_]|[\u0900-\u0963\u0966-\u0dff\u200c\u200d'’])*")
_INF = -math.inf


def _log_add(a: float, b: float) -> float:
    if a < b:
        a, b = b, a
    return a if b == _INF else a + math.log1p(math.exp(b - a))


def n_best(row: torch.Tensor, allowed: list[bool], blank: int, beam: int = BEAM) -> list[tuple[tuple[int, ...], float]]:
    """CTC prefix beam search over one word. ``row``: (time, tokens) log-probabilities; ``allowed``: usable tokens.
    Returns (token ids, log-probability), best first."""
    beams: dict[tuple[int, ...], tuple[float, float]] = {(): (0.0, _INF)}  # prefix -> (ends in blank, ends in token)
    keep = torch.tensor(allowed)
    values, best = row.masked_fill(~keep, _INF).max(dim=-1)
    usable = (row > MIN_LOG_PROB) & keep
    for t in range(row.shape[0]):
        ids = usable[t].nonzero().flatten()
        options = list(zip(ids.tolist(), row[t, ids].tolist(), strict=True)) or [(int(best[t]), float(values[t]))]
        nxt: dict[tuple[int, ...], list[float]] = {}
        for prefix, (p_blank, p_token) in beams.items():
            total = _log_add(p_blank, p_token)
            last = prefix[-1] if prefix else None
            for k, p in options:
                if k == blank:
                    e = nxt.setdefault(prefix, [_INF, _INF])
                    e[0] = _log_add(e[0], total + p)
                elif k == last:
                    e = nxt.setdefault(prefix, [_INF, _INF])
                    e[1] = _log_add(e[1], p_token + p)
                    if p_blank > _INF:
                        e = nxt.setdefault((*prefix, k), [_INF, _INF])
                        e[1] = _log_add(e[1], p_blank + p)
                else:
                    e = nxt.setdefault((*prefix, k), [_INF, _INF])
                    e[1] = _log_add(e[1], total + p)
        ranked = sorted(((q, _log_add(*e), e) for q, e in nxt.items()), key=lambda x: (-x[1], x[0]))[:beam]
        beams = {q: (e[0], e[1]) for q, _, e in ranked}
    return sorted(((q, _log_add(*e)) for q, e in beams.items()), key=lambda x: (-x[1], x[0]))


class _ScriptModel:
    def __init__(self, languages: tuple[str, ...]):
        self.words: set[str] = set()
        self.counts: list[dict[str, Counter[str]]] = [defaultdict(Counter) for _ in range(ORDER)]
        for lang in languages:
            text = (WORDS_DIR / f"{lang}.txt").read_text(encoding="utf-8")
            for rank, raw in enumerate(text.split()):
                word = raw.lower()
                self.words.add(word)
                weight = 1 + 30 / math.sqrt(rank + 10)  # frequency order, strongly flattened
                padded = "^" * (ORDER - 1) + word + "$"
                for i in range(ORDER - 1, len(padded)):
                    for n in range(ORDER):
                        self.counts[n][padded[i - n:i]][padded[i]] += weight  # type: ignore[assignment]
        self.totals = [{h: (sum(c.values()), len(c)) for h, c in level.items()} for level in self.counts]

    def _p(self, history: str, char: str) -> float:
        p = UNSEEN
        for n in range(ORDER):
            h = history[len(history) - n:]
            total = self.totals[n].get(h)
            if total is None:
                break
            seen = total[0] / (total[0] + 2 * total[1])
            p = seen * self.counts[n][h][char] / total[0] + (1 - seen) * p
        return p

    def log_p(self, word: str) -> float:
        padded = "^" * (ORDER - 1) + word + "$"
        return sum(math.log(self._p(padded[i - ORDER + 1:i], padded[i])) for i in range(ORDER - 1, len(padded)))

    def bonus(self, text: str, weight: float) -> float:
        out = 0.0
        for segment in _SEGMENT.findall(text):
            word = segment.lower()
            out += weight * self.log_p(word) + LENGTH_BONUS * (len(word) + 1)
            if len(word) > 1 and word in self.words:
                out += WORD_BONUS
        return out


@cache
def _model(script: str) -> _ScriptModel | None:
    languages = tuple(sorted(lang for lang, s in LANGUAGE_SCRIPTS.items() if s == script))
    return _ScriptModel(languages) if languages else None


class WordLanguageModel:
    """Re-ranks one word reading. Stateless apart from the shared, lazily loaded script models."""

    def __init__(self, weight: float):
        if not 0 < weight <= 5:
            raise ValueError("the language model weight must be in (0, 5]")
        self.weight = weight

    def choose(self, text: str, rows: Sequence[torch.Tensor], tokens: Sequence[str], scripts: list[str],
               blank: int) -> str:
        """``text``: the first recognizer's reading; ``rows``: (time, tokens) log-probabilities on the CPU, one per
        recognizer (ADR-0041: every recognizer proposes readings and scores all of them, with equal say);
        ``scripts``: script of every token ("blank" for the blank). Returns the best reading, never empty.
        Numbers and marks get no language score, so with one recognizer they stay as read."""
        present = {char_script(c) for c in text} - {"Common", "Inherited"}
        if len(present) > 1:
            return text
        plain = not present or any(c.isdigit() for c in text)
        model = None if plain else _model(next(iter(present)))
        if model is None and len(rows) == 1:
            return text
        allowed = [s in ("blank", "Common", "Inherited") or s in present for s in scripts]
        found = [n_best(row, allowed, blank) for row in rows]
        if len(rows) == 1:
            scored = found[0]
        else:
            ids = sorted({q for best in found for q, _ in best if q})
            if not ids:
                return text
            scored = list(zip(ids, reading_log_probs(rows, ids, blank), strict=True))
        readings = [("".join(tokens[k] for k in q), p) for q, p in scored]
        return max(readings, key=lambda r: r[1] + (model.bonus(r[0], self.weight) if model else 0.0))[0].strip() or text


def reading_log_probs(rows: Sequence[torch.Tensor], readings: list[tuple[int, ...]], blank: int) -> list[float]:
    """Mean over the recognizers of log P(reading | picture), summed over all CTC alignments."""
    targets = torch.tensor([k for q in readings for k in q], dtype=torch.long)
    lengths = torch.tensor([len(q) for q in readings])
    total = torch.zeros(len(readings))
    for row in rows:
        steps = torch.full((len(readings),), row.shape[0])
        total -= torch.nn.functional.ctc_loss(row.unsqueeze(1).expand(-1, len(readings), -1), targets, steps, lengths,
                                              blank=blank, reduction="none")
    return (total / len(rows)).tolist()


def aligned_scores(old: str, new: str, scores: list[float]) -> list[float]:
    """Scores for a changed reading: unchanged letters keep theirs, changed ones get the word's weakest score, so a
    corrected word is never reported as more certain than the recognizer was."""
    from difflib import SequenceMatcher

    out = [min(scores, default=0.0)] * len(new)
    if len(scores) == len(old):
        for m in SequenceMatcher(None, old, new, autojunk=False).get_matching_blocks():
            out[m.b:m.b + m.size] = scores[m.a:m.a + m.size]
    return out
