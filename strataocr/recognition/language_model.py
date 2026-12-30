"""Letter-sequence language model that re-ranks uncertain word readings (T-105, ADR-0040).

The recognizer reads each word from its picture alone, so when two readings look almost alike it cannot know which one
is spelled like the language. ``WordLanguageModel`` re-ranks the recognizer's own best readings of a word by

    log P(reading | picture) + weight * log P(letters) + LENGTH_BONUS * letters + WORD_BONUS * known words

where P(letters) is an interpolated (Witten-Bell) five-gram model over the CC0-1.0 word lists in
``synthetic/lexicon/words``. It never proposes a reading the recognizer did not produce. Words read with high
confidence, words with digits and words that mix scripts are left alone. Languages that share a script share one
model, because the language of a page is not known. No network, no model file: the lists ship with the package and load
on first use.

With word counts from real training pages (``PipelineConfig.word_counts``, ``word_counts.py``) P(letters) becomes the
chance of the word: its count among the running words of old books, mixed with a letter model for words never seen.
The same score then also steers the search, so a likely word is not lost before its last letter is read. The letter
model is a Kneser-Ney six-gram model over the distinct words (``PipelineConfig.lm_letters``), or the
Witten-Bell five-gram model ADR-0047 began with.
"""

from __future__ import annotations

import math
import re
import threading
from collections import Counter
from collections.abc import Sequence
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch

from strataocr.core.unicode import LANGUAGE_SCRIPTS, char_script, normalize

if TYPE_CHECKING:
    from strataocr.recognition.word_counts import WordCounts

WORDS_DIR = Path(__file__).resolve().parents[1] / "synthetic" / "lexicon" / "words"
ORDER = 5
BEAM = 16
MIN_LOG_PROB = -7.0  # tokens less likely than this at a time step are not searched
CONFIDENT = 0.98  # a word whose weakest letter reaches this score is kept as read
# Chosen on the REAL validation split, with a weight (``PipelineConfig.lm_weight``) of 0.5; the result is flat around
# them (weight 0.5-0.8, length bonus 0.8-1.25, word bonus 1-2.5).
LENGTH_BONUS = 1.0
WORD_BONUS = 1.0
# With word counts, chosen on the REAL validation split:
COUNT_WEIGHT = 0.7
COUNT_LENGTH_BONUS = 2.0
# With the Kneser-Ney letter model (ADR-0047 amendment), chosen on half of the books of 100 REAL validation pages and of
# 100 other pages; flat around them (order 6-7, discount 0.65-0.95, weight 0.6-0.7).
KNESER_NEY = "kneser-ney"  # PipelineConfig.lm_letters
KN_ORDER = 6
KN_WEIGHT = 0.6
KN_DISCOUNT = 0.75
CACHE = 200_000  # remembered word and letter scores per script; emptied when full
UNSEEN = 1 / 120  # chance of a letter in a context never seen: about one over the letters of a script
_SEGMENT = re.compile(r"[^\W\d_](?:[^\W\d_]|[\u0900-\u0963\u0966-\u0dff\u200c\u200d'’])*")
_IN_WORD = re.compile(r"[^\W\d_]|[\u0900-\u0963\u0966-\u0dff\u200c\u200d'’]")
_INF = -math.inf
_START = "^" * (ORDER - 1)
_KN_START = "^" * (KN_ORDER - 1)
_BITS = 10  # of one letter in a packed letter sequence (up to 6 letters); a script has far fewer than 1023


def _log_add(a: float, b: float) -> float:
    if a < b:
        a, b = b, a
    return a if b == _INF else a + math.log1p(math.exp(b - a))


def _options(row: torch.Tensor, allowed: Sequence[bool] | np.ndarray) -> list[list[tuple[int, float]]]:
    """The tokens worth trying at every time step, with their log-probabilities; the best allowed one if none is."""
    keep, values = np.asarray(allowed, dtype=bool), row.numpy()
    steps, ids = np.nonzero((values > MIN_LOG_PROB) & keep)
    out: list[list[tuple[int, float]]] = [[] for _ in range(len(values))]
    for t, k, p in zip(steps.tolist(), ids.tolist(), values[steps, ids].tolist(), strict=True):
        out[t].append((k, p))
    if not all(out):
        most, best = row.masked_fill(~torch.from_numpy(keep), _INF).max(dim=-1)
        out = [o or [(int(best[t]), float(most[t]))] for t, o in enumerate(out)]
    return out


def words_of(text: str) -> list[str]:
    """The words of ``text`` as the language model sees them: letters and signs only, lower case."""
    return [m.lower() for m in _SEGMENT.findall(text)]


def n_best(row: torch.Tensor, allowed: Sequence[bool] | np.ndarray, blank: int, beam: int = BEAM,
           tokens: Sequence[str] = (), guide: _CountModel | None = None) -> list[tuple[tuple[int, ...], float]]:
    """CTC prefix beam search over one word. ``row``: (time, tokens) log-probabilities on the CPU; ``allowed``: usable
    tokens. ``guide`` (with the ``tokens``' text) adds its letter scores when the search decides which beginnings to
    keep. Returns (token ids, log-probability without the guide), best first.

    A beginning is a number (0: the empty one): its last token and the beginning before that are in ``ends`` and
    ``before``. Only the ``beam`` best of a step get a number, most extensions are dropped before."""
    before, ends = [0], [-1]
    longer: dict[tuple[int, int], int] = {}  # (beginning, token) -> the beginning with that token added
    guided, letters = [0.0], [guide.start if guide else ""]  # guide score and last letters of every beginning

    def ids(n: int) -> tuple[int, ...]:
        out = []
        while n:
            out.append(ends[n])
            n = before[n]
        return tuple(reversed(out))

    beams = [(0, 0.0, _INF, 0.0)]  # (beginning, log-probability of ending in blank, in its last token, of either)
    for options in _options(row, allowed):
        chance = dict(options)
        p_blank = chance.pop(blank, None)
        if p_blank is not None and not chance:  # most steps: surely a blank, so every beginning stays as it is
            beams = [(n, both + p_blank, _INF, both + p_blank) for n, _, _, both in beams]
            continue

        # Beginnings that stay: by a blank, by their last letter going on, or by their last letter read only now.
        now = {b[0]: b for b in beams}
        kept = []  # (rank, then as in beams)
        done = set()  # extensions that are one of these beginnings
        for n, _, in_token, both in beams:
            p = chance.get(ends[n])
            if p is None:
                if p_blank is not None:
                    x = both + p_blank
                    kept.append((x + guided[n], n, x, _INF, x))
                continue
            y = in_token + p
            shorter = now.get(before[n])
            if shorter is not None:
                y = _log_add(y, shorter[1 if ends[shorter[0]] == ends[n] else 3] + p)
                done.add((shorter[0], ends[n]))
            x = both + p_blank if p_blank is not None else _INF
            both = _log_add(x, y)
            kept.append((both + guided[n], n, x, y, both))
        least = min(kept)[0] if len(kept) >= beam else _INF  # what an extension must reach

        # Extensions by one token, likely tokens first. The same letter again needs a blank in between.
        added = []  # (rank, log-probability, beginning, token)
        if guide is None:
            likely = sorted(chance.items(), key=lambda x: -x[1])
            for n, in_blank, _, both in beams:
                last = ends[n]
                for k, p in likely:
                    q = both + p
                    if q < least:
                        break
                    if k == last:
                        if in_blank == _INF:
                            continue
                        q = in_blank + p
                    added.append((q, q, n, k))
        else:
            hopes = sorted(((p + guide.most(tokens[k]), p, k, tokens[k]) for k, p in chance.items()), reverse=True)
            for n, in_blank, _, both in beams:
                last, score, following = ends[n], guided[n], guide.following(letters[n])
                for hope, p, k, token in hopes:
                    if both + score + hope < least:
                        break
                    q = (in_blank if k == last else both) + p
                    if q > _INF:
                        step = following.get(token) or guide.step(letters[n], token)
                        added.append((q + (score + step[0]), q, n, k))
        if done:
            added = [x for x in added if (x[2], x[3]) not in done]

        if len(kept) + len(added) > beam:
            ranks = sorted([x[0] for x in kept] + [x[0] for x in added], reverse=True)
            cut = ranks[beam - 1]
            if ranks[beam] == cut:  # a tie for the last places goes by the tokens
                ties = sorted([ids(x[1]) for x in kept if x[0] == cut]
                              + [(*ids(x[2]), x[3]) for x in added if x[0] == cut])[:beam - ranks.index(cut)]
                kept = [x for x in kept if x[0] > cut or (x[0] == cut and ids(x[1]) in ties)]
                added = [x for x in added if x[0] > cut or (x[0] == cut and (*ids(x[2]), x[3]) in ties)]
            else:
                kept = [x for x in kept if x[0] >= cut]
                added = [x for x in added if x[0] >= cut]
        beams = [x[1:] for x in kept]
        for _, q, n, k in added:
            m = longer.get((n, k))
            if m is None:
                m = longer[n, k] = len(ends)
                before.append(n)
                ends.append(k)
                if guide is not None:
                    more, after = guide.step(letters[n], tokens[k])
                    guided.append(guided[n] + more)
                    letters.append(after)
                else:
                    guided.append(0.0)
            beams.append((m, _INF, q, q))
    return sorted(((ids(n), both) for n, _, _, both in beams), key=lambda x: (-x[1], x[0]))


def _group(keys: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``np.unique(keys, return_index=True, return_inverse=True)``, several times faster for millions of numbers."""
    ordered = np.sort(keys)
    distinct = ordered[np.concatenate(([True], ordered[1:] != ordered[:-1]))]
    which = np.searchsorted(distinct, keys)
    first = np.empty(len(distinct), np.int64)
    first[which[::-1]] = np.arange(len(keys))[::-1]  # the earliest place is written last
    return distinct, first, which


class _ScriptModel:
    """Letter sequences of the languages of one script. How often each sequence of up to ``ORDER`` letters occurs is
    kept in sorted arrays, not in dictionaries: a tenth of the memory and of the time to build. What follows a
    sequence is looked up when it is first needed and then remembered."""

    order = ORDER
    start = _START  # letters before the first one

    def __init__(self, languages: tuple[str, ...]):
        self.words: set[str] = set()
        words, weights = [], []
        for lang in languages:
            for rank, word in enumerate(self._listed(lang)):
                self.words.add(word)
                words.append(word)
                weights.append(1 + 30 / math.sqrt(rank + 10))  # frequency order, strongly flattened
        self._learn(*self._sequences(words, weights))

    @staticmethod
    def _listed(lang: str) -> list[str]:
        return (WORDS_DIR / f"{lang}.txt").read_text(encoding="utf-8").lower().split()

    def _sequences(self, words: list[str], weights: list[float]) -> tuple[np.ndarray, np.ndarray]:
        """For every letter and word end, in reading order: it and the ``order - 1`` letters before it, packed into one
        number, and the weight of its word."""
        text = np.frombuffer("".join([f"{self.start}{word}$" for word in words]).encode("utf-32-le"), dtype="<u4")
        letters, codes = np.unique(text, return_inverse=True)
        if len(letters) >= 1 << _BITS:
            raise ValueError(f"{len(letters)} different letters are too many for the language model")
        self._codes = {chr(c): i for i, c in enumerate(letters.tolist(), start=1)}  # 0: a letter never seen
        packed = np.zeros(len(text), np.int64)
        for back in range(self.order):
            packed[back:] |= (codes[:len(text) - back].astype(np.int64) + 1) << (_BITS * back)
        sizes = np.fromiter(map(len, words), np.int64, len(words)) + self.order
        first = np.repeat(np.cumsum(sizes) - sizes, sizes)  # of the word each position is in
        ends = np.arange(len(text)) - first >= self.order - 1
        return packed[ends], np.repeat(np.array(weights, np.float64), sizes)[ends]

    def _learn(self, sequences: np.ndarray, weights: np.ndarray) -> None:
        """Add up the weights of the sequences and of their shorter endings. They are added in the given order, and
        the place of the first one is kept, so sums do not depend on how the arrays are sorted."""
        self._tables = []
        for n in range(self.order):
            keys, first, which = _group(sequences & ((1 << (_BITS * (n + 1))) - 1))
            self._tables.append((keys, np.bincount(which, weights), first))
        self._forget()

    def _forget(self) -> None:
        self._following: list[dict[int, tuple[float, float, dict[int, float]] | None]] = [
            {} for _ in range(self.order)]
        self._chances: dict[str, float] = {}
        self._words: dict[str, float] = {}

    def _after(self, n: int, history: int) -> tuple[float, float, dict[int, float]] | None:
        """What follows the ``n`` letters ``history`` (packed): total weight, how far to trust it, and the weight of
        every letter; None when the history was never seen."""
        known = self._following[n]
        try:
            return known[history]
        except KeyError:
            pass
        keys, weights, first = self._tables[n]
        lo, hi = np.searchsorted(keys, (history << _BITS, (history + 1) << _BITS)).tolist()
        out = None
        if lo < hi:
            each = weights[lo:hi]
            total = sum(each[np.argsort(first[lo:hi])].tolist())
            letters = (keys[lo:hi] & ((1 << _BITS) - 1)).tolist()
            out = total, self._trust(total, hi - lo), dict(zip(letters, each.tolist(), strict=True))
        if len(known) >= CACHE // 4:
            known.clear()
        known[history] = out
        return out

    @staticmethod
    def _trust(total: float, different: int) -> float:
        return total / (total + 2 * different)

    @property
    def letters(self) -> list[str]:
        """The letters seen, with the word end "$"."""
        return [c for c in self._codes if c != _START[0]]

    def _p(self, history: str, char: str) -> float:
        """Chance of ``char`` after the ``order - 1`` letters ``history``."""
        p, code, packed = UNSEEN, self._codes.get(char, 0), 0
        for n in range(self.order):
            if n:
                letter = self._codes.get(history[-n])
                if letter is None:
                    break
                packed |= letter << (_BITS * (n - 1))
            following = self._after(n, packed)
            if following is None:
                break
            total, seen, weights = following
            p = self._share(weights.get(code, 0), total, seen) + (1 - seen) * p
        return p

    @staticmethod
    def _share(weight: float, total: float, seen: float) -> float:
        return seen * weight / total

    def _log_chance(self, letters: str) -> float:
        """log of the chance of the last of ``order`` letters after the others, remembered."""
        out = self._chances.get(letters)
        if out is None:
            if len(self._chances) >= CACHE:
                self._chances.clear()
            out = self._chances[letters] = math.log(self._p(letters[:-1], letters[-1]))
        return out

    def log_p(self, word: str) -> float:
        padded = self.start + word + "$"
        return sum([self._log_chance(padded[i - self.order:i]) for i in range(self.order, len(padded) + 1)])

    def bonus(self, text: str, weight: float) -> float:
        out = 0.0
        for word in words_of(text):
            log_p = self._words.get(word)
            if log_p is None:
                if len(self._words) >= CACHE:
                    self._words.clear()
                log_p = self._words[word] = self.log_p(word)
            out += weight * log_p + LENGTH_BONUS * (len(word) + 1)
            if len(word) > 1 and word in self.words:
                out += WORD_BONUS
        return out


class _CountModel(_ScriptModel):
    """Chance of a whole word: its count in real pages (a listed word counts once more), mixed (Witten-Bell) with the
    letter model for words never seen. The letter model learns every distinct word, common ones a little more."""

    weight = COUNT_WEIGHT

    def __init__(self, languages: tuple[str, ...], counts: WordCounts):
        self.words = set()
        self.seen: Counter[str] = Counter()
        for lang in languages:
            self.seen.update(counts.language(lang))
            self.seen.update(self._listed(lang))
        self._learn_letters()
        self.running = self.seen.total()
        self._steps: dict[str, dict[str, tuple[float, str]]] = {}

    def _learn_letters(self) -> None:
        sequences, weights = self._sequences(list(self.seen), [1 + 0.5 * math.log(n) for n in self.seen.values()])
        # Every position has a full history, so the shorter histories are sums over the distinct longest ones.
        keys, first, which = _group(sequences)
        order = np.argsort(first)
        self._learn(keys[order], np.bincount(which, weights)[order])

    def bonus(self, text: str, weight: float) -> float:
        out = 0.0
        for word in words_of(text):
            score = self._words.get(word)
            if score is None:
                p = (self.seen[word] + len(self.seen) * math.exp(self.log_p(word))) / (self.running + len(self.seen))
                if len(self._words) >= CACHE:
                    self._words.clear()
                score = self._words[word] = self.weight * math.log(p) + COUNT_LENGTH_BONUS * (len(word) + 1)
            out += score
        return out

    def step(self, letters: str, token: str) -> tuple[float, str]:
        """Score of ``token`` after ``letters`` (as many as ``start``), and the letters after it."""
        following = self.following(letters)
        known = following.get(token)
        if known is None:
            score, after = 0.0, letters
            for c in token.lower():
                if _IN_WORD.fullmatch(c):
                    score += self.weight * self._log_chance(after + c) + COUNT_LENGTH_BONUS
                    after = (after + c)[-len(self.start):]
                else:
                    after = self.start
            known = following[token] = (score, after)
        return known

    def following(self, letters: str) -> dict[str, tuple[float, str]]:
        """The steps after ``letters`` worked out so far, by token."""
        known = self._steps.get(letters)
        if known is None:
            if len(self._steps) >= CACHE // 10:
                self._steps.clear()
            known = self._steps[letters] = {}
        return known

    @staticmethod
    def most(token: str) -> float:
        """No step by ``token`` scores more than this (with room for rounding)."""
        return COUNT_LENGTH_BONUS * len(token.lower()) + 1e-6


class _KneserNeyModel(_CountModel):
    """``_CountModel`` with another letter model. A word never seen is a new word, not a common one, so every distinct
    word counts once, and a short sequence counts by how many different letters come before it: letters that only occur
    inside a few common words do not make a new word likely."""

    order = KN_ORDER
    start = _KN_START
    weight = KN_WEIGHT

    def _learn_letters(self) -> None:
        sequences, weights = self._sequences(list(self.seen), [1.0] * len(self.seen))
        keys, first, which = _group(sequences)
        tables = [(keys, np.bincount(which, weights), first)]
        for n in reversed(range(1, self.order)):
            keys, first, which = _group(keys & ((1 << (_BITS * n)) - 1))
            tables.append((keys, np.bincount(which).astype(np.float64), first))
        self._tables = tables[::-1]
        self._forget()

    @staticmethod
    def _trust(total: float, different: int) -> float:
        return 1 - KN_DISCOUNT * different / total

    @staticmethod
    def _share(weight: float, total: float, seen: float) -> float:
        return max(weight - KN_DISCOUNT, 0) / total


def _languages(script: str) -> tuple[str, ...]:
    return tuple(sorted(lang for lang, s in LANGUAGE_SCRIPTS.items() if s == script))


@cache
def _model(script: str) -> _ScriptModel | None:
    languages = _languages(script)
    return _ScriptModel(languages) if languages else None


class WordLanguageModel:
    """Re-ranks one word reading. ``counts`` (optional): word counts from real pages, used with their own weight
    (``COUNT_WEIGHT`` or ``KN_WEIGHT``) in place of ``weight``; ``letters`` is then the letter model for new words.
    The script models are loaded on first use and kept: the plain ones are shared, those with counts belong to this
    object."""

    def __init__(self, weight: float, counts: WordCounts | None = None, letters: str = ""):
        if not 0 < weight <= 5:
            raise ValueError("the language model weight must be in (0, 5]")
        if letters not in ("", KNESER_NEY):
            raise ValueError(f"unknown letter model {letters!r}")
        self._count_model = _KneserNeyModel if letters else _CountModel
        self.weight = weight
        self._counts = counts
        self._count_models: dict[str, _CountModel | None] = {}
        self._allowed: tuple[Sequence[str], dict[frozenset[str], np.ndarray]] = ((), {})
        self._lock = threading.Lock()
        self.search = n_best  # evaluations put a memory around it (evaluation/page_memory.py)

    @property
    def counts(self) -> WordCounts | None:
        return self._counts

    def _script_model(self, script: str) -> _ScriptModel | None:
        if self._counts is None:
            return _model(script)
        with self._lock:
            if script not in self._count_models:
                languages = _languages(script)
                self._count_models[script] = self._count_model(languages, self._counts) if languages else None
            return self._count_models[script]

    def _tokens_of(self, present: frozenset[str], scripts: Sequence[str]) -> np.ndarray:
        """Which tokens a word written in the scripts ``present`` may use; remembered for the last vocabulary."""
        known = self._allowed
        if known[0] is not scripts:
            known = self._allowed = (scripts, {})
        out = known[1].get(present)
        if out is None:
            out = known[1][present] = np.array([s in ("blank", "Common", "Inherited") or s in present for s in scripts])
        return out

    def choose(self, text: str, rows: Sequence[torch.Tensor], tokens: Sequence[str], scripts: Sequence[str],
               blank: int) -> str:
        """``text``: the first recognizer's reading; ``rows``: (time, tokens) log-probabilities on the CPU, one per
        recognizer (ADR-0041: every recognizer proposes readings and scores all of them, with equal say);
        ``scripts``: script of every token ("blank" for the blank). Returns the best reading, never empty.
        Numbers and marks get no language score, so with one recognizer they stay as read."""
        present = frozenset(char_script(c) for c in text) - {"Common", "Inherited"}
        if len(present) > 1:
            return text
        plain = not present or any(c.isdigit() for c in text)
        model = None if plain else self._script_model(next(iter(present)))
        if model is None and len(rows) == 1:
            return text
        allowed = self._tokens_of(present, scripts)
        guide = model if isinstance(model, _CountModel) else None
        found = [self.search(row, allowed, blank, tokens=tokens, guide=guide) for row in rows]
        if len(rows) == 1:
            scored = found[0]
        else:
            ids = sorted({q for best in found for q, _ in best if q})
            if not ids:
                return text
            scored = list(zip(ids, reading_log_probs(rows, ids, blank), strict=True))
        readings = [("".join(tokens[k] for k in q), p) for q, p in scored]
        return max(readings, key=lambda r: r[1] + (model.bonus(r[0], self.weight) if model else 0.0))[0].strip() or text

    def join_gain(self, left: str, right: str) -> float | None:
        """How much likelier ``left`` and ``right`` are one word than two words side by side: the log of the ratio of
        their chances. None when that cannot be said: without word counts, or when the two do not meet in letters of
        one script (a digit, a hyphen or another mark at the cut)."""
        scripts = {char_script(c) for c in left + right} - {"Common", "Inherited"}
        if self._counts is None or len(scripts) != 1 or any(c.isdigit() for c in left + right):
            return None
        # the two halves of one vowel sign can meet at the cut
        first, second, whole = words_of(left), words_of(right), words_of(normalize(left + right))
        model = self._script_model(next(iter(scripts)))
        if (not isinstance(model, _CountModel) or not first or not second
                or len(whole) != len(first) + len(second) - 1):
            return None
        seen, new = model.seen, len(model.seen)

        def log_chance(word: str) -> float:
            """The chance of a word as in ``_CountModel.bonus``, without the weight and the length bonus."""
            log_p = model.log_p(word)
            chance = (seen[word] + new * math.exp(log_p)) / (model.running + new)
            # a chance too small for a float: an unknown word of 70 letters or more, such as a drawn line read as text
            return math.log(chance) if chance else log_p + math.log(new / (model.running + new))

        return sum(map(log_chance, whole)) - sum(map(log_chance, first)) - sum(map(log_chance, second))


def reading_log_probs(rows: Sequence[torch.Tensor], readings: list[tuple[int, ...]], blank: int) -> list[float]:
    """Mean over the recognizers of log P(reading | picture), summed over all CTC alignments."""
    used = sorted({blank, *(k for q in readings for k in q)})  # the other tokens' columns are never looked at
    column = {k: i for i, k in enumerate(used)}
    columns = torch.tensor(used)
    targets = torch.tensor([column[k] for q in readings for k in q], dtype=torch.long)
    lengths = torch.tensor([len(q) for q in readings])
    total = torch.zeros(len(readings))
    for row in rows:
        steps = torch.full((len(readings),), row.shape[0])
        total -= torch.nn.functional.ctc_loss(row.index_select(1, columns).unsqueeze(1).expand(-1, len(readings), -1),
                                              targets, steps, lengths, blank=column[blank], reduction="none")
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
