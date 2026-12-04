"""Recognition metrics: CER, WER, grapheme error rate, exact-line accuracy, per-language/script.

Definitions (docs/evaluation/recognition-metrics.md):
- All rates are corpus-level (micro): sum of edit distances / sum of reference lengths.
- CER: Levenshtein distance over Unicode code points after NFC normalization ("strict").
- GER: Levenshtein distance over extended grapheme clusters (UAX #29).
- AER: Levenshtein distance over aksaras (``strataocr.core.aksara``): the headline Indic unit (spec v2 §13.1). For
  non-Indic text aksaras are graphemes, so AER = GER there.
- WER: Levenshtein distance over whitespace-separated tokens.
- "normalized" variants additionally collapse whitespace runs and strip edges; case is preserved.
- An empty reference with non-empty hypothesis contributes insertions with reference length 0.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field

from strataocr.core.aksara import aksaras
from strataocr.core.unicode import dominant_script, graphemes, normalize


def levenshtein(a: Sequence, b: Sequence) -> int:
    if len(a) < len(b):
        a, b = b, a
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb))
        prev = cur
    return prev[-1]


def _norm(text: str, mode: str) -> str:
    text = normalize(text)
    if mode == "normalized":
        text = " ".join(text.split())
    return text


def pair_counts(ref: str, hyp: str) -> dict[str, int]:
    """Edit counts of one (already mode-normalized) pair: the single source for totals and per-sample rows."""
    rg, hg = graphemes(ref), graphemes(hyp)
    ra, ha = aksaras(ref), aksaras(hyp)
    rw, hw = ref.split(), hyp.split()
    return {"char_err": levenshtein(ref, hyp), "chars": len(ref), "graph_err": levenshtein(rg, hg),
            "graphs": len(rg), "aks_err": levenshtein(ra, ha), "aks": len(ra), "word_err": levenshtein(rw, hw),
            "words": len(rw), "exact": int(ref == hyp)}


def sample_row(sample_id: str, ref: str, hyp: str, language: str | None) -> dict:
    """Per-sample counts (strict mode, plus normalized-mode characters). Counts only: no text."""
    c = pair_counts(_norm(ref, "strict"), _norm(hyp, "strict"))
    nr, nh = _norm(ref, "normalized"), _norm(hyp, "normalized")
    return {"id": sample_id, "language": language, **c, "n": 1, "n_char_err": levenshtein(nr, nh),
            "n_chars": len(nr)}


@dataclass
class _Acc:
    char_err: int = 0
    char_ref: int = 0
    graph_err: int = 0
    graph_ref: int = 0
    aks_err: int = 0
    aks_ref: int = 0
    word_err: int = 0
    word_ref: int = 0
    exact: int = 0
    n: int = 0

    def add(self, ref: str, hyp: str) -> None:
        c = pair_counts(ref, hyp)
        self.char_err += c["char_err"]
        self.char_ref += c["chars"]
        self.graph_err += c["graph_err"]
        self.graph_ref += c["graphs"]
        self.aks_err += c["aks_err"]
        self.aks_ref += c["aks"]
        self.word_err += c["word_err"]
        self.word_ref += c["words"]
        self.exact += c["exact"]
        self.n += 1

    def result(self) -> dict:
        def rate(e: int, r: int) -> float | None:
            return round(e / r, 6) if r else None

        return {
            "samples": self.n,
            "cer": rate(self.char_err, self.char_ref),
            "ger": rate(self.graph_err, self.graph_ref),
            "aer": rate(self.aks_err, self.aks_ref),
            "wer": rate(self.word_err, self.word_ref),
            "exact_line_accuracy": round(self.exact / self.n, 6) if self.n else None,
            "char_errors": self.char_err,
            "chars": self.char_ref,
            "grapheme_errors": self.graph_err,
            "graphemes": self.graph_ref,
            "aksara_errors": self.aks_err,
            "aksaras": self.aks_ref,
            "word_errors": self.word_err,
            "words": self.word_ref,
        }


@dataclass
class RecognitionMetrics:
    mode: str = "strict"
    overall: _Acc = field(default_factory=_Acc)
    by_language: dict[str, _Acc] = field(default_factory=lambda: defaultdict(_Acc))
    by_script: dict[str, _Acc] = field(default_factory=lambda: defaultdict(_Acc))

    def add(self, ref: str, hyp: str, language: str | None = None) -> None:
        ref, hyp = _norm(ref, self.mode), _norm(hyp, self.mode)
        self.overall.add(ref, hyp)
        if language:
            self.by_language[language].add(ref, hyp)
        self.by_script[dominant_script(ref) or "Common"].add(ref, hyp)

    def result(self) -> dict:
        return {
            "mode": self.mode,
            "overall": self.overall.result(),
            "by_language": {k: v.result() for k, v in sorted(self.by_language.items())},
            "by_script": {k: v.result() for k, v in sorted(self.by_script.items())},
        }


MIN_CLUSTERS = 10  # fewer independent pages than this: a group's rate is not comparable across groups
CLUSTER_RESAMPLES = 2000
CLUSTER_SEED = 20261201


def clustered_breakdown(rows: Sequence[dict], min_clusters: int = MIN_CLUSTERS, resamples: int = CLUSTER_RESAMPLES,
                        seed: int = CLUSTER_SEED) -> dict:
    """Per-group CER/GER (and AER when every row has ``aks_err``/``aks``) with a cluster (page) bootstrap 95% interval.

    rows: dicts with ``group``, ``cluster``, ``char_err``, ``chars``, ``graph_err``, ``graphs`` [, ``aks_err``,
    ``aks``]. Crops cut from the same page share its font, layout and degradations, so they are not independent:
    resampling whole pages gives honest intervals. A group with fewer than ``min_clusters`` pages is marked
    ``comparable: false``. Its rate mostly reflects which pages landed in the split (T-036: Hindi test CER 0.153 rested
    on 5 pages, CI [0.04, 0.30])."""
    import numpy as np

    with_aks = bool(rows) and all("aks" in r and "aks_err" in r for r in rows)  # older rows: no aksara counts
    by: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(lambda: [0.0] * 6))
    for r in rows:
        acc = by[r["group"]][r["cluster"]]
        acc[0] += r["char_err"]
        acc[1] += r["chars"]
        acc[2] += r["graph_err"]
        acc[3] += r["graphs"]
        if with_aks:
            acc[4] += r["aks_err"]
            acc[5] += r["aks"]
    out: dict[str, dict] = {}
    for gi, group in enumerate(sorted(by)):
        a = np.array(list(by[group].values()), dtype=float)
        n = len(a)
        rng = np.random.default_rng(seed + gi)
        idx = rng.integers(0, n, size=(resamples, n))
        res: dict = {"clusters": n, "comparable": n >= min_clusters}
        for name, e, c in (("cer", 0, 1), ("ger", 2, 3), *((("aer", 4, 5),) if with_aks else ())):
            total = a[:, c].sum()
            res[name] = round(float(a[:, e].sum() / total), 6) if total else None
            denom = a[:, c][idx].sum(axis=1)
            boots = np.divide(a[:, e][idx].sum(axis=1), denom, out=np.zeros(resamples), where=denom > 0)
            res[f"{name}_ci95"] = [round(float(x), 6) for x in np.percentile(boots, [2.5, 97.5])] if total else None
        out[group] = res
    return out


def evaluate_pairs(pairs: Sequence[tuple[str, str, str | None]]) -> dict:
    """pairs: (reference, hypothesis, language). Returns strict and normalized results."""
    strict, normed = RecognitionMetrics("strict"), RecognitionMetrics("normalized")
    for ref, hyp, lang in pairs:
        strict.add(ref, hyp, lang)
        normed.add(ref, hyp, lang)
    return {"strict": strict.result(), "normalized": normed.result()}
