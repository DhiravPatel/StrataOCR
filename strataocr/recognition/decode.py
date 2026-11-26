"""CTC decoding: greedy (best path) and prefix beam search (no language model)."""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass

import torch

from strataocr.recognition.tokenizer import CodepointTokenizer


@dataclass
class Decoded:
    text: str
    ids: list[int]
    char_scores: list[float]  # max posterior per emitted code point (raw model score, NOT calibrated)
    score: float  # mean of char_scores (1.0 for empty output)
    min_score: float


def greedy_decode(log_probs: torch.Tensor, lengths: torch.Tensor, tok: CodepointTokenizer) -> list[Decoded]:
    """log_probs: (T, B, C). Collapses repeats, removes blanks."""
    probs = log_probs.detach().float().exp().cpu()
    best_p, best = probs.max(dim=-1)  # (T, B)
    out: list[Decoded] = []
    for b in range(best.shape[1]):
        n = int(lengths[b])
        path = best[:n, b].tolist()
        pp = best_p[:n, b].tolist()
        ids: list[int] = []
        scores: list[float] = []
        prev = -1
        for t, k in enumerate(path):
            if k != prev and k != tok.blank_index:
                ids.append(k)
                scores.append(pp[t])
            elif k == prev and k != tok.blank_index and scores:
                scores[-1] = max(scores[-1], pp[t])
            prev = k
        mean = sum(scores) / len(scores) if scores else 1.0
        out.append(Decoded(tok.decode(ids), ids, scores, mean, min(scores) if scores else 1.0))
    return out


def beam_decode(
    log_probs: torch.Tensor, lengths: torch.Tensor, tok: CodepointTokenizer, beam_width: int = 8
) -> list[Decoded]:
    """CTC prefix beam search. Score is exp(log P(prefix) / max(1, len)) — a raw, uncalibrated score."""
    lp = log_probs.detach().float().cpu()
    results: list[Decoded] = []
    neg_inf = -math.inf

    def lse(a: float, b: float) -> float:
        if a == neg_inf:
            return b
        if b == neg_inf:
            return a
        m = max(a, b)
        return m + math.log(math.exp(a - m) + math.exp(b - m))

    for b in range(lp.shape[1]):
        n = int(lengths[b])
        beams: dict[tuple[int, ...], tuple[float, float]] = {(): (0.0, neg_inf)}  # prefix -> (p_blank, p_nonblank)
        for t in range(n):
            row = lp[t, b]
            top = torch.topk(row, min(beam_width, row.shape[0])).indices.tolist()
            nxt: dict[tuple[int, ...], list[float]] = defaultdict(lambda: [neg_inf, neg_inf])
            for prefix, (pb, pnb) in beams.items():
                total = lse(pb, pnb)
                for k in top:
                    p = float(row[k])
                    if k == tok.blank_index:
                        nxt[prefix][0] = lse(nxt[prefix][0], total + p)
                        continue
                    last = prefix[-1] if prefix else None
                    new = (*prefix, k)
                    if k == last:
                        nxt[new][1] = lse(nxt[new][1], pb + p)
                        nxt[prefix][1] = lse(nxt[prefix][1], pnb + p)
                    else:
                        nxt[new][1] = lse(nxt[new][1], total + p)
            ranked = sorted(nxt.items(), key=lambda kv: lse(*kv[1]), reverse=True)[:beam_width]
            beams = {k: (v[0], v[1]) for k, v in ranked}
        best_prefix, (pb, pnb) = max(beams.items(), key=lambda kv: lse(*kv[1]))
        logp = lse(pb, pnb)
        score = math.exp(logp / max(1, len(best_prefix)))
        ids = list(best_prefix)
        results.append(Decoded(tok.decode(ids), ids, [score] * len(ids), score, score))
    return results
