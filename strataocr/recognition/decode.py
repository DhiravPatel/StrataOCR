"""CTC decoding: greedy (best path) and prefix beam search (no language model)."""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass

import torch

from strataocr.recognition.tokenizer import Tokenizer


def _decoded(ids: list[int], scores: list[float], tok: Tokenizer) -> Decoded:
    """``scores``: one per emitted token. ``char_scores`` has one entry per code point of the text: a multi-code-point
    (aksara) token's score is repeated for each of its code points, so per-character consumers stay aligned."""
    cp = [s for k, s in zip(ids, scores, strict=True) for _ in tok.tokens[k]]
    mean = sum(cp) / len(cp) if cp else 1.0
    return Decoded(tok.decode(ids), ids, cp, mean, min(cp) if cp else 1.0)


@dataclass
class Decoded:
    text: str
    ids: list[int]
    char_scores: list[float]  # max posterior per emitted code point (raw model score, NOT calibrated)
    score: float  # mean of char_scores (1.0 for empty output)
    min_score: float


def greedy_decode(log_probs: torch.Tensor, lengths: torch.Tensor, tok: Tokenizer) -> list[Decoded]:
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
        out.append(_decoded(ids, scores, tok))
    return out


_NEUTRAL = ("Common", "Inherited")


def _token_scripts(tok: Tokenizer) -> list[str]:
    from strataocr.core.unicode import char_script

    return ["blank" if i == tok.blank_index else char_script(t[0]) for i, t in enumerate(tok.tokens)]


def _collapse(path: list[int], pp: list[float], tok: Tokenizer) -> Decoded:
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
    return _decoded(ids, scores, tok)


def script_consistent_decode(log_probs: torch.Tensor, lengths: torch.Tensor, tok: Tokenizer,
                             allowed_scripts: frozenset[str] | None = None) -> list[Decoded]:
    """Greedy CTC decoding that keeps each space-separated segment in ONE script (plus Common/Inherited).

    ``allowed_scripts`` (optional) first removes every token of any other script (Common/Inherited and the CTC blank
    always stay): the page-level script prior (``OCRPipeline``, ADR-0005 amendment 2).

    A word in a real document is written in one script; on degraded crops the unconstrained best path can mix letters
    of look-alike scripts (seen on validation: Marathi "मंजूर" read as Bengali + Telugu code points). For every segment
    whose greedy output mixes scripts, the segment's time steps are re-decoded with the output restricted to each
    script found there, and the restriction with the highest best-path log-probability wins. Segments are split at
    time steps whose best token is a space, so code-mixed lines keep one script per word. Segments that are already
    single-script keep the plain greedy path exactly."""
    lp = log_probs.detach().float().cpu()
    scripts = _token_scripts(tok)
    if allowed_scripts is not None:
        keep = torch.tensor([sc in ("blank", *_NEUTRAL) or sc in allowed_scripts for sc in scripts])
        lp = lp.masked_fill(~keep, float("-inf"))
    space = tok._index.get(" ")  # type: ignore[union-attr]
    masks: dict[str, torch.Tensor] = {}

    def allowed(script: str) -> torch.Tensor:
        if script not in masks:
            masks[script] = torch.tensor([sc in ("blank", *_NEUTRAL, script) for sc in scripts])
        return masks[script]

    out: list[Decoded] = []
    for b in range(lp.shape[1]):
        n = int(lengths[b])
        row = lp[:n, b]  # (n, C)
        best_lp, best = row.max(dim=-1)
        path = best.tolist()
        t = 0
        while t < n:
            if path[t] == space:
                t += 1
                continue
            end = t
            while end < n and path[end] != space:
                end += 1
            present = {scripts[k] for k in path[t:end]} - {"blank", *_NEUTRAL}
            if len(present) > 1:
                seg = row[t:end]
                best_score, best_seg = None, None
                for sc in sorted(present):
                    masked = seg.masked_fill(~allowed(sc), float("-inf"))
                    m_lp, m_idx = masked.max(dim=-1)
                    score = float(m_lp.sum())
                    if best_score is None or score > best_score:
                        best_score, best_seg = score, m_idx.tolist()
                path[t:end] = best_seg or path[t:end]
            t = end
        pp = row.gather(1, torch.tensor(path).view(-1, 1)).squeeze(1).exp().tolist() if n else []
        out.append(_collapse(path, pp, tok))
    return out


def beam_decode(
    log_probs: torch.Tensor, lengths: torch.Tensor, tok: Tokenizer, beam_width: int = 8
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
        text = tok.decode(ids)
        results.append(Decoded(text, ids, [score] * len(text), score, score))
    return results
