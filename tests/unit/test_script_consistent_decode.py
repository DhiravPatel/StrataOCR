"""Script-consistent greedy CTC decoding (2026-12-01)."""

from __future__ import annotations

import torch

from strataocr.recognition.decode import greedy_decode, script_consistent_decode
from strataocr.recognition.tokenizer import BLANK, CodepointTokenizer

# blank, Devanagari म ज, Bengali ম জ, space, digit
TOK = CodepointTokenizer((BLANK, "म", "ज", "ম", "জ", " ", "1"))
IDX = {t: i for i, t in enumerate(TOK.tokens)}


def lp_from(rows: list[dict[str, float]]) -> torch.Tensor:
    """(T, 1, C) log-probs; each row gives probabilities for some tokens, the rest share what is left."""
    out = torch.full((len(rows), 1, len(TOK)), 1e-6)
    for t, row in enumerate(rows):
        for ch, p in row.items():
            out[t, 0, IDX[ch]] = p
    out = out / out.sum(dim=-1, keepdim=True)
    return out.log()


def decode(rows, fn=script_consistent_decode):
    lp = lp_from(rows)
    return fn(lp, torch.tensor([lp.shape[0]]), TOK)[0].text


def test_single_script_output_equals_plain_greedy():
    rows = [{"म": 0.9}, {BLANK: 0.9}, {"ज": 0.8}, {" ": 0.9}, {"1": 0.9}]
    assert decode(rows) == decode(rows, greedy_decode) == "मज 1"


def test_mixed_script_word_resolves_to_the_more_probable_script():
    # greedy picks म (Devanagari) then জ (Bengali); Devanagari is more probable overall (ज is a strong runner-up)
    rows = [{"म": 0.9, "ম": 0.05}, {BLANK: 0.9}, {"জ": 0.5, "ज": 0.45}]
    assert decode(rows, greedy_decode) == "मজ"  # Devanagari MA + Bengali JA: a mixed-script word
    assert decode(rows) == "मज"


def test_code_mixed_line_keeps_one_script_per_word():
    rows = [{"म": 0.9}, {"ज": 0.9}, {" ": 0.95}, {"ম": 0.9}, {"জ": 0.9}]
    assert decode(rows) == decode(rows, greedy_decode) == "मज মজ"


def test_empty_and_blank_only():
    assert decode([{BLANK: 0.99}, {BLANK: 0.99}]) == ""
    lp = lp_from([{BLANK: 0.99}])
    assert script_consistent_decode(lp, torch.tensor([0]), TOK)[0].text == ""
