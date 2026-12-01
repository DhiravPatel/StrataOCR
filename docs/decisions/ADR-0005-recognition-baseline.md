# ADR-0005: Recognition baseline (StrataRecNet, CTC)

## Status
Accepted. Implemented in `strataocr/recognition/` (`model.py`, `tokenizer.py`, `decode.py`, `inference.py`). No claim is made about accuracy on real documents.

## Context
The first milestone is a small, verified, scratch-trained recognizer (specification section 3.2). It must be debuggable and run on a laptop.

## Alternatives
1. Compact ViT encoder (deferred; see `docs/research/cnn-vs-vit-encoder.md`).
2. Attention or Transformer decoder (deferred until the CTC baseline is reliable; see `docs/research/ctc-vs-attention.md`).
3. Grapheme or subword tokens (rejected for the baseline: Indic conjuncts make the vocabulary combinatorial).
4. Residual CNN + BiLSTM + CTC (chosen).

## Decision
StrataRecNet, family `strata-rec-ctc`, architecture version 0.1.0:
- Grayscale input of fixed height 48 (must be a multiple of 16), variable width.
- Stem plus four residual stages, with pools 2x2, 2x2, 2x1, 2x1, giving horizontal stride 4.
- Mean over the remaining height, linear projection, 2-layer BiLSTM, linear CTC head. Blank index is 0.
- The BiLSTM input is packed by true widths, so padding does not change outputs (tested by `test_packing_makes_outputs_independent_of_padding_amount`).
- Decoding: greedy and CTC prefix beam search (no language model). Scores are raw posteriors, not calibrated.
- Vocabulary `strata-vocab-v1` (`configs/recognition/vocab-v1.json`): 944 tokens covering ASCII, symbols, Latin-1 letters and all NFC-stable assigned code points of eight Indic blocks. There is no unknown token; encoding an out-of-vocabulary code point raises.
- Random initialization only (Kaiming, Xavier, orthogonal); the module has no pretrained-loading path.

## Rationale
CTC needs no alignment, is easy to inspect, and handles variable-width lines. Packing removes a padding-dependent source of nondeterminism. Raising on unknown code points surfaces data the model cannot represent.

## Consequences
- Code-point output means grapheme-level errors (for example a missing vowel sign) are possible; GER is reported alongside CER (ADR-0004).
- The smoke configs (`configs/recognition/smoke-*.yaml`) prove the pipeline only.
- The specification's example config names `tokenizer.type: unicode_grapheme`; the implemented tokenizer type is `unicode_codepoint`.

## Risks
- CTC cannot model dependencies between output tokens beyond the encoder context; long conjunct sequences and conditional spelling may need a decoder later.
- Fixed height 48 may lose detail in dense scripts or small text.
- Conditional-independence of CTC may make rare-character errors hard to correct without an LM.

## Amendment (2026-12-01): script-consistent greedy decoding is the default
**Problem.** On heavily degraded crops the unconstrained best path can mix letters of look-alike scripts inside one
word: on validation, Marathi `मंजूर` was read as a mix of Bengali and Telugu letters. 58, 26 and 39 outputs on the three
validation sets contained a mixed-script word. No ground-truth word did.

**Decision.** `script_consistent_decode` (`strataocr/recognition/decode.py`):
1. Greedy decode as before.
2. For every space-separated segment whose output mixes scripts, re-decode that segment's time steps with the output
   restricted to each script found there (plus Common/Inherited and blank).
3. Keep the restriction with the highest best-path log-probability.

Segments that are already single-script are untouched. Splitting at spaces keeps code-mixed lines one script per
word. It is the default for `Recognizer.recognize` (pipeline, API, CLI, evaluation). Reports record
`methodology.decoder = "greedy+script_consistent"`, so ADR-0023 comparisons flag a decoder mismatch. Beam search is
unchanged. Training-time validation still uses plain greedy.

**Evidence** (RC1 recognizer; decision on validation, one held-out confirmation):

| set | split | CER greedy → script-consistent | changed outputs better / worse |
|---|---|---|---|
| crops-v2-r2 | validation | 0.0773 → 0.0756 | 22 / 3 |
| crops-v1-r2 | validation | 0.0399 → 0.0387 | 14 / 1 |
| lines-multiscript (code-mixed) | validation | 0.0449 → 0.0440 | 26 / 4 |
| all validation | – | – | **62 / 8**, sign test p = 1.8e-11 |
| crops-v2-r2 | test (60 pages) | 0.0466 → 0.0451, page-clustered CI95 of change [−0.0022, −0.0008] | 17 / 1 |
| crops-v1-r2 | test (60 pages) | 0.0461 → 0.0448, CI95 [−0.0024, −0.0006] | 15 / 3 |

Evidence: `benchmarks/reports/recognition/script-consistent-decoding-confirmation.json`.

**Risk.** A genuine mixed-script token with no space inside it, such as a brand name mixing scripts, would be forced into
one script. No such token occurs in the synthetic data. Real documents must be checked once they are available (T-016).
