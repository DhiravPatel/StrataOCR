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
