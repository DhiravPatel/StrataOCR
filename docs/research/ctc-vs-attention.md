# CTC vs attention decoding

Status: baseline (CTC) implemented; attention decoder not started. No measurements are reported here.

## Alternatives
- CTC (Graves et al., 2006) on top of a convolutional/recurrent encoder, as in CRNN (2015).
- Attention-based encoder-decoder (autoregressive), as in TrOCR (2021) with a Transformer decoder.
- Permutation-language-model style decoding with iterative refinement (PARSeq, 2022).

## Tradeoffs
- CTC: monotonic alignment, no autoregressive loop, simple greedy decoding, easy to debug. Conditional independence between outputs limits implicit language modeling; repeated characters need a blank between them.
- Attention: models output dependencies, can correct spelling from context; can hallucinate fluent text, is harder to debug, and decoding cost scales with output length.
- Hallucination matters for this project because the specification forbids inventing missing characters.

## License concerns
The papers are reference reading. Reference implementations and pretrained checkpoints of TrOCR or PARSeq must not be used in Track A; any reproduction belongs in the isolated research track with separate license checks.

## Chosen baseline
CTC with greedy and prefix beam decoding (ADR-0005). An attention decoder is deferred until the training loop, tokenizer and evaluation are reliable, then compared on CER, GER, WER, latency, memory and error types.

## Open risks
- CTC may be weak on Indic conjunct ordering without context.
- Without a language model, beam search gains are unproven here.
- Comparison fairness requires the same data, vocabulary and training budget.
