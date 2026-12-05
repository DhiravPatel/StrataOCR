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

## Amendment 2 (2026-12-01): page-level script prior (T-062)

**Finding.** On the real Wikisource validation pages (ADR-0026), whole words are often read in a *wrong* script:
Bengali or Tamil inside Hindi pages, Telugu inside Kannada, Gujarati inside Malayalam. Word-level script consistency
cannot catch these, because the wrong word is consistent with itself. Real pages are written in one Indic script
plus Latin and digits.

**Decision.** After the page's words are recognised, the pipeline computes the share of each non-Latin script among
recognised letters (`OCRPipeline.page_script`).
- **Trigger:** one script holds at least 75% of them, and there are at least 20.
- **Action:** only the words containing letters of *another* non-Latin script are recognised again, with the
  output restricted to that script plus Latin and neutral characters (`allowed_scripts` in
  `script_consistent_decode`).
- **Left alone:** bilingual pages (below the share) and Latin-only pages.
- **Cost:** a second forward pass for the affected crops only.
- **Settings:** `PipelineConfig.page_script_prior` (default on), `page_script_min_share` and
  `page_script_min_letters`.

**Evidence** (real validation split, 220 pages; active detector rc3 + recognizer rc1):
- **Overall:** page CER 0.4982 → 0.4894; word recall 0.196 → 0.199.
- **Pages:** 146 better and 1 worse; every Indic language improves (pa 0.425 → 0.396, ta 0.587 → 0.571); en is
  unchanged.
- **Threshold:** 0.5 gives 0.4883, so the result is not sensitive to the threshold, and the conservative 0.75 is kept.

The held-out confirmation is recorded in IMPLEMENTATION_STATUS (session 21).

**Risk.** A page that genuinely mixes two Indic scripts with one dominating at 75% or more would have its minority
script rewritten. That is rare in print, but possible in dictionaries or bilingual primers. Callers can turn the prior
off per pipeline.

## Amendment 3 (2026-12-04): Latin page prior (T-086)

**Finding.** The session-26 error profile on the real validation split showed that English book pages carry stray
Indic letters (`a→ટ` 23 times, among others). The page script prior (amendment 2) leaves Latin-only pages alone,
so nothing corrected them. On all 18 English validation pages the ground truth is 100% Latin.

**Decision.** The Latin page prior (`PipelineConfig.page_latin_min_share`, default **0.97**) works like amendment 2.
- **Trigger:** no non-Latin script dominates, and Latin holds at least 97% of *all* recognised letters (at least
  `page_script_min_letters`).
- **Action:** words containing non-Latin letters are recognised again, restricted to Latin (plus neutral
  characters).

**Evidence** (real validation, RC6 recognizer, crop padding 0.15; paired over books):

| Threshold | Overall CER Δ | en CER Δ |
|---|---|---|
| 0.97 | −0.0003 [−0.0005, −0.0001] | −0.003 [−0.005, −0.002] |
| 0.90 | −0.0004 [−0.0008, −0.0001] | −0.005 [−0.009, −0.002] |

Other languages are unchanged. 0.97 is kept because the evaluation set has no bilingual pages to measure the risk of
0.90.

**Risk.** An English document that quotes a little Indic text (under 3% of its letters) has those words forced into
Latin. Set `page_latin_min_share: null` to turn the prior off for such documents.
