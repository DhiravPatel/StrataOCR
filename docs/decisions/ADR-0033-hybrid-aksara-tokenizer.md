# ADR-0033: Hybrid aksara tokenizer for the recognizer (spec §3.3)

## Status
**Model rejected (2026-12-07), session 32.** The recognizer trained with the hybrid vocabulary is much worse on real
pages than RC6. The served recognizer keeps the code-point vocabulary. The tokenizer code stays as an opt-in training
option (`tokenizer.type: hybrid_aksara`).

## Context
Spec §3.3 decides on a **hybrid vocabulary**: aksara tokens for frequent clusters, plus code-point fallback so that any
valid string can be represented. Recognition v1 (RC1–RC6) shipped with code points only (`unicode_codepoint`,
`vocab-v1`, 944 tokens). In that vocabulary an Indic syllable such as क्षे is four CTC labels. The CTC head has to
emit them in the right order from a few frames, and a single wrong code point (a missing virama or vowel sign) is a
wrong aksara.

Frame starvation is not the cause of the remaining errors: `ctc_infeasible_train_samples` is 0 for RC6 at horizontal
stride 4. The hybrid vocabulary is therefore a **modelling experiment**. It is judged only on real pages, not argued
from first principles.

## Decision
1. `strataocr.recognition.tokenizer.HybridAksaraTokenizer` (`type: hybrid_aksara`):
   - Its tokens are the base code-point vocabulary followed by multi-code-point aksara tokens.
   - Each aksara token must be exactly one aksara of an Indic script (`strataocr.core.aksara`), in NFC, and every one
     of its code points must also be a single token. Construction validates this and fails otherwise.
   - `encode(s)` NFC-normalizes `s` and splits it into aksaras. An aksara in the vocabulary becomes one id; any other
     aksara falls back to its code points. Encoding is deterministic (no merges, no search).
   - `decode(encode(s)) == NFC(s)` for every representable `s`. Tests cover the round trip, the fallback, invalid
     vocabularies and serialization.
   - `load_tokenizer` / `tokenizer_from_dict` dispatch on the `type` field, so every existing `vocab.json` loads
     unchanged.
2. Decoders (greedy, prefix beam, TTA) keep **per-code-point** `char_scores`: an aksara token's score is repeated for
   each of its code points. Word confidence, calibration and the grapheme- and aksara-aware metrics therefore keep
   working unchanged.
3. Training refuses to run if the configured `tokenizer.type` differs from the type stored in the vocabulary file.
4. `scripts/build_aksara_vocab.py` builds the vocabulary from the **training labels** of a recognition config. Tokens
   are ordered by (script, descending count, string), so the result is byte-reproducible. It also writes a per-script
   coverage report.

### Deviation from spec §3.3: frequency threshold instead of 99.5 % coverage
The spec asks for aksara tokens that cover ≥ 99.5 % of the training corpus' cluster occurrences per script. The
training labels come from the synthetic syllable generator, which produces a very long tail. Reaching 99.5 % would need
**17,864 tokens**, down to aksaras seen once, and a CTC softmax cannot learn classes it has hardly seen.
`vocab-hybrid-v1` therefore keeps aksaras that occur **≥ 50 times**:
- 587 tokens, 1,531 in total;
- per script: Bengali 56, Devanagari 110, Gujarati 63, Gurmukhi 56, Kannada 70, Malayalam 74, Tamil 75, Telugu 83;
- they cover 80–90 % of multi-code-point cluster occurrences in the training labels;
- the rest uses code-point fallback, which is exactly the spec's representability requirement.

On real Wikisource validation labels the same 587 tokens cover only 23–81 % of multi-code-point clusters, depending on
the script: the generator's syllable distribution is not the real language's. A coverage-based vocabulary makes sense
once licensed real text corpora exist, so that frequencies reflect real use
rather than the generator.

## Experiment (T-098)
`configs/recognition/v9-aksara.yaml` is the RC6 recognizer recipe exactly:
- the same data (crops-v3-r4 and crops-v4-r6, as recorded in RC6's provenance);
- the same model, schedule and seed 42.

Only the tokenizer changes. It is judged on the real Wikisource **validation** split inside the served pipeline, paired
over books against the served RC6 recognizer (`compare-pages`).

## Results
Model `0.1.0+rec-v9-aksara-20261207-132028` (not registered), 25,566 steps. CER and AER: lower is better.

**Real validation, served pipeline, paired over 120 books** (`comparisons/v9-aksara-validation.json`):

| | RC6 (served) | Hybrid | Difference [95 % CI] |
|---|---|---|---|
| Page CER | 0.3160 | 0.5045 | +0.1885 [+0.1669, +0.2133] |
| AER | 0.3740 | 0.5366 | +0.1627 [+0.1347, +0.1971] |
| Word recall | 0.3004 | 0.1497 | -0.1507 [-0.1704, -0.1303] |

All ten languages are worse, and 216 of 220 pages. In English most of the loss is one page (the 1689 Boston Revolt
page, 0.397 to 0.993); most other English pages moved by about 0.01. The test split was not read.

**Synthetic validation during training:** final CER 0.0680 against 0.0516 for RC6, WER 0.181 against 0.169.

**Why** (`scripts/aksara_coverage_eval.py`, `benchmarks/reports/aksara-coverage-v9-validation.json`): crops-v4-r6
validation words, read through the serving code and grouped by whether their aksaras have tokens.

| Words | Count | RC6 CER | Hybrid CER |
|---|---|---|---|
| every multi-code-point aksara has a token | 1,260 | 0.030 | **0.013** |
| some aksara has no token | 302 | **0.311** | 0.455 |
| Indic, single code points only | 160 | **0.053** | 0.095 |
| non-Indic | 652 | **0.042** | 0.045 |

- The serving path is sound: the hybrid model reads covered words better than RC6 there.
- The model is much worse on aksaras that need the fallback. The likely reason is training signal: once frequent
  aksaras are single tokens, the model rarely sees their vowel signs and viramas as separate labels, so it learns to
  compose syllables poorly. Real books contain many such aksaras (coverage 23-81 %), so the loss there is far larger.
- The synthetic gap (0.016) badly understated the real one (0.19). Synthetic CER cannot choose a tokenizer.

## Consequences
- Recognition stays on code points. This deviation from spec §3.3 now rests on a measurement.
- Retry only with licensed real text (T-090), so that the vocabulary and its frequencies reflect the languages.
  Randomly splitting aksara tokens into code points during training would also keep the fallback trained.
- Any later hybrid recognizer still needs an RC from a clean commit, real validation at least as good as the served
  model, and a calibration refit (ADR-0029).
