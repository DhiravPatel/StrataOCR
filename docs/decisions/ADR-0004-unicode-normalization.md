# ADR-0004: Unicode normalization and grapheme evaluation

## Status
Accepted. Implemented in `strataocr/core/unicode.py` and `strataocr/evaluation/metrics.py`.

## Context
Indic scripts use combining vowel signs, virama conjuncts, nukta and joiners. Code points are not user-perceived characters, and Hindi and Marathi share a script (specification section 2.2).

## Alternatives
1. No normalization.
2. NFKC (folds compatibility characters, may alter text).
3. NFC everywhere (chosen).
4. Grapheme or subword tokenization (see ADR-0005 and `docs/research/tokenization.md`).

## Decision
- NFC normalization for labels, tokenizer input and metric inputs.
- The tokenization unit is the Unicode code point.
- Evaluation adds grapheme error rate (GER) using extended grapheme clusters (UAX #29) via the `regex` module's `\X`.
- Script is a property of characters; language is a property of a sample. `LANGUAGE_SCRIPTS` maps language to its script and is not used to infer language from script.
- Danda U+0964 and U+0965 are treated as `Common`, because they are shared across Indic scripts.
- ZWJ and ZWNJ are allowed in labels; other format characters, controls, private use, unassigned and surrogate code points are rejected.
- `validate_label` also flags non-NFC text, edge whitespace, double spaces, a leading combining mark, and scripts outside the manifest's declared scripts.

## Rationale
NFC is the canonical composed form and is lossless for the scripts in scope. Code-point tokens keep the vocabulary finite; GER reports error at the level readers perceive.

## Consequences
- Datasets with non-NFC labels fail validation.
- Raw (un-normalized) model output is not discarded by the metric code; it is normalized only when compared.
- Script ranges in `_SCRIPT_RANGES` are hand-maintained, not taken from the Unicode Scripts property.

## Risks
- Hand-maintained script ranges may misclassify rare characters.
- Grapheme segmentation depends on the Unicode version bundled with `regex`; Indic conjunct segmentation rules changed in recent Unicode versions.
- Languages beyond the ten priority languages (including Urdu, right-to-left) are not covered by the current tables.

## Amendment 2026-12-03: aksara segmentation and the aksara error rate (spec v2 §3.4, §13.1)

### Context
Spec v2 makes the **aksara** (orthographic syllable) the headline unit for Indic error rates and requires the per-script
tables to be generated from the Unicode Character Database (`IndicSyllabicCategory.txt`, pinned version), not hand-typed.
UAX #29 grapheme clusters are not a stable substitute. The `regex` module installed here (2026.11.24) applies the Unicode
15.1+ conjunct rule (GB9c) to Devanagari, Bengali, Gujarati, Oriya, Telugu and Malayalam, but not to Kannada or
Gurmukhi. So a Kannada ನ್ನ or a Gurmukhi ਪ੍ਰੇ is two "graphemes" but one visual unit, and GER changes whenever `regex`
changes its Unicode version.

### Decision
- **Pinned source.** `third_party/unicode/15.1.0/IndicSyllabicCategory.txt` is vendored with the Unicode License v3
  (`third_party/unicode/LICENSE-Unicode-3.0.txt`) and pinned by SHA-256. UCD 15.1.0 is the version Python 3.13's
  `unicodedata` uses for NFC.
- **Generated tables.** `scripts/gen_indic_syllabic.py` generates `strataocr/core/indic_syllabic.py`, offline;
  `--check` reports a stale table.
- **Segmenter.** `strataocr/core/aksara.py` implements the spec grammar as a deterministic state machine over code
  points: `REPHA? (CONS NUKTA* VIRAMA ZWJ?)* CONS NUKTA* DEPENDENT*`, or a standalone base (independent vowel, dead
  consonant, avagraha, digit, ...) followed by `DEPENDENT*`. Text outside the Indic tables is segmented as grapheme
  clusters, so for Latin text aksaras equal graphemes.
- **Refinements to the simplified grammar**, each where the visual unit differs:
  - ZWNJ after a virama ends the cluster (explicit virama form).
  - Malayalam virama + ZWJ ends it (old chillu encoding).
  - Tamil virama does not join consonants (the pulli is written and consonants do not stack), except in the ligatures
    க்ஷ and ஸ்ரீ.
  - The Malayalam dot reph joins the next consonant.
  - Orphan dependent marks stay with the preceding unit.
- **AER (aksara error rate).** The edit distance over aksaras is reported next to CER and GER everywhere: the line
  metrics (`aer`, `aksara_errors`, `aksaras`), per-sample rows (`aks_err`, `aks`), page-clustered intervals
  (`aer_ci95`), page reports, `models compare` and `compare-pages`, the CLI and model cards.
- **Decision metric unchanged.** Release-candidate and candidate decisions keep the metric they had (page CER for real
  data, ADR-0026; line CER for synthetic data, ADR-0019). Switching the decision metric is an owner decision, because
  gates and history are stated in CER.

### Consequences
- Older reports have no aksara counts. Comparisons involving one report AER only when both sides have the counts; a
  missing count is never treated as zero.
- Evaluation adds one Levenshtein pass over a shorter sequence. Measured on the real Wikisource validation
  transcriptions (non-space units per code point):
  - aksaras: 0.49 (ml) to 0.63 (pa) for the Indic languages; English 1.00.
  - Against graphemes from the installed `regex`, the two units differ only for Kannada (0.62 graphemes vs 0.55
    aksaras: no GB9c there) and slightly for Punjabi (0.64 vs 0.63). For the other scripts, AER equals GER with
    this `regex` version, but it stays fixed if `regex` changes.
- Tests:
  - `tests/unit/test_aksara.py`: the table matches the pinned source; consistency with `unicodedata`; segmentation
    examples for all nine Indic scripts; generated valid syllables segment one to one; metric counts.
  - Property tests in `tests/property/test_properties.py`: aksaras partition any string, deterministically.

### Risks
- The grammar is the spec's simplified Devanagari-family grammar. Script-specific font behaviour (a Malayalam
  conjunct drawn with an explicit chandrakkala in one font and stacked in another) is not modelled, so AER counts the
  stacked form as one unit regardless of the font.
