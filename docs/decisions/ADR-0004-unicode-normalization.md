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
