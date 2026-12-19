# ADR-0040: Language model that re-ranks uncertain words

## Status
**Gate passed on validation (2026-12-19), session 40; not switched on yet.** It is switched on by default after the
running comparison of `rec-v15-vocab` (ADR-0039), which must use the same settings as the RC8 report. Then the
calibration is refit and the test split is read once.

## Context
The recognizer reads every word from its picture alone. On old scans two readings are often almost equally likely, and
nothing told it which one is spelled like the language. ADR-0039 brought 25,000 real CC0 words per language.

## Decision
`PipelineConfig.lm_weight` (None = off) switches on `strataocr/recognition/language_model.py`:

- For a word whose weakest letter scores below 0.98, a CTC beam search (width 16) lists the recognizer's best readings.
- They are re-ranked by the recognizer's log-probability plus the weighted log-probability of the letters in a five-gram
  model of the script's word lists, a bonus per letter (so short readings are not preferred) and a bonus for listed words.
- It only picks among readings the recognizer itself produced. Words with digits, marks alone and mixed-script words are
  left alone. Hindi and Marathi share one model, because the page language is not known.
- Scores stay the recognizer's: changed letters get the word's weakest score, so a corrected word never looks more certain.
- No model file, network access or external OCR. The word lists are now part of the installed package.

## Evidence (real validation, RC8, weight 0.5, 220 pages, 120 books)
Page CER 0.1765 → **0.1554**, −0.0211 [−0.0235, −0.0187]; word recall 0.549 → **0.627**, +0.0782 [+0.0697, +0.0871].
All ten languages are significantly better, from −0.0103 (en) to −0.0265 (hi).
Report: `benchmarks/reports/real/comparisons/rc8-lm-validation.json`.

The weights were chosen on the same validation split. A sweep on saved readings was flat: weights 0.5 to 0.8, length
bonus 0.8 to 1.25 and word bonus 1 to 2.5 gave 0.1554 to 0.1560. The test split has not been read.

Cost: about 1.5 ms per uncertain word on a synthetic example, and about 1 s once per script to load the lists.
End-to-end time has not been measured on a quiet machine.

## Risks
- A rare name or an old spelling can be changed into a more usual one. The recognizer's own score limits this, but exact
  transcription of unusual words needs the option off.
- The stored calibration does not cover this setting, so calibrated confidence is unavailable until it is refit.
