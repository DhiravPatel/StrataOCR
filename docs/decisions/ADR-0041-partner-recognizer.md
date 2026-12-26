# ADR-0041: A second recognizer reads every word

## Status
**Gate passed on validation (2026-12-20), session 40.** Implemented and tested. No partner model is served yet: it must
come from a clean release build (`configs/release/rc9.yaml`). The test split has not been read.

## Context
`rec-v15-vocab` (ADR-0039) is not better than RC8 overall, but it is better in some languages and worse in others. The two
models make different mistakes.

## Decision
An optional model family, `strataocr-recognition-partner`, holds a second recognizer with the same vocabulary, input
height and time steps as the main one. When it is active and `use_partner` is on (default):

- Both read every final word crop. Words the main recognizer read with confidence, and the partner read the same, stay.
- For every other word each recognizer lists its best readings, both score all of them (all CTC alignments, equal say),
  and the language model (ADR-0040) adds its score. Numbers and marks are decided by the two recognizers alone.
- Page direction, reported scores and the page's script still come from the main recognizer.
- Results name the partner (`models.recognizer_partner`), and a calibration is valid only for the partner it was fitted with.
- The `fast` profile does not use it.
- A release build compares the pipeline with the new partner against the served one on real validation and never activates
  a significantly worse partner.

## Evidence (real validation, 220 pages, 120 books)
| Pipeline | Page CER | Word recall |
|---|---|---|
| RC8 | 0.1765 | 0.549 |
| RC8 + language model | 0.1554 | 0.627 |
| RC8 + `rec-v15-vocab` + language model | **0.1405** | **0.666** |

The partner adds −0.0148 [−0.0179, −0.0118]. Eight languages are significantly better; Bengali (−0.0120) and Punjabi
(−0.0053) are within noise on CER and better on word recall. Equal weights were chosen on the same split.
Report: `benchmarks/reports/real/comparisons/rc8-lm-partner-vs-rc8-lm-validation.json`.

## What the remaining errors are
A rough alignment of the same pages: 63 % of the errors are misread letters and signs, 15 % extra or misplaced text, 10 %
missing or misplaced text, 12 % punctuation and spaces. One of 220 pages is below 1 %, 12 are below 2 %, 45 below 5 %; the
median page is at 12 %. The most frequent confusions are old print: Gujarati `ે` dropped and `ો` read as `ા`, Hindi `अ`
read as `ग्र` or `श्र`.

**The owner's target is 1 % errors and 100 % of words (2026-12-20).** The best clean scans are near it; the set as a whole
is far from it. Training uses generated pages only, so real labelled pages (T-090) are the main missing input.

## Partner trained with old print (T-107, 2026-12-20): accepted
`rec-v16-partner`: the same recipe on new draws from another random start, with old print (ADR-0038) on 30 % of the Hindi,
Gujarati, Telugu and Malayalam pages (73,674 steps). It was judged against `rec-v15-vocab` as partner:

- Page CER 0.1405 → **0.1381**, −0.0024 [−0.0038, −0.0010]; word recall 0.666 → **0.670**.
- Gujarati (−0.0096) and Hindi (−0.0072) are better; the other eight languages are within noise.
- Against RC8 with the language model alone: −0.0172 [−0.0203, −0.0142].
  Report: `benchmarks/reports/real/comparisons/partner16-vs-partner15-validation.json`.

New draws, the new start and old print changed together, so old print is the likely reason, not a proven one. RC9 uses
this recipe.

## Risks
- Every word is read twice. Speed on a quiet machine has not been measured.
- Two models must be shipped, signed and calibrated together.

## Amendment (2026-12-26): more readers and a second look

**Status:** built and off. No third reader is active, and the second look is not used by any profile.

- Any number of recognizers can read along. The optional family `strataocr-recognition-partner-2` holds the third one; without an active model of that family nothing changes. `evaluate-pages --partner` can be given several times and replaces all active partners.
- `second_look_pad` and `second_look_max_score`: words that stay uncertain are cropped again with more vertical margin and read by all recognizers. Each reading of each crop has an equal say.
- Results and reports name every reader (`recognizer_partner`, `recognizer_partner_2`, ...). A calibration is valid only for exactly the readers it was fitted with, in any order.
- A release build judges a new partner beside the other active one. A partner of a family without an active model is activated
  only when it is significantly better on real validation (ADR-0044 amendment).
- `strataocr release check` requires M1 to M3 (intact, own architecture, licensed data) of every active partner.

Evidence: replay of stored letter probabilities on 200 pages from 128 books, not an official evaluation. Main reader RC11, partner RC11, third reader `rec-v19-wide`. Change in page character error rate against two readers (7.40 %):

| Setting | Change in points | Pages better/worse |
|---|---|---|
| second look (0.30, below 0.9), two readers | -0.07 [-0.15, -0.01]; not proven on either half | 79/37 |
| three readers | -0.15 [-0.23, -0.10] | 109/39 |
| three readers and second look | -0.24 [-0.35, -0.15] | 121/33 |

14 other validation pages read end to end: -0.21 [-0.41, -0.03]. No language is proven worse; Bengali, English, Hindi and Tamil are not proven better.

Cost, estimated on a busy machine: about +0.8 s per page for the third reader and about +1.1 s with the second look.

Open: the official validation run, timing on a quiet machine, and a third reader trained or exported under its own family (`rec-v19-wide` carries the main family's name).
