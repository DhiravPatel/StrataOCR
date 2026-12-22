# ADR-0043: A page is turned only when the turn clearly reads better

## Status
**Accepted (2026-12-23), session 42.** Implemented and tested (`orientation_margin`, default 0.02).

## Context
The page direction (0/90/180/270) is chosen by the main recognizer's mean confidence on a sample of the largest words
(ADR-0005, T-030). The highest score won, however small the difference. With `rec-v18-real2` one 1689 English page of the
real validation set scored 0.4814 upright and 0.4816 upside down and was read upside down: 2,137 extra character errors,
which turned seven significantly better languages into an overall result within noise. `rec-v15-vocab` had turned the
same page (ADR-0041).

## Decision
`PipelineConfig.orientation_margin` (default 0.02): a turned reading replaces the upright one only when it scores at least
this much higher. Between turned readings the higher score still wins. The setting is part of the calibration fingerprint.

## Evidence
Upright minus upside-down sample score with `rec-v18-real2`, 190 of the 220 real validation pages (upright scans):
lowest 0.0545 (Hindi), then 0.0876 (Tamil); most pages above 0.3. A genuinely turned page therefore clears 0.02 by a wide
margin, while near-ties are noise. Unit tests: `tests/unit/test_orientation.py`.

Real validation (220 pages, 120 books, paired over books):
- Served pipeline (RC10): no page changes; difference exactly 0 in every language.
- `rec-v18-real2` (round 2, ADR-0042), both with the margin: page CER 0.1011 → **0.0959**, −0.0051 [−0.0071, −0.0032],
  word recall 0.762 → 0.775; eight languages better, Marathi and Punjabi within noise, none worse. Without the margin the
  same model was within noise overall (+0.0043 [−0.0061, +0.0231]) because of the one turned page.
  Report: `benchmarks/reports/real/comparisons/v18-main-vs-served-margin-validation.json`.

## Risks
- A page whose upright and turned readings are within 0.02 stays as scanned. A truly turned page that reads that badly
  either way would be read badly in any direction.
