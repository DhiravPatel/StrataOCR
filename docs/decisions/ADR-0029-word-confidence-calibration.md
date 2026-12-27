# ADR-0029: Word confidence calibration fitted on real validation pages

## Status
**Accepted (2026-12-04).** Implemented and tested:
- `strataocr/pipeline/calibration.py`;
- `strataocr/evaluation/calibration_eval.py`;
- `strataocr calibrate`;
- result schema 1.3 (`Word.calibrated_confidence`, `Line.calibrated_confidence`, `OCRResult.calibration`);
- the Studio display.

## Context
Spec v2 §7.7 and §14.4 ask for raw scores plus a `calibrated_confidence` that exists *only* when a calibration
report exists, and is `null` otherwise. The recognizer's raw word score (mean max CTC posterior) is badly
over-confident on real pages:
- on the real validation split only 27.7% of recognised words match the reference;
- most raw scores are close to 1.0;
- expected calibration error (ECE) is 0.46.

A client that reads 0.98 as "98% likely right" is misled.

## Decision
1. **Target.** A recognised word is *correct* when it matches a reference word of its page, matched as a multiset in
   reading order after the page evaluation's normalisation (NFC, whitespace tokens). This is the same matching as the
   page reports' word precision.
2. **Model.** Platt scaling on the logit of the raw score: `p = sigmoid(a * logit(score) + b)`.
   - Plain temperature scaling (`b = 0`) cannot move the mass of near-1.0 scores down to the observed 28%.
   - The fit is a ridge-regularised Newton method on a standardised feature, with a backtracking line search.
   - The first, undamped fit diverged (a ≈ 4×10¹⁰) because the feature is nearly constant. A regression test
     reproduces that pile-up.
3. **Fitted on validation only.** `strataocr calibrate --split validation`. The test split only *checks* a
   calibration (`--check-split test`, once per calibration) and refuses to be the fit split.
4. **Install guard.** A calibration is written next to the active recognizer only when:
   - its parameters are finite and moderate (|a| ≤ 20, |b| ≤ 50);
   - its slope is positive;
   - it lowers ECE on its fit split.
   Otherwise the report is kept and marked `accepted: false`, and the command exits 1.
5. **Exact-configuration scope.** The report records the detector, recognizer, partner and layout checkpoint SHA-256 and a
   fingerprint of every pipeline setting that changes what is read or how it is scored (`config_fingerprint`;
   limits, timeouts and batch size are ignored).
  Optional stages that are switched off are left out, together with the settings that only concern them: `lm_letters` without
  word counts, `second_look_max_score` without `second_look_pad`, and both second-look settings and `strip_words` without the language model.
  The pipeline fills `calibrated_confidence` only when all of them
   match. A different model, profile or `--set` option gives `null`, never a stale number. `OCRResult.calibration`
   names the report (`report_id`, method, target).
6. **Lines.** `Line.calibrated_confidence` is the mean calibrated word confidence: the expected share of correctly
   read words in the line. Raw scores, spans and the `low_confidence` flag are unchanged.

## Evidence (RC5 detector + RC6 recognizer, balanced profile; report `9175285e188671a8`)
| Split | Words | Word accuracy | ECE raw → calibrated | Brier raw → calibrated |
|---|---|---|---|---|
| validation (fit) | 38,964 | 0.277 | 0.465 → **0.034** | 0.391 → 0.143 |
| test (check, once) | 41,264 | 0.269 | 0.481 → **0.033** | 0.406 → 0.149 |

- Parameters: a = 0.813, b = −2.488.
- Test reliability is within 0.07 of the diagonal in every bin. The top bin (0.9–1.0) is the worst: mean
  confidence 0.95, accuracy 0.84.
- Report: `benchmarks/reports/real/calibration/word-calibration-9175285e188671a8.json`. The installed copy lives in
  the recognizer artifact's `calibration/` directory.

## Consequences and limits
- **One global calibration.** Per-language ECE on validation ranges from 0.028 (bn, gu) to 0.139 (ml).
  Per-language calibration is a later refinement.
- **Scope of validity.** The calibration describes book pages like the Wikisource set. It is not validated for forms,
  receipts or photos.
- **Refitting.** Every new detector, recognizer or default setting needs `strataocr calibrate` again. Until then the
  field is `null`. RC builds do not refit automatically: the owner runs it after activation.
- **Fitting cost.** One pass of the served pipeline over the validation split, plus one over test for the check.

## Amendment (2026-12-07): refit for `tall_words = "upright"` (ADR-0032)
The new default changes the recognised words, so the fingerprint changed and the calibration was refit with the
same command and splits. Report `d2da79b7e0521f18` replaces `9175285e188671a8`: a = 0.8018, b = −2.4688. Test check:
ECE 0.483 → 0.032 and Brier 0.409 → 0.152, on 41,288 words. Layout and reading-order settings (ADR-0030, ADR-0031)
are outside the fingerprint and needed no refit.

## Amendment (2026-12-08): refit for the RC7 recognizer (ADR-0034)
Same command and splits. Report `ae15189083dcb490` replaces `d2da79b7e0521f18`: a = 0.8244, b = −2.4547. Test check:
ECE 0.464 → 0.037 and Brier 0.397 → 0.154, on 41,415 words.

## Amendment (2026-12-09): refit for the word clean-up (ADR-0037)
Still the RC7 recognizer. Report `367559043bc91057` replaces `ae15189083dcb490`: a = 0.8188, b = −2.4393. Validation ECE
0.456 → 0.043, on 38,554 words. The test split was not read: this fit is replaced again when RC8 is activated.

## Amendment (2026-12-09): refit for the RC8 recognizer (ADR-0037)
Report `7d5c3b35090efceb` replaces `367559043bc91057` (RC8 recognizer + RC5 detector, profile `balanced`):
a = 0.6542, b = −2.2531. Fit on validation (38,350 words): ECE 0.373 → 0.041, Brier 0.345 → 0.161. **Checked once on
test** (40,717 words): ECE 0.358 → **0.042**, Brier 0.334 → 0.164. Word accuracy is 0.52 on validation and 0.54 on test.

## Amendment (2026-12-09): refit for joined dandas (ADR-0037)
`attach_dandas` changes recognised words, so report `3b1198c88483b759` replaces `7d5c3b35090efceb`: a = 0.6697,
b = −2.2635. Validation ECE 0.366 → 0.041 (38,099 words); **test** ECE 0.356 → **0.039** (40,520 words).
