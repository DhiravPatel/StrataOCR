# RC1 versus the previously active models (held-out splits)

Produced by `strataocr models compare <previous> <rc1>` (`strataocr/evaluation/compare.py`, ADR-0023 and its amendment). Both versions were re-evaluated with report_version 2,
which writes per-sample counts. All 40 headline metrics reproduced **exactly** compared with the earlier reports: evaluation is
deterministic (`artifacts/logs/reeval-v2.sh`). Every row is on byte-identical split annotations, and all data is synthetic.
The full output, including breakdowns, is in `rc1-vs-previous.json`.

| family | split (samples) | primary metric | previous (A) | RC1 (B) | Δ | unpaired band (v1) | paired 95% CI (v2) | p | verdict |
|---|---|---|---|---|---|---|---|---|---|
| detection-seg | strata-synth-pages-r2 (60) | f_score | 0.9759 | 0.9740 | -0.0019 | ±0.0040 | [-0.0069, +0.0026] | 0.411 | **within noise** |
| layout-seg | strata-synth-layout-r2 (80) | f_score | 0.9551 | 0.9480 | -0.0071 | ±0.0190 | [-0.0195, +0.0050] | 0.251 | **within noise** |
| recognition-ctc | strata-synth-crops-v2-r2 (2400) | cer | 0.0501 | 0.0471 | -0.0029 | ±0.0051 | [-0.0060, +0.0001] | 0.061 | **within noise** |
| recognition-ctc | strata-synth-lines-multiscript-smoke (1500) | cer | 0.0430 | 0.0420 | -0.0010 | ±0.0036 | [-0.0034, +0.0014] | 0.406 | **within noise** |
| doc-classifier | strata-synth-layout-r2 (80) | accuracy | 0.9875 | 0.9375 | -0.0500 | ±0.0584 | [-0.1000, -0.0125] | 0.031 | **worse** |

Findings:
1. **The classifier regression is real.** The paired bootstrap gives a 95% CI of [−0.100, −0.0125] (p = 0.031). The unpaired
   approximation used before had called it noise. Pairing removes the shared per-page difficulty, so the same 80 pages
   now resolve the difference. The cause is the best-checkpoint tie bug fixed in session 5 (T-048), and
   keeping the previous classifier was the right decision.
2. **A hidden class collapse.** RC1 layout finds **0 of 27** `page_number` regions (previous: 26 of 27). Its aggregate F is within
   noise, so the strict rule alone would not show this. The comparison now warns explicitly when a breakdown group is
   significantly worse and loses more than half its score with n ≥ 20. The cause is open (T-052): the data has page numbers in both
   versions, and best-checkpoint selection was not early (step 2500 of 2805).
3. Detection, layout overall and recognition stay within noise. The recognizer's CER gain on crops-v2 is borderline (p = 0.061).

Method: paired percentile bootstrap (2,000 resamples, fixed seed) of the metric difference over the same samples. A metric
or group with no uncertainty estimate at all is labelled "untested", never better or worse.
