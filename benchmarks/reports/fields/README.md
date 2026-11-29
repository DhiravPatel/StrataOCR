# Key-value extraction: where the errors come from (T-039)

`evaluate_fields_oracle` (`strataocr/evaluation/fields_eval.py`) runs the **unchanged** extractor on an OCR result built
from **ground truth**: true blocks, lines, words and texts. It uses the same exact-match metric as the end-to-end
`evaluate_fields`. The gap between the two shows how much error the extraction logic causes versus OCR, detection and layout.

| strata-synth-layout-r2 | pages | precision | recall | F |
|---|---|---|---|---|
| end to end (RC1 pipeline, `benchmarks/reports/rc1/fields-layout-test.json`) | 28 | 0.667 | 0.596 | **0.630** |
| ground-truth OCR, test split (`oracle-layout-r2-test.json`) | 28 | 1.000 | 0.993 | **0.996** |
| ground-truth OCR, validation split | 18 | 1.000 | 0.994 | 0.997 |

**Conclusion: the extraction rules are not the bottleneck.** On ground truth they lose at most 0.004 F: two test misses,
both invoice rows whose key is a date. Essentially the whole 0.37 F gap of the end-to-end pipeline comes from upstream:
misrecognized key or value words (many keys are Indic-script), detection or line-grouping errors, and layout blocks not
labelled `form_field`. Tuning schema mapping, synonyms or the gap rule would not move the end-to-end score. Improvements must
come from recognition (T-036) and from real-document evaluation (T-016). Synthetic data only.
