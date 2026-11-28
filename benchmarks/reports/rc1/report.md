# Release candidate rc1 @ `8df84b2d41a9`

Built 2026-11-26T06:25:18.976387+00:00 → 2026-11-26T09:37:28+00:00. All data is synthetic; this report makes no claim about real documents.

## Models
| model | version | ONNX parity |
|---|---|---|
| detector | `0.1.0+rc1-detector-20261126-063438` | True |
| recognizer | `0.1.0+rc1-recognizer-20261126-065322` | True |
| layout | `0.1.0+rc1-layout-20261126-074132` | True |
| classifier | `0.1.0+rc1-classifier-20261126-092639` | True |

## Comparison with the previously active model (same held-out split)
| model | metric | RC | previous | activated |
|---|---|---|---|---|
| detector | metrics.f_score (higher better, strata-synth-pages-r2:test) | 0.973983 | 0.975864 | False |
| recognizer | metrics.strict.overall.cer (lower better, strata-synth-crops-v2-r2:test) | 0.04714 | 0.050055 | True |
| layout | metrics.f_score (higher better, strata-synth-layout-r2:test) | 0.948025 | 0.955148 | False |
| classifier | metrics.accuracy (higher better, strata-synth-layout-r2:test) | 0.9375 | 0.9875 | False |

## Pipeline
```json
{
  "e2e_layout_test": {
    "e2e_cer": 0.134673,
    "word_accuracy": 0.830427,
    "matched_word_accuracy": 0.854517,
    "detection_recall": 0.971808,
    "detection_precision": 0.935458,
    "reading_order_accuracy": 0.971831,
    "reading_order_pairs": 1208316,
    "gt_words": 11812,
    "pred_words": 12271
  },
  "e2e_pages_en_test": {
    "e2e_cer": 0.10749,
    "word_accuracy": 0.890426,
    "matched_word_accuracy": 0.931083,
    "detection_recall": 0.956333,
    "detection_precision": 0.962074,
    "reading_order_accuracy": null,
    "reading_order_pairs": 0,
    "gt_words": 3687,
    "pred_words": 3665
  },
  "tables_e2e_layout_test": {
    "gt_tables": 42,
    "pred_tables": 43,
    "table_detection_recall": 1.0,
    "shape_accuracy_of_found": 0.928571,
    "cell_text_exact_accuracy": 0.801227,
    "methodology": "end-to-end; cell text includes OCR errors; cells of missed tables count as wrong"
  },
  "tables_structure_test": {
    "tables": 101,
    "shape_accuracy": 0.970297,
    "row_count_accuracy": 1.0,
    "col_count_accuracy": 0.970297,
    "text_to_cell_accuracy": 0.986032,
    "cell_text_exact_accuracy": 0.978157,
    "cell_structure_accuracy": 0.989236,
    "cell_structure_precision": 0.994845,
    "cell_structure_f1": 0.992033,
    "table_structure_exact_accuracy": 0.950495,
    "span_cell_recall": 0.909091,
    "span_cell_precision": 1.0,
    "gt_span_cells": 55,
    "pred_span_cells": 50,
    "recognition_failures": 0,
    "words": 3150,
    "cells": 1877,
    "methodology": "GT table regions and GT word boxes/texts are given; measures structure recognition only. cell_structure_*: a predicted cell matches a GT cell iff (row, col, row_span, col_span) all match; GT spans come from table_cell regions when present (else all cells are 1x1). Tables whose recognition raised count as wrong for words and cells. Pages were deskewed like the pipeline (GT median word angle >= 1 degree); perspective/shear and residual skew < 1 degree are not corrected."
  },
  "fields_layout_test": {
    "precision": 0.666667,
    "recall": 0.596364,
    "f_score": 0.629559,
    "key_recall": 0.698182
  },
  "benchmark": {
    "pages_per_second": 1.233,
    "latency_ms": {
      "p50": 783.87,
      "p95": 1241.96,
      "p99": 1297.3,
      "mean": 811.01,
      "max": 1316.78
    },
    "peak_rss_gb": 1.587,
    "load": 4.4
  }
}
```

## Release gates
```json
{
  "production_ready": false,
  "summary": {
    "blocking": [
      "M5 model:strataocr-recognition-ctc@0.1.0+rc1-recognizer-20261126-065322: held-out evaluation on REAL (non-synthetic) documents",
      "M7 model:strataocr-recognition-ctc@0.1.0+rc1-recognizer-20261126-065322: registry status is stable (explicit promotion)",
      "M5 model:strataocr-detection-seg@0.1.0+det-smoke-20261125-121651: held-out evaluation on REAL (non-synthetic) documents",
      "M6 model:strataocr-detection-seg@0.1.0+det-smoke-20261125-121651: not a smoke-test model",
      "M7 model:strataocr-detection-seg@0.1.0+det-smoke-20261125-121651: registry status is stable (explicit promotion)",
      "M8 model:strataocr-detection-seg@0.1.0+det-smoke-20261125-121651: trained from a clean, known source commit",
      "P6 product: container image build verified",
      "P8 product: every supported language has real held-out evaluation evidence"
    ],
    "required": 32,
    "required_passed": 24
  }
}
```
