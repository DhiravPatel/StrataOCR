# ADR-0006: Detection baseline and geometry convention

## Status
Accepted and implemented in `strataocr/detection/` and `strataocr/training/detection.py`. Amendment 1 at the end supersedes any conflicting text, notably word-level targets and output stride 2.

## Context
Detection is the second model needed for page-level OCR (specification section 3.2). It needs one geometry convention, matching, postprocessing and visualization before architecture tuning.

## Alternatives
1. Regression-based detectors (EAST-style box regression).
2. Segmentation-based detectors with differentiable binarization (DBNet-style).
3. Shrunk text-region probability map with classical postprocessing (proposed).
4. Detector-free pipelines (line segmentation by projection profiles).

See `docs/research/detection-targets.md`.

## Decision (proposed)
- Model: custom CNN with multi-scale (FPN-style) feature fusion that predicts a shrunk text-region probability map.
- Postprocessing: threshold, connected components, minimum-area rotated rectangle, unclip (expand), emit polygons plus mean-probability score.
- Geometry convention: page pixel coordinates of the original image; origin top-left; x right, y down; polygons as clockwise point lists starting at the top-left point. Preprocessing transforms must be invertible back to this space.
- Evaluation: IoU-matched precision, recall and F-score at IoU 0.5 using one-to-one greedy matching.
- Training data: `strata-pages-jsonl` records (see `docs/data-governance/dataset-manifest.md`), whose polygon validator already checks bounds and non-degeneracy.

## Rationale
A probability-map target is simple to train from polygons, supports arbitrary quadrilaterals, and keeps postprocessing deterministic and testable.

## Consequences
- Synthetic page generation with polygon labels is needed (only line generation exists today).
- Page-record polygons are validated for bounds and area, but orientation (clockwise, start point) is not yet validated.

## Risks
- Shrink and unclip ratios are hyperparameters that may bias box tightness.
- Touching lines in dense Indic text, curved text and very small text may merge components.
- Greedy IoU matching can undercount in dense layouts.
- The convention may need amendment when rotation and PDF rasterization are added.

## Amendment 1 (2026-11-25): implemented, word-level targets

- **Granularity: word-level.** StrataDetNet predicts word regions, not full lines. The pipeline
  (`strataocr/pipeline/reading_order.py`) groups words into lines by vertical overlap and horizontal gap,
  and lines into blocks by recursive XY-cut. Rationale: recognizer inputs stay short (it is trained on
  1–4-word lines); forms, tables and multi-column pages separate naturally; Indic and Latin words are
  space-delimited in the target languages. Cost: inter-word context is lost to the CTC recognizer, and
  scripts without spaces would need line-level detection.
- **Output stride 2** (stride 4 was too coarse for 14 px body text after shrinking).
- **Shrink rule** `D = min(w·h·(1−r²)/(2(w+h)), f·min(w,h))` with r=0.6 and f=0.25, applied to the word's
  minimum-area rectangle. Postprocessing inverts it exactly (fixed point, `strataocr/detection/geometry.py`)
  instead of using a heuristic unclip ratio.
- **Measured geometry round trip** (GT polygons → targets → postprocess, no model):
  `tests/unit/test_detection_geometry.py::test_targets_postprocess_round_trip` requires F > 0.97 and
  mean IoU > 0.85. With the first `+1 px`/half-pixel extent corrections the mean IoU was 0.77. Removing
  them raised it to 0.905, so those corrections were dropped.
- Loss: BCE with 3:1 hard-negative mining plus dice, with ignore masks for words too small to represent
  and words cut by training crops.

## Amendment 2 (2026-12-02): word fragmentation on letterpress pages (T-062, detector side)
**Finding (real Wikisource validation split only).**
- Missing words are rare: about 3% of unmatched reference words are explained by missing output.
- Some languages produce too many words. Hypothesis words per reference word (median page): te 1.57, ml 1.36,
  ta 1.29, kn 1.19; mr/gu about 1.0.
- On sampled pages (v4 recognizer), boxes per reference word were ml 1.95 and te 1.47. Recognized spaces inside one
  box added almost nothing (ml 1.95 → 1.99 tokens), so the inflation is in the detector.
- Many boxes hold 1–2 characters (ml 329 of 683).
- Drawn boxes show why. Letterpress Malayalam and Telugu set each akshara apart, about as widely as the words.
  "അങ്ങയ്ക്കറിഞ്ഞുകൂടാത്തതല്ല" becomes 4 boxes. The detector was trained only on Noto Sans pages with normal
  spacing, so it has never seen spaced letters inside one word.

**Rejected: a geometric merge.** `PipelineConfig.word_merge_gap` joins same-line boxes whose gap is under a fraction
of their height (`strataocr/pipeline/word_merge.py`). It stays **off**; the setting is kept for future detectors.

Tested on validation with recognizer `rec-v4-book`, paired over 120 books (`evaluate-pages --set`):

| `word_merge_gap` | overall CER change, 95% CI | per language |
|---|---|---|
| 0.0 (overlapping boxes only) | −0.0009 [−0.0029, +0.0008] | within noise |
| 0.1 | +0.0023 [−0.0007, +0.0052] | hi, mr, kn significantly worse |
| 0.2 | +0.0160 [+0.0114, +0.0210] | worse |
| 0.3 | +0.0429 [+0.0347, +0.0518] | worse |

Telugu and Malayalam never improved significantly. A lower binarization threshold (`det_threshold` 0.2 instead of
0.3) was also within noise overall and worse for Kannada. The gaps inside a word overlap the spaces between words,
so geometry alone cannot separate them.

**Decision: fix it in the training data.** Synthetic pages can be letter-spaced (ADR-0008 amendment, `letter_spacing`),
and words keep one box. The detector recipe `configs/detection/v4-book.yaml` trains on `pages-r2` plus
`strata-synth-pages-v3-book` (book-print fonts, print effects, 40% letter-spaced pages). Detection training accepts
`data.extra_train_manifests`; when unset it is left out of the recorded config, so earlier recipes keep their hash.

**Result (experiment `det-v4-book`).**
- **Setup:** random init, 4,044 steps on MPS, 2,700 pages. It is not activated: it was trained from a dirty tree,
  so RC5 rebuilds it.
- **Synthetic held-out F** against the active RC3 detector, paired:
  - `pages-r2` test: 0.974 → 0.990, CI95 [+0.011, +0.022].
  - Book-print test: 0.726 → 0.978.
- **Real validation** (decision; served pipeline with the active RC4 recognizer):
  - Page CER 0.401 → 0.368, CI95 [−0.054, −0.018]; word recall +0.013.
  - 6 languages better, 4 within noise, none worse.
  - Median words output per reference word: te 1.57 → 1.23, ml 1.36 → 1.21, ta 1.29 → 1.10, kn 1.19 → 1.09.
- **Real test** (used once, to confirm):
  - Page CER 0.473 → 0.427, CI95 [−0.078, −0.023].
  - Better: ta −0.112, ml −0.060, kn −0.033, te −0.023, bn, gu, hi.
  - Within noise: en, mr, pa. Worse: none.
- **Reports:** `benchmarks/reports/real/comparisons/det-v4-book-{validation,test}.json`.
