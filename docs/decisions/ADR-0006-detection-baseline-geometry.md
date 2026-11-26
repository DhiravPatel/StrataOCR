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
