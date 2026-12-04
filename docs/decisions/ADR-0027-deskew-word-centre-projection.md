# ADR-0027: Page deskew from word-centre projection profiles, before orientation

## Status
**Accepted (2026-12-03).** Implemented in `strataocr/pipeline/deskew.py` and `OCRPipeline._process_page`, with tests in
`tests/unit/test_deskew.py` and `tests/integration/test_pipeline.py::test_skewed_page_is_deskewed_and_mapped_back`.
The decision was made on the real **validation** split only (ADR-0026).

## Context
Spec v2 REQ-OCR-008 requires deskew for pages rotated up to ±15 degrees. The pipeline estimated skew as the median
`minAreaRect` angle of the detected word boxes, then deskewed when the estimate was at least 1 degree.

The rotation robustness report (ADR-0026 amendment, `evaluate-pages --rotate-deg`) showed that this never worked on
real pages. With the RC6 models, on the 220 validation pages:

| Rotation | Deskew error p50 | Within 1 degree | Page CER (0.343 unrotated) |
|---|---|---|---|
| −15 | 15.0 | 0.0 % | 0.846 |
| −7.5 | 7.5 | 0.0 % | 0.498 |
| +7.5 | 7.5 | 0.4 % | 0.524 |
| +15 | 15.0 | 1.8 % | 0.848 |

Cause: 81–92 % of the detector's boxes on a tilted page are **axis-aligned**. The detector was trained on upright
synthetic words, and at its output stride a short tilted word is a blob whose minimum-area rectangle is upright. The
median angle was exactly 0 on most pages, so the pipeline never deskewed them.

Orientation was also chosen **before** deskew. At ±15 degrees, about half the pages (105 and 107 of 220) were turned
90 or 270 degrees by mistake.

## Decision
1. **Estimate skew from word centres, not word-box angles.**
   - For each candidate angle, project the centres of the detected words onto both rotated axes.
   - Bin each projection at half the median word height.
   - Score the angle by the sum of squared bin counts of both projections.
   - Search a 0.5 degree grid over ±`deskew_max_degrees` (default 20), then refine at 0.05 degrees.
   - When scores tie, take the angle nearest 0.
   - This works with axis-aligned boxes, because the centres still lie on the tilted lines.
   - Page borders, gutters and figures take no part, because only detected words are used.
   - It costs about 1.5 ms per page.
2. **Deskew before orientation.**
   - A page is a rigid rotation: lines run at the skew angle and columns at that angle plus 90 degrees. Scoring both
     axes therefore gives the same estimate for upright and sideways pages (unit-tested).
   - The pipeline runs: detect → estimate skew → (rotate and re-detect when |skew| ≥ 1) → 0/90/180/270 orientation
     on the deskewed page → crop and recognize.
3. **Rotate onto an expanded canvas** (`rotate_expanded`).
   - No page corner is cut off.
   - The new area is filled with the median border value (the paper colour). Before, replicated edge pixels were used,
     which a detector can read as strokes.
4. **Geometry (ADR-0006 unchanged).**
   - Reading order, line grouping, layout and table structure run in the deskewed, upright frame, where lines are
     horizontal.
   - Every output polygon is mapped back to the original page through the 90-degree un-rotation and then the inverse
     deskew affine, and clipped to the page.
   - Line, block and cell polygons of a deskewed page are therefore rotated quadrilaterals. They are still clockwise
     from the top-left.
   - `PageQuality.skew_degrees` keeps its sign (OpenCV, counter-clockwise positive): a page turned counter-clockwise
     by a degrees reports about −a.
   - `rotation_applied` is the turn plus the skew, as before.

## Evidence (RC5 detector + RC6 recognizer, real validation split, paired over books)

| Run | Old pipeline CER | ADR-0027 CER | Paired delta CI95 | Deskew error p50 / p95 | Within 2 degrees |
|---|---|---|---|---|---|
| Unrotated | 0.3428 | 0.3423 | −0.0005 [−0.0014, +0.0003], within noise | – | – |
| −15 | 0.846 | 0.372 | −0.474 [−0.516, −0.431] | 0.45 / 2.5 | 91.8 % |
| −7.5 | 0.498 | 0.364 | −0.134 [−0.154, −0.114] | 0.33 / 2.4 | 92.3 % |
| +7.5 | 0.524 | 0.366 | −0.159 [−0.184, −0.134] | 0.35 / 1.9 | 95.9 % |
| +15 | 0.848 | 0.377 | −0.472 [−0.506, −0.436] | 0.50 / 2.7 | 90.0 % |

- **Wrong 90/270 turns** (`page_rotated` warnings):
  - at ±15 degrees, 105 and 107 of 220 pages before, 4 and 4 after;
  - at ±7.5 degrees, 4 and 7 before, 5 and 5 after;
  - unrotated, 2 before and 2 after.
- **Synthetic non-regression** (RC6 pipeline evaluation datasets, test split, same models):
  - layout E2E CER 0.06684 → 0.06677, with detection recall and precision unchanged;
  - English pages E2E CER 0.0411 → 0.0411;
  - table detection and cell text unchanged.
- **Reports:**
  - `benchmarks/reports/real/robustness/deskew-v2/`;
  - `benchmarks/reports/real/comparisons/deskew-v2-*.json`.
  - The pre-fix rotated reports stay in `benchmarks/reports/real/robustness/` as the baseline.

## Consequences
- Rotations within ±15 degrees now cost about 0.02–0.035 CER on real pages, instead of 0.15–0.5. The remainder comes
  from interpolation blur and the estimate's residual: 4–10 % of pages are more than 2 degrees off.
- A page rotated by more than `deskew_max_degrees`, or by close to 45 degrees, is outside the estimate's range.
  Orientation still handles multiples of 90 degrees.
- A deskewed page costs one extra detection pass, as before.
- `tables/evaluate.py` still deskews from ground-truth word angles. It measures structure recognition alone, so this
  decision does not affect it.

## Alternatives considered
- **Image projection profiles on binarized pixels.** These do not depend on the detector, but real scans have dark
  borders, gutters, ruled lines and pictures that distort the profile. The detected words avoid that.
- **Weighting the box-angle median by aspect ratio.** On tilted real pages, almost no boxes have a non-zero angle
  (session 24 diagnosis), so there is nothing to weight.
- **Training the detector on rotated words.** A worthwhile later improvement, but it needs a detector retrain and RC.
  It would not remove the need for a page-level estimate.
