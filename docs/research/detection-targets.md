# Detection target representation

Status: Proposed. No detector code exists yet (ADR-0006).

## Alternatives
- Direct geometry regression (EAST, 2017): per-pixel score plus box geometry.
- Segmentation with learned binarization (DBNet, 2019): probability and threshold maps.
- Shrunk text-region probability map with classical postprocessing (proposed baseline).
- Link-based or character-level methods for curved or dense text.
- Line segmentation by classical image processing.

## Tradeoffs
- Regression: fast, but sensitive to long text and rotation handling.
- Segmentation maps: handle arbitrary polygons, simple labels from polygon shrinking; require careful postprocessing (threshold, unclip) and can merge adjacent lines.
- Learned binarization removes a fixed threshold but adds a training component.
- The shrink-then-unclip pair is a hyperparameter coupling that biases boxes if mismatched.

## License concerns
Papers and public reference implementations may be studied. Reference code and pretrained detector weights must not enter Track A. Any dataset used for training must pass the manifest license policy.

## Chosen baseline (proposed)
Multi-scale fused CNN predicting a shrunk probability map; threshold, connected components, minimum-area rotated rectangle, unclip, mean-probability score. Matching at IoU 0.5 with one-to-one greedy assignment.

## Open risks
- Real-page data with polygon labels is not available or verified; synthetic page generation does not exist yet.
- Curved text, dense small text and touching lines are likely failure modes.
- Threshold and unclip values are unvalidated.
