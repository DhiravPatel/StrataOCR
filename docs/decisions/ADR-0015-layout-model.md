# ADR-0015: Layout model (StrataLayoutNet) and layout-aware reading order

## Status
Accepted. Implemented in `strataocr/layout/`, `strataocr/training/layout.py`,
`strataocr/pipeline/reading_order.py::assemble_blocks`.

## Context
The spec (§3.2, prompt §14) requires a custom layout region detector with classes title, heading, paragraph, list,
table, figure, caption, header, footer, page number and form field, plus reading order. Geometric XY-cut alone
cannot assign block types.

## Alternatives
- Object detector with box regression (anchor- or query-based). This adds more machinery, and box-NMS tuning is a known pain.
- Per-pixel semantic segmentation plus connected components. Simple, and it reuses the detector backbone.
- Graph or transformer models over OCR tokens. These need much more data, so they are deferred.

## Decision
Semantic segmentation over the **whole downscaled page** (long side 768), with the same residual and FPN backbone
style as the detector and a transposed-conv head at **stride 2**. Classes: the spec list minus "footer" (not yet
generated synthetically). Training loss is class-weighted cross-entropy plus multi-class dice.

Targets shrink each block by 1 output px; postprocessing expands components back. A no-model round trip on
validation gives F ≥ 0.98 for every class except page_number (0.83); stride 4 could not separate single-line
blocks (form-field F 0.57).

Reading order: lines join the layout region covering ≥ 50% of them. Leftover lines become XY-cut "text" blocks.
All blocks are ordered by XY-cut over block boxes. Text-less figure regions are kept as blocks.

## Rationale
This is fully owned, trainable on a laptop, and makes layout errors easy to inspect. The layout model is optional
in the pipeline: without it, behaviour is unchanged (geometric order, type "text").

## Consequences
- Block `type` is now a layout class.
- Synthetic page datasets gained `level: block` regions with `order`. Word-level consumers filter on `level == "word"`.
- `figure_probability` and `emit_blocks` default off, so earlier datasets stay byte-reproducible.

## Risks
- Synthetic templates are far more regular than real documents.
- No footer class is generated synthetically yet.
- Reading-order ground truth comes from template generation order.
- The model needs real annotated layouts before any claim about real documents.
