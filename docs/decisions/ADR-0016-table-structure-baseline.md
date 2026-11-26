# ADR-0016: Table structure recognition — deterministic baseline first

## Status
Accepted (baseline). Implemented in `strataocr/tables/structure.py`, evaluated by `strataocr/tables/evaluate.py`.

## Context
Prompt §15 requires row, column and cell detection, merged cells, text-to-cell association, and JSON/HTML/CSV
export. It also says complex tables must never be flattened into misleading CSV. There is no learned table model yet,
and no real annotated tables.

## Decision
A deterministic, image-based baseline (no external engine):
- **Ruled tables:** ruling lines are found with long, thin morphological openings. Separators are clustered line
  positions. A cell spans grid columns when the vertical separator is missing inside its row band.
- **Unruled tables:** rows come from word-center gaps and columns from x-projection gaps, flagged with a warning.
- **Text assignment:** words are assigned to cells by center, and keep word references for provenance.
- **Outer borders:** the crop gets a margin of about one text height, because regions hug the text and the outer
  ruling lines sit just outside them.
- **CSV:** only produced when the structure is a simple grid (`csv_valid`); otherwise export is refused.

## Evidence (synthetic validation, GT regions and GT words)
31 tables: row/column count accuracy 1.0, text-to-cell 0.996, exact cell text 0.993. Unit tests cover merged cells,
unruled inference, HTML escaping and CSV refusal.

## Consequences / risks
- Synthetic tables are all ruled and have no spans, so real-world performance, unruled tables, and row spans are unmeasured.
- A learned structure model (T-018b) is needed for complex real tables.
- This ADR is the baseline that the learned model must beat.
