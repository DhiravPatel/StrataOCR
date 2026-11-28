# ADR-0016: Table structure recognition — deterministic baseline first

## Status
Accepted (baseline, v0.2 as of T-038). Implemented in `strataocr/tables/structure.py`
(`STRUCTURE_VERSION = table-structure-v0.2`) and evaluated by `strataocr/tables/evaluate.py`. Extended by ADR-0020 (learned model + hybrid reader; this reader remains the ruled-grid path and the fallback).

## Context
Prompt §15 requires row, column and cell detection, merged cells, text-to-cell association, and JSON/HTML/CSV
export. It also says complex tables must never be flattened into misleading CSV. There is no learned table model yet,
and no real annotated tables.

## Decision
A deterministic, image-based baseline (no external engine):
- **Ruled tables:** ruling lines are found with long, thin morphological openings. A candidate line must also be a
  thin intensity valley in its median cross-profile. This rejects the hard edges of fold/shadow bands, which
  adaptive thresholding otherwise turns into full-length "lines". Separators are the clustered line positions.
- **Interrupted separators (v0.2):** a separator that merged cells interrupt can cover less than half the table. It
  is recovered if a text-height-scale opening covers at least 90% of at least one cell edge, touches the separators
  that bound that edge, and is a valley. Cell padding keeps text from ever spanning separator to separator.
- **Merged cells:** a cell spans grid columns when the vertical separator is missing inside its row band. It spans
  grid rows (new in v0.2) when the horizontal separator is missing across its column band. Presence is tested
  within ±4 px of the separator's global position to absorb residual skew.
- **Unruled tables:** used when there are fewer than 2 ruling lines in either direction, which includes a lone
  header underline. Rows come from y-projection gaps and columns from x-projection gaps, flagged with a warning.
  No spans are inferred.
- **Text assignment:** words are assigned to cells by center, and keep word references for provenance.
- **Outer borders:** the crop gets a margin of about one text height, because regions hug the text. Borders that
  still fall outside the crop are closed at the crop edge.
- **CSV:** only produced when the structure is a simple grid (`csv_valid`); otherwise export is refused.

## Synthetic data (T-038)
`PagesConfig.table_merge_probability` and `table_unruled_probability` both default to 0, which reproduces existing
datasets byte for byte with no extra RNG draws (unit-tested).
- **Merges:** when a flag is on, ruled tables get 1–3 non-overlapping merges: column spans of 2–3, or body row spans
  of 2–3. Internal separators are not drawn, and the text is placed once (row-span text is top-aligned). Merges
  that would hide an entire internal line are rejected, because that grid cannot be recovered from the image.
- **Unruled tables:** these have no rules (`none`) or only a header underline (`header`), with whitespace gutters.
- **Ground truth:** words keep the anchor group `t<k>-r<r>-c<c>`. Each cell also gets a region with
  `level: block`, `category: table_cell`, `group: t<k>-r<r>-c<c>-rs<rs>-cs<cs>` and no `order`. Layout training
  ignores it because it is not a layout class. Page `meta.tables` records the ruling style (`full | header | none`).

## Evidence
### tables-v2 test split
`configs/synthetic/tables-v2.yaml`, 60 test pages, 101 tables, 55 GT spanning cells. Report:
`benchmarks/reports/tables-structure-v2-synthetic-test.json`. Inputs are GT table regions and GT words. Pages are
deskewed like the pipeline, using the median GT word angle when it is at least 1°.

| subset | tables | shape | text→cell | cell structure (incl. spans) | table exact | span recall / precision |
|---|---|---|---|---|---|---|
| all | 101 | 0.970 | 0.986 | 0.989 | 0.950 | 0.909 / 1.000 |
| ruled | 76 | 0.974 | 0.987 | 0.989 | 0.947 | 0.909 / 1.000 |
| unruled (all) | 25 | 0.960 | 0.983 | 0.989 | 0.960 | n/a |
| unruled, header underline | 15 | 1.000 | 1.000 | 1.000 | 1.000 | n/a |
| unruled, no rules | 10 | 0.900 | 0.960 | 0.975 | 0.900 | n/a |
| with spans | 31 | 0.968 | 0.995 | 0.982 | 0.903 | 0.909 / 1.000 |
| geometric degradation | 13 | 0.923 | 0.985 | 0.967 | 0.923 | 0.750 / 1.000 |

Without deskew (raw rotated pages), the whole test set scores shape 0.891, cell structure 0.931, table exact 0.861
and span recall 0.818.

### Other datasets
- **tables-v2 validation (74 tables):** 1.0 on every metric. This split was used to develop v0.2, together with the
  first 150 train pages, so it is not an independent estimate. The test split above is the number to quote.
- **Regression check, v0.1 vs v0.2 (legacy datasets have no spans):**
  - layout-smoke validation, 31 tables: text-to-cell 0.996 → 1.0, exact cell text 0.993 → 1.0.
  - pages-smoke validation, 59 tables, deskewed: shape 0.949 → 0.983, text-to-cell 0.967 → 0.984.
- **Unit tests:** col and row spans, shading-band rejection, unruled inference, HTML escaping, CSV refusal, flag-off
  reproducibility, and generated span GT tiling.

## Consequences / risks
- All of this is synthetic: real-world performance is unmeasured.
- **Motion blur and low contrast** cause most remaining errors. Faint lines fail the long opening, so a ruled table
  falls back to unruled inference and its spans are lost (for example test-000008 and test-000011).
- **Perspective/shear** are not corrected by deskew, and geometric pages are clearly worse. In the pipeline, residual
  skew under 1° is also not corrected.
- **Unruled tables** depend on whitespace gutters. The generator uses wide gutters (about 1.8× the body size), so
  real tables with tight gutters will merge columns. The no-rules subset already loses columns (shape 0.90).
- Unruled spans and multi-line cells are neither generated nor inferred. Row-span text is always top-aligned.
- A learned structure model (T-018b) is needed for complex real tables. This ADR is the baseline that model must
  beat.
