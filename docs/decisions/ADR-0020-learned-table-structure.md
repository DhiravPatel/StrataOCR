# ADR-0020: Learned table structure model (StrataTableNet) and the hybrid table reader

## Status
Accepted. This ADR extends ADR-0016 and does not supersede it: the rule-based reader stays, and it stays the fallback.
Implemented in:
- `strataocr/tables/learned.py`
- `strataocr/training/tables.py`
- `strataocr/evaluation/table_eval.py`
- `PipelineConfig.table_reader`

Evidence is in `benchmarks/reports/tables-learned/`.

## Context
The ADR-0016 reader (v0.2) reaches 95% of tables exactly right on the tables-v2 test split. Its errors fall where ruling lines are interrupted or degraded, and where the merged-cell logic depends on those lines. T-038 asked for a learned, span-aware model that is measured against that reader on the same split and integrated only where it wins.

## Decision
1. **Model.** StrataTableNet is Track A: own architecture, random init, 3.35 M parameters. It uses a residual and FPN backbone with row and column strip-pooling context, at output stride 2. It predicts two separator maps, one for row separators and one for column separators. Targets draw each cell's bottom and right edge, excluding the table frame, so separators are **absent inside merged cells**. The same maps therefore give both the grid and the spans.
2. **Postprocessing** (`table-structure-learned-v0.2`):
   - Grid lines come from peaks of the 90th-percentile profile.
   - Narrow empty edge bands are dropped, since they come from frame responses.
   - Neighbouring grid cells are merged by union-find wherever the separator between them is absent (mean presence < 0.5).
   - A non-rectangular merge is split back into atomic cells, with a warning.
   - Words are assigned to cells by their centre.
   
   The thresholds were chosen on the validation split only.
3. **Evaluation.** Both readers run through the same `evaluate_table_structure` with GT regions and words. `strataocr evaluate` on a table artifact writes a single report with learned, hybrid and baseline results and the per-subset breakdown. Training selects the best checkpoint by that evaluator's cell F1 on validation.
4. **Integration: the hybrid reader.** If the rule-based reader finds a full ruling grid, its result is kept. Otherwise the learned reader runs and the result carries the warning `hybrid_unruled_route`.
   - This is the pipeline default *only when a table model is active*. With no active model the pipeline uses the rule-based reader, exactly as before.
   - `table_reader: rules | learned | hybrid` can override the routing.
   - The output records `structure_version` as `table-structure-v0.2+table-structure-learned-v0.2`, and adds the table model to `models`.
5. **Release integration.**
   - The family `strataocr-table-split` is an optional release-gate family: M1–M3 are required, the quality gates are advisory.
   - The RC orchestrator compares table models by the hybrid reader's cell F1 (`PRIMARY_METRIC["table"]`).
   - `rc2.yaml` builds one.
   - ONNX parity covers the table task.

## Evidence (synthetic tables-v2-r2 test split, 101 tables)
Tables exactly right: hybrid **0.980**, baseline 0.950, learned alone 0.921. Cell F1 is 0.997, 0.992 and 0.991 respectively. Span recall is hybrid 1.0 vs baseline 0.909.

The hybrid is at least as good as the baseline on every subset. It is better on the ruled, with-spans and geometric subsets, and tied on unruled.

## Consequences
- The learned reader alone is **not** the default: it loses on whole-table exactness.
- Unruled tables gain nothing yet, because the learned and alignment readers tie there. Improving unruled tables needs more varied unruled training data, not routing.
- The test split was seen once before the postprocessing fix (see the report's disclosure). The next table model must be confirmed on a freshly generated test split or on real tables.
- All evidence is synthetic, so this gives no real-document claim (M5/P8 unaffected).

## Amendment (2026-11-30): varied unruled tables (T-047)

### Change
- **Generator.** New opt-in flag `table_unruled_variety` (`strataocr/synthetic/pages.py`, `_table_unruled_v3`). It is off by default and draws no extra random numbers when off. `tables-v2-r2` was regenerated from its recorded config and all three splits came out byte-identical to the manifest SHA-256. Unruled tables now vary in:
  - **ruling style:** `none`, `header`, `booktabs` (top, header and bottom rules) or `stripes` (shaded alternate rows);
  - **gutters:** 0.6–1.8 × body size;
  - **per-column alignment:** left, right or centre;
  - **cell content:** wrapped multi-line cells, and empty cells (ragged rows, a blank stub header).

  Every row and column keeps visible text. Cell boxes now sit at the **midpoints of the visible whitespace gutters**, so separator targets no longer depend on invisible layout parameters. Page meta records `align`, `multiline`, `ragged` and `gutter_body` per table. Output is byte-reproducible across `PYTHONHASHSEED` (test added).
- **Evaluator.** The unruled styles are now `header`, `none`, `booktabs` and `stripes`. The breakdown adds `unruled_{booktabs,stripes,multiline,ragged,aligned,narrow_gap}` where the page meta has those tags. Older datasets carry no tags, so their reports are unchanged.
- **Datasets** (synthetic, validated, OFL fonts):
  - `strata-synth-tables-v3` 0.1.0: train 600, validation 60, `configs/synthetic/tables-v3.yaml`.
  - `strata-synth-tables-v3b` 0.1.0: train 900, validation 80, merge probability 0.8, `tables-v3b.yaml`.
  - Held-out test `strata-synth-tables-v3-heldout` 0.1.0: **separate seed**, test split only (150 pages, 253 tables, 134 unruled), `tables-v3-heldout.yaml`. It is the same generator distribution as the training data, so the test is in-distribution for the new models and out-of-distribution for the active one.
- **Postprocessing is unchanged** (thr 0.35, `present_thr` 0.5). A validation-only sweep found `present_thr` 0.3 gaining one of 48 unruled validation tables and nothing on v2-r2 validation. That is too little evidence to change a global default, which would also change the active model.

### Results (`strataocr evaluate` / `strataocr models compare`; evidence in `benchmarks/reports/tables-learned/t047-*`)
**Before training:** the active model `0.1.0+rc2-table-20261128-150230` collapses on varied unruled tables (v3 validation: hybrid unruled exact 0.042). The rule-based alignment reader does better (0.604), but it fails on multi-line rows (0.24).

**Iteration 1** (`0.1.0+table-split-v3-20261130-154504`, `configs/tables/learned-v3.yaml`) is rejected:
- v3-heldout: hybrid exact 0.490 → 0.937.
- v2-r2 test: it **regressed**. Hybrid cell F1 went 0.9972 → 0.9908 (paired CI95 [−0.0133, −0.0015], p=0.006), and learned span recall went 0.84 → 0.38.
- Cause: merged cells only occur in ruled tables, which became half the data. Span ability then swung between checkpoints (validation learned span recall 0.23 at the selected checkpoint, 0.68 at the last one).

**Iteration 2** (`0.1.0+table-split-v3b-20261130-164040`, `configs/tables/learned-v3b.yaml`, 7120 steps, best validation cell F1 0.9945 at step 7120):

| split | metric | active (RC2) | v3b | paired test |
|---|---|---|---|---|
| v3-heldout test (253 tables) | hybrid tables exact | 0.490 | **0.929** | better, CI95 [0.375, 0.494], p=0.0005 |
| | hybrid cell F1 | 0.667 | 0.980 | better, CI95 [0.265, 0.361], p=0.0005 |
| | unruled exact (134) | 0.075 | **0.896** | — |
| | ruled exact (119) / with spans (44) | 0.958 / 0.955 | 0.966 / 0.977 | span recall within noise |
| v2-r2 test (101 tables) | hybrid exact / cell F1 | 0.980 / 0.9972 | 0.980 / 0.9972 | equal |
| | learned exact | 0.921 | 0.970 | within noise, p=0.114 |

The v3b unruled subsets on the held-out test are:

| subset | tables exact |
|---|---|
| none | 0.966 |
| stripes | 0.939 |
| aligned | 0.887 |
| ragged | 0.887 |
| narrow gap | 0.884 |
| multiline | 0.881 |
| booktabs | 0.875 |
| header | 0.825 |

### Consequences
- **The T-047 target (unruled tables exact > 0.96 on a fresh split) is NOT met: 0.896.** v3b is better than the active model on the new distribution and not worse on the old one, so it is a reasonable recipe for the next RC. It stays `experimental` and is not activated. Production models come from a clean-commit RC build.
- On validation, the remaining unruled errors were spurious column merges (a weak separator in one row). Possible fixes are a postprocessing rule for unruled tables (e.g. require evidence of a span before merging) or more training. Either must be **chosen on validation** and confirmed on a **newly seeded** held-out split, because `tables-v3-heldout` has now been used for two model evaluations.
- Unruled tables with column-spanning headers are not generated, so a learned unruled span stays unmeasured.
- All evidence is synthetic. This makes no real-document claim (M5/P8 unaffected).

## Amendment (2026-12-01): word-evidence rule for unruled column merges — rejected
**Hypothesis.** v3b's remaining unruled errors are spurious column merges, which show up as low span precision. In an unruled
table, a real column-spanning cell is visible only through its text, which crosses the missing separator. So on the
hybrid reader's unruled route, merge two horizontally adjacent cells only when a word straddles the separator.

**Validation only** (`benchmarks/reports/tables-learned/t047-colmerge-word-rule-validation.json`):

| model | split | tables exact (off → on) | unruled exact | span precision / recall |
|---|---|---|---|---|
| v3b | tables-v3 (93) | 0.968 → 0.968 | 0.938 → 0.958 | 0.853 → 0.900 / 1.000 → **0.931** |
| v3b | tables-v3b (126) | 0.968 → 0.968 | 0.942 → 0.942 | 0.957 → 0.967 / 1.000 → 1.000 |
| v3b | tables-v2-r2 (74) | 0.986 → 0.986 | unchanged | unchanged |
| active RC2 | tables-v3b (126) | 0.595 → 0.643 | – | – |

**Decision: rejected; the code was not kept.** For v3b the primary metric does not move on any split. On tables-v3 the
rule fixes one unruled table but breaks one with a genuine merged cell whose text does not cross the separator (2 of 29
real spans lost). Tuning it further on 93 validation tables would be overfitting. The held-out sets were not used.
The next step for unruled tables is model-side: more unruled training variety, or span evidence learned from the text
layer, not a geometric rule.
