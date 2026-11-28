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
