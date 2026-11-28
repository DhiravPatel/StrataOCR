# T-038 — learned table structure (StrataTableNet) vs rule-based reader

Date: 2026-11-26.
Model: `strataocr-table-split@0.1.0+table-split-smoke-20261126-112006`. It is Track A (random init) with 3.35 M parameters, trained for 2,720 steps (40 epochs, 545 train tables) on MPS in 26.9 min. Its provenance commit is `8df84b2-dirty`, because it was trained from uncommitted session-5 code. The registry status is **candidate**, and the model is active as the optional table model.

Data: `strataocr-synth-tables-v2-r2` v0.2.0. This is **synthetic** data: train for training, validation for checkpoint selection and the postprocessing choice, and test for the numbers below (101 tables). The evaluator is the same `evaluate_table_structure` used for the baseline, with GT table regions, GT word boxes and text, and the same deskew. Only the structure reader changes.

Readers compared:
- **baseline**: `table-structure-v0.2`, from ruling lines or text alignment (ADR-0016).
- **learned**: `table-structure-learned-v0.2`, the StrataTableNet separator maps plus grid and span postprocessing.
- **hybrid**: the baseline when it finds a full ruling grid, otherwise learned. This is the pipeline default when a table model is active.

## Test split (101 tables), from `test-split-head-to-head.json`

| metric | learned | hybrid | baseline |
|---|---|---|---|
| cell structure F1 | 0.9910 | **0.9972** | 0.9920 |
| cell structure precision | 0.9898 | **1.0000** | 0.9948 |
| cell structure recall | 0.9923 | **0.9944** | 0.9892 |
| shape accuracy | **0.9901** | 0.9802 | 0.9703 |
| tables exactly right | 0.9208 | **0.9802** | 0.9505 |
| span cell recall | 0.8364 | **1.0000** | 0.9091 |

Breakdown, shown as tables exact (cell F1):

| subset | n | learned | hybrid | baseline |
|---|---|---|---|---|
| ruled | 76 | 0.908 (0.990) | **0.987 (0.998)** | 0.947 (0.991) |
| unruled | 25 | 0.960 (0.995) | 0.960 (0.995) | 0.960 (0.995) |
| with spans | 31 | 0.774 (0.974) | **1.000 (1.000)** | 0.903 (0.982) |
| without spans | 70 | **0.986 (0.998)** | 0.971 (0.996) | 0.971 (0.996) |
| geometric degradations | 13 | 0.923 (0.993) | **1.000 (1.000)** | 0.923 (0.974) |

**Decision:** the hybrid is at least as good as the baseline on every subset and better overall, so it is integrated (`PipelineConfig.table_reader = "hybrid"`, active only when a table model is active). The learned reader alone is not used by default, because it is worse on tables exact. Its gains come from ruled tables where the rule-based reader cannot recover a complete grid (degraded or interrupted lines), and that is exactly where the hybrid routes to it. On unruled tables the two readers are tied.

## Honest disclosure: postprocessing v0.1 → v0.2
The first test run used postprocessing v0.1 and gave: learned tables exact 0.505, shape 0.545, hybrid 0.881. Those numbers showed that the row count was wrong. The cause was diagnosed **on the validation split**: rows were over-counted by exactly one, from a separator response on the table frame. The fix drops an edge band that contains no word centre *and* is narrower than 1.5 median text heights. The width limit was added because the generator oracle unit test showed that real empty edge columns must be kept; it left both the validation and test numbers unchanged. That fix and the span-presence threshold (`present_thr` 0.3 → 0.5; the plateau on validation was 0.5–0.6, with span precision dropping at 0.7) were chosen on validation only. On validation, row-count accuracy went from 0.595 to 1.0 and tables exact reached 0.986. The network weights did not change.

Even so, the test split was seen once before the fix, so it is no longer pristine for this postprocessing. The next table model must be confirmed on a freshly generated test split (a new seed) or on real tables.

## ONNX
`onnx_parity.json`: opset 18, parity passes at 256×192, 640×480 and 1024×768 (max abs diff 1.8e-4, separator decisions agree).

## Limitations
- Synthetic tables only; no real-document evidence. It does not count toward M5 or P8.
- GT word boxes are used here; in the pipeline, detector and recognizer errors add on top.
- Unruled tables gain nothing yet: the learned reader ties the alignment baseline there (0.96 exact).
