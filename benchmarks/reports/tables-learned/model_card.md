# Model card: strataocr-table-split 0.1.0+table-split-smoke-20261126-112006

> Generated from `provenance.json` and `evaluations/*.json`. Do not edit numbers by hand.

## Summary
- Task: table
- Track: **strataocr-scratch** (initialization: `random`, pretrained weights used: `false`)
- Architecture: strata-table-split v0.1.0, 3,349,178 parameters
- Smoke test: **True** — proves the pipeline only; not for production use.
- Research only: False
- Checkpoint SHA-256: `bd4e509f92ee6e7a664ffd0034fb4e626b939aa56b853a7ff60b893ee5b26461`
- Source commit: `8df84b2d41a9001ae1b797beaec5eec338bcf965-dirty`; seed 42
- Trained on: mps (arm64, macOS-27.0.1-arm64-arm-64bit-Mach-O)

## Training data
- `strata-synth-tables-v2-r2` v0.2.0 (manifest `6e7b23f23019…`), splits ['train'], license purpose `training-commercial`
- `strata-synth-tables-v2-r2` v0.2.0 (manifest `6e7b23f23019…`), splits ['validation'], license purpose `training-commercial`

## Training summary
- Steps: 2720, duration: 1611.2 s, best step: 2720
- Training samples: None; non-finite events: None

## Evaluation
### strata-synth-tables-v2-r2 v0.2.0 — split `test` (101 samples, origin: synthetic)
| metric | learned | hybrid | rule-based baseline |
|---|---|---|---|
| cell_structure_f1 | 0.9910 | 0.9972 | 0.9920 |
| shape_accuracy | 0.9901 | 0.9802 | 0.9703 |
| table_structure_exact_accuracy | 0.9208 | 0.9802 | 0.9505 |
| span_cell_recall | 0.8364 | 1.0000 | 0.9091 |

### Validation split (used for model selection)
P 0.9393, R 0.9914, F 0.9646

## Language support statement
A language is only *supported* once it has real (non-synthetic) held-out evaluation evidence and documented limitations. Characters being present in the vocabulary does not imply support.

## Known limitations
- Trained on synthetic data only unless listed otherwise above; accuracy on real scans is unmeasured.
- Scores are raw posteriors, not calibrated probabilities.
- Table structure only, given a table region and word boxes; validation metrics recorded at training time use the postprocessing version of that time (see the test-split report for the current one). In the pipeline it runs as the hybrid reader: rule-based for full ruling grids, learned otherwise.
