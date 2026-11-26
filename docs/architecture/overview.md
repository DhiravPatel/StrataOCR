# Architecture overview

Status legend: Implemented (code exists), Planned (no code beyond empty package or none at all).

## Module map
| Package | Purpose | Status |
|---|---|---|
| `strataocr/core` | Errors with stable codes, device detection, Unicode utilities, atomic I/O and safe paths, hashing, environment capture | Implemented |
| `strataocr/data` | Dataset manifest, license policy, validator, dataset card | Implemented |
| `strataocr/synthetic` | Deterministic synthetic line generator: corpus, fonts, rendering, degradations | Implemented (lines only) |
| `strataocr/recognition` | StrataRecNet, code-point tokenizer, CTC decoders, `Recognizer` inference | Implemented |
| `strataocr/training` | Config, line dataset loader, recognition trainer, local experiment tracker | Implemented |
| `strataocr/evaluation` | Recognition metrics and evaluator | Implemented |
| `strataocr/registry` | Provenance schema, safetensors artifacts, model registry, model card | Implemented |
| `strataocr/cli` | `strataocr` command; some subcommands import modules that do not exist yet | Partially implemented |
| `strataocr/detection`, `preprocessing`, `pipeline`, `inference` | Text detection, preprocessing, end-to-end OCR | Planned (empty packages) |
| `strataocr/api`, `sdk` | REST API and Python SDK | Planned (empty packages) |
| `strataocr/layout`, `tables`, `document`, `handwriting` | Layout, table, document intelligence, handwriting | Planned (empty packages) |
| `studio/` | Web UI | Planned |
| `deployment/`, `benchmarks/` | Docker and benchmark assets | Planned |

Supporting directories: `configs/` (recognition, synthetic, fonts), `datasets/` (gitignored data), `assets/fonts` (gitignored binaries), `artifacts/` (gitignored), `tests/`, `docs/`.

## Data flow: training (Implemented)
1. `strataocr fonts verify` checks font files against `configs/fonts/inventory.yaml`.
2. `strataocr synthetic generate --config ...` writes images, JSONL annotations and a manifest (with checksums) to `datasets/synthetic/<id>/`.
3. `strataocr dataset validate <manifest>` runs the license policy and validator.
4. `strataocr train --config ...` re-validates datasets (fail closed), builds the tokenizer and StrataRecNet from a seed, trains with CTC, validates periodically, writes resume state to the experiment directory, logs to JSONL and `artifacts/tracking.sqlite`, then exports a safetensors artifact with provenance and registers it as `experimental` (unless `--no-register`).
5. `strataocr evaluate` validates the dataset, refuses used splits, runs batched inference, and writes a report under the artifact's `evaluations/`.
6. `strataocr models promote|activate|rollback|card` manage lifecycle in `artifacts/registry.sqlite` (ADR-0014).

## Inference
- Implemented: line-level recognition of pre-cropped line images via `Recognizer` (`strataocr ocr line`).
- Planned: validate input, decode image or PDF safely, preprocess, detect text, crop, recognize, assemble structured result with geometry, reading order, warnings and provenance, export. `strataocr ocr image|pdf` and `batch` exist in the CLI but import `strataocr.pipeline.ocr`, which does not exist.

## Storage
- SQLite: `artifacts/registry.sqlite`, `artifacts/tracking.sqlite`; Planned application metadata database (ADR-0009).
- Filesystem: artifact directories (`model.safetensors`, `model_config.json`, `vocab.json`, `provenance.json`, `evaluations/`, `model_card.md`), experiment directories, datasets.

## Cross-cutting rules
- Unicode: NFC, code-point tokens, grapheme-aware evaluation (ADR-0004).
- Provenance and scratch definition (ADR-0003); license enforcement (ADR-0007); checkpoint trust (ADR-0012).
- Errors are `StrataError` subclasses with stable codes (`strataocr/core/errors.py`).

All decisions: `docs/decisions/README.md`.
