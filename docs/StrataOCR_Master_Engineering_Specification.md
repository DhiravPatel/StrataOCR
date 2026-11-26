# StrataOCR — Master Engineering Specification and Claude Code Plan

**Version:** 1.0 | **Status:** Foundational specification | **Product:** Open-source, self-hosted OCR and document intelligence

## Executive decision

Build StrataOCR as a real OCR research and engineering project, not a wrapper around an existing OCR engine. The primary detector and recognizer must have StrataOCR-owned architectures and weights trained from random initialization. Existing papers, algorithms, reference implementations, and pretrained systems may be studied or reproduced in a separate research track, but pretrained OCR weights must not enter the default StrataOCR inference path or be represented as scratch-trained StrataOCR models.

**Chosen scope**
- Complete document intelligence platform: OCR, layout, reading order, tables, document classification and traceable field extraction.
- Model strategy: own architectures and scratch training as the primary path; separate comparative/fine-tuning research track, clearly labeled.
- Languages: Indian languages plus English, with Unicode-first and mixed-script design.
- Compute: free-first, local-first, no mandatory paid cloud, API, hosted tracker, OCR service, or SaaS control plane.

The first milestone is a small, verified, scratch-trained text recognizer. A complete production platform comes later. Do not claim state-of-the-art accuracy or production readiness before measured release gates pass.

---

# 1. Product vision

StrataOCR lets developers and organizations process scanned images and PDFs locally or on their own servers. It returns recognized text with geometry, reading order, script/language hints, confidence information, tables, structured document regions, and machine-readable exports.

### Supported workflows
1. Single image OCR.
2. Multi-page PDF OCR.
3. Batch document processing.
4. Human correction and annotation.
5. Dataset validation and synthetic dataset generation.
6. Training, evaluation, checkpointing, and model registry.
7. REST API, Python SDK, CLI, and web Studio.
8. Self-hosted Docker deployment and offline operation.

### Non-goals for v1
- 100% accuracy guarantees.
- Foundation-scale vision-language model training.
- Mandatory LLM-based text correction.
- Hosted-only SaaS.
- Distributed training orchestration.
- Every language, handwriting style, historic script, or document type on day one.
- Using Tesseract, PaddleOCR, EasyOCR, docTR, TrOCR, cloud OCR, or another engine as the primary inference implementation.

### Engineering principles
- Correctness and reproducibility before speed.
- Own core detection and recognition models.
- Data provenance and licensing are mandatory.
- Unicode correctness is a first-class requirement.
- No fabricated metrics or unsupported comparisons.
- Bounded queues, file sizes, page counts, memory, and processing time.
- Privacy by default; no document content leaves the host.
- Fail visibly on low confidence, unsupported scripts, and malformed inputs.
- Human review and explicit correction export.
- No mandatory paid dependency.
- Single-node correctness before distributed features.

---

# 2. Language and Unicode strategy

## 2.1 Priority languages/scripts

Initial priority:
- English — Latin
- Hindi — Devanagari
- Gujarati — Gujarati
- Marathi — Devanagari
- Bengali — Bengali
- Tamil — Tamil
- Telugu — Telugu
- Kannada — Kannada
- Malayalam — Malayalam
- Punjabi — Gurmukhi

Later candidates: Odia, Assamese, Urdu, Sanskrit, Konkani, Kashmiri, Sindhi, Manipuri/Meitei, Nepali, and others as data and evaluation become available.

These are priorities, not a claim that the model already supports them. A language may only be called supported after held-out evaluation.

## 2.2 Unicode requirements
- UTF-8 throughout APIs, storage, CLI, logs, and Studio.
- Preserve combining marks, nukta, vowel signs, virama, joiners, and script-specific characters.
- Do not equate Unicode code points with user-perceived characters.
- Define NFC normalization policy while retaining raw model output when useful.
- Implement grapheme-aware evaluation for Indic scripts alongside documented code-point metrics.
- Test mixed-script lines, numerals, punctuation, and directionality.
- Distinguish `script`, `language`, `direction`, and `normalization`.
- Never substitute transliteration for recognition.

---

# 3. Model research and architecture

## 3.1 Two strictly separated tracks

**Track A — StrataOCR scratch-trained models (primary):**
- Architecture implemented in this repository.
- Parameters initialized randomly.
- Training code, datasets, preprocessing, configs, and checkpoints versioned.
- Artifact metadata records `initialization_method: random` and `pretrained_weights_used: false`.
- This is the only track eligible for “StrataOCR model trained from scratch” claims.

**Track B — research/comparison (secondary):**
- Study published papers, model cards, public reference code, and benchmark methodologies.
- Reproduce baselines or fine-tune existing models only in isolated experiments.
- Verify code, checkpoint, and dataset licenses separately.
- Never copy external weights into Track A.
- External OCR inference must not be part of the default StrataOCR pipeline.

“Training both” means building our own architecture and scratch training it while also studying/reproducing alternative approaches separately. It does not mean quietly reusing pretrained OCR weights.

## 3.2 Recommended modules

| Module | Initial design | Output |
|---|---|---|
| Image preprocessing | OpenCV-based deterministic transforms and quality checks | Normalized page/crop plus transform metadata |
| Text detection | Custom CNN backbone + multi-scale feature fusion + segmentation/geometry head | Text polygons/boxes and scores |
| Text recognition | Custom CNN or compact ViT encoder + sequence projection + CTC head | Unicode token sequence and scores |
| Recognition v2 | Optional Transformer attention decoder after CTC baseline | Improved sequence modeling |
| Layout | Custom region detector and reading-order graph | Headings, paragraphs, lists, tables, figures, headers, footers |
| Table recognition | Table/row/column/cell detection and relationship model | Structured cells, spans, coordinates |
| Document classification | Custom classifier when labeled data is sufficient | Document type and score |
| Field extraction | Schema-driven extraction with source-region references | Values linked to source boxes |

### Recognition baseline
Start with a compact custom visual encoder and CTC. CTC is easier to debug and is a good first sequence-recognition baseline. Add an attention decoder only after the training loop, tokenizer, and evaluation are reliable. Compare CER, WER, exact-line accuracy, latency, memory, and error types.

### Detection baseline
Start with one custom multi-scale text detector. Define a single geometry convention (page pixel coordinates, origin at top-left, clockwise polygon order). Implement matching, postprocessing, and visualization before tuning architecture.

### Layout and tables
Do not build these before text detection/recognition are integrated. Preserve reading order, table cell geometry, row/column relationships, merged cells, and text-to-cell associations. If a structure is ambiguous, flag it rather than inventing a table.

### Research notes required
Document CTC vs attention, CNN vs compact ViT, character vs grapheme vs subword tokenization, detection target representation, Indic script handling, synthetic-to-real domain gap, MPS/CUDA/CPU compatibility, and export/quantization. Each note must state alternatives, tradeoffs, license concerns, chosen baseline, and open risks.

---

# 4. Dataset strategy and governance

## 4.1 Dataset types
- Printed line images and transcriptions.
- Handwritten lines and transcriptions.
- Full-page images with text polygons.
- Layout-region annotations.
- Table structure and cell annotations.
- Document type labels.
- Key-value extraction annotations.
- Synthetic lines and pages.
- Legally approved, real-world held-out evaluation data.

## 4.2 Candidate public research datasets

Candidates to investigate—not automatic approvals:
- IAM Handwriting Database
- RIMES
- MJSynth/Synth90k
- IIIT-ILST
- FUNSD
- PubLayNet
- DocLayNet

For each exact dataset version, verify image and annotation licenses separately, commercial use, redistribution, derivatives, attribution, personal-data implications, and whether trained weights may be redistributed. A paper being public does not mean its dataset is unrestricted. `UNVERIFIED` datasets must be blocked from training by default.

## 4.3 Dataset manifest

Every dataset must have a versioned manifest with:
- dataset ID/name/version
- origin/source description
- exact license and license URL or evidence
- commercial-use and redistribution permissions
- consent/privacy status
- languages/scripts/tasks
- split policy
- file count and checksums
- annotation format/version
- collection date and maintainer
- notes and known limitations

Unknown license or provenance must fail closed.

## 4.4 Synthetic data generator
Build a deterministic generator for line and full-page samples:
- approved fonts with a font-license inventory
- original, public-domain, or permissively licensed text corpora
- script-aware rendering
- font family/size/weight, spacing, line-height, and alignment variation
- paper/background textures
- rotation, skew, perspective, blur, noise, compression, stains, shadows, folds, bleed-through, and illumination variation
- templates for letters, books, forms, receipts, invoices, and tables
- exact text and geometry labels
- deterministic seeds and manifests
- split isolation by text source, font, template, and rendering seed

Synthetic data is not a replacement for real-world held-out evaluation. Never use copyrighted text or fonts without rights.

## 4.5 Annotation tooling
Provide page viewer, polygon editor, transcription editor, line ordering, script/language labels, table cell editor, validation, adjudication, history, and export. User corrections must not automatically enter training data. Export requires explicit user action and provenance metadata.

---

# 5. Training and model lifecycle

Use Python + PyTorch. Support CPU, Apple MPS where operations are supported, and CUDA where available. Detect the backend, log it honestly, and provide safe fallback. No hosted training service is mandatory.

### Training system requirements
- Validated YAML/TOML configurations.
- Dataset manifest and checksum pinning.
- Reproducible seeds and recorded environment.
- Configurable optimizer, scheduler, batch size, gradient accumulation, clipping, precision, and checkpoints.
- Checkpoint resume including optimizer/scheduler state and RNG state where possible.
- NaN/Inf detection.
- Graceful interrupt and verified checkpoint recovery.
- Bounded workers/prefetch.
- `--dry-run` and `--smoke-test`.
- Small laptop-friendly configs.
- Separate train, validation, and final test sets.
- No repeated tuning against final test data.

### Model artifact provenance
Every model artifact must record:
- model family/version and architecture version
- initialization method
- whether pretrained weights were used
- dataset IDs, versions, manifest hashes
- training config hash
- source Git commit
- random seed
- framework/runtime versions
- checkpoint SHA-256
- evaluation report and model card

Checkpoint writes must be atomic. Never load untrusted pickle artifacts. Use safe serialization where possible and document remaining risk. Registry promotion must reject missing or inconsistent provenance.

### Local experiment tracking
Implement a local JSONL/SQLite experiment store first. Optional self-hosted MLflow integration may be added later, but no hosted tracking service is required. Track losses, CER/WER, learning rate, backend, memory, throughput, checkpoints, and error samples.

---

# 6. Evaluation and benchmark policy

## Recognition
- CER and WER.
- Exact line accuracy.
- Strict and normalized variants.
- Grapheme-aware metrics for Indic scripts.
- Per-language, per-script, font, resolution, and document-type breakdown.
- Confidence calibration where measured.

## Detection
- Precision, recall, F-score.
- Documented polygon/box matching and IoU thresholds.
- Per-class metrics if applicable.
- Dense/small-text breakdown.

## Layout and tables
- Region detection metrics.
- Reading-order accuracy.
- Table detection metrics.
- Row/column/cell structure accuracy.
- Merged-cell and text-to-cell association accuracy.

## End-to-end and operations
- Page-level CER/WER.
- Field extraction precision/recall/F1.
- Abstention/failure rate.
- p50/p95/p99 latency.
- Pages/second with hardware, image size, model, and batch details.
- Peak RAM/accelerator memory.
- Model artifact size.

Every benchmark report must record dataset version/license, split and manifest checksum, checkpoint checksum, preprocessing version, hardware, OS, runtime versions, batch size, normalization rules, timing methodology, exclusions, and limitations. No fabricated results or unsupported “state-of-the-art” claims.

---

# 7. Inference pipeline

1. Validate input and enforce size/page/pixel limits.
2. Decode image or safely rasterize PDF.
3. Estimate orientation, skew, blur, and quality.
4. Apply deterministic preprocessing.
5. Run custom text detector.
6. Crop text regions/lines.
7. Run custom recognizer.
8. Infer script/language hints.
9. Run layout and reading-order model.
10. Run table model when enabled.
11. Assemble structured result with provenance, warnings, and confidence.
12. Export JSON/TXT/Markdown/CSV/searchable PDF where valid.

Every stage must report structured errors and timings. A failed page must not corrupt other pages in a batch.

### Input security
- Verify MIME by content, not extension alone.
- Limit upload size, dimensions, pages, decompressed pixels, archive expansion, processing time, and queue depth.
- Reject malformed files and decompression bombs.
- Never execute embedded scripts/macros.
- Store uploads outside web root under generated IDs.
- Do not trust user-supplied paths or filenames.
- Parse untrusted documents in constrained workers.

### Confidence and abstention
Expose raw model scores. Do not call them calibrated probabilities unless calibration was measured. Provide low-confidence spans, unsupported-script warnings, and configurable review thresholds. Never hallucinate missing characters to make output look complete.

### Searchable PDF
Preserve the original page image and add an invisible text layer with verified coordinates, page rotation, and Unicode behavior. Test text selection/copy for Indic scripts. Mark output as OCR-derived and potentially imperfect.

---

# 8. Runtime architecture and repository layout

Single-node v1:
- FastAPI service.
- Separate inference worker process with bounded queue.
- Python model runtime.
- SQLite metadata store and local filesystem artifacts.
- React/TypeScript Studio.
- CLI and Python SDK.
- Training process separated from public inference API.

Suggested monorepo:

```text
strataocr/
├── README.md  LICENSE  CONTRIBUTING.md  SECURITY.md  CLAUDE.md
├── IMPLEMENTATION_STATUS.md  TASKS.md  NEXT_SESSION.md
├── REQUIREMENTS_TRACEABILITY.md  Makefile  pyproject.toml
├── docs/{architecture,research,data-governance,model-cards,dataset-cards,api,operations,security,decisions}/
├── configs/{detection,recognition,layout,table,training}/
├── datasets/{manifests,raw,processed,synthetic}/
├── models/{common,detection,recognition,layout,table,document}/
├── training/{data,augmentations,trainers,evaluators,experiments,scripts}/
├── strataocr/{core,preprocessing,detection,recognition,layout,tables,pipeline,inference,registry,api,cli,sdk}/
├── studio/{src,public,e2e}/
├── benchmarks/{manifests,scripts,reports}/
├── tests/{unit,integration,property,security,fixtures,golden}/
├── deployment/{docker,compose,examples}/
├── examples/ scripts/ tools/
```

Large datasets/checkpoints must not be committed to Git. Use manifests, checksums, and explicit import/download instructions.

### Storage entities
Workspace, User, APIKey, Document, Page, OCRJob, OCRResult, Model, ModelVersion, Dataset, DatasetVersion, Experiment, Checkpoint, EvaluationRun, Annotation, AuditEvent.

Store binary data on disk with generated IDs and checksums; SQLite stores metadata. Add migrations and transaction boundaries. PostgreSQL can be optional later, not required for first-run.

---

# 9. API, CLI, and SDK

API prefix: `/api/v1`

### Core endpoints
- `GET /health/live`
- `GET /health/ready`
- `GET /capabilities`
- `GET /models`
- `GET /models/{model_id}/versions`
- `POST /documents`
- `GET /documents/{id}`
- `DELETE /documents/{id}`
- `POST /ocr/jobs`
- `GET /ocr/jobs/{id}`
- `GET /ocr/jobs/{id}/result`
- `POST /ocr/preview` (strictly bounded)
- `GET /documents/{id}/export?format=json|txt|md|csv|pdf`

Training endpoints should be CLI-only initially. If later exposed, they must be disabled by default and admin-only.

### Result contract
A versioned Pydantic/JSON Schema must represent:
- document and page IDs
- page dimensions and rotation
- blocks and block type
- polygon geometry in original page pixel coordinates
- reading order
- lines and recognized text
- script, language, direction
- raw score and warnings
- table structures and cells
- model name/version/checkpoint checksum
- preprocessing version and request ID

Use a consistent response envelope with `data`, `meta.request_id`, `meta.api_version`, and `error`. Errors have stable codes and safe messages; never expose stack traces or server filesystem paths.

### CLI
Provide commands equivalent to:

```bash
strataocr version
strataocr doctor
strataocr models list
strataocr models inspect <version>
strataocr ocr image ./sample.png --output result.json
strataocr ocr pdf ./sample.pdf --output-dir ./results
strataocr batch ./input --output-dir ./output
strataocr serve --host 127.0.0.1 --port 8765
strataocr dataset validate ./manifest.yaml
strataocr synthetic generate --config ./configs/synthetic/smoke.yaml
strataocr train --config ./configs/recognition/smoke.yaml
strataocr evaluate --config ./configs/recognition/eval.yaml
```

Provide a typed Python SDK with client, image/PDF OCR, job submission/status/result, timeouts, idempotency, and clear exceptions. No hidden retries for non-idempotent operations.

---

# 10. StrataOCR Studio

Build a self-hosted web UI using React, TypeScript, Vite, Tailwind, and accessible components. It must use the documented API only; no direct browser filesystem/storage access.

### Navigation and screens
- Overview: worker health, processed documents, job states, active models, backend and disk status.
- OCR Workspace: upload, page thumbnails, original image, polygon overlays, recognized text, confidence, warnings, editing and export.
- Documents: search, filters, status, retention, deletion, result history.
- Batch Jobs: progress, cancellation, retries, per-page failures.
- Model Registry: model versions, provenance, checksums, metrics, cards, promote/rollback.
- Datasets: license status, counts, splits, script distribution, validation and dataset cards.
- Experiments: configs, logs, curves, checkpoints, device, sample predictions.
- Evaluation: model comparisons, per-script CER/WER, detection/layout/table reports.
- Annotation: geometry, text, reading order, table cells, history.
- Settings: users, API keys, retention, resource limits, diagnostics.

Security: no arbitrary filesystem paths or model loading from the browser; authenticate admin actions; strict CORS/CSP; safe text rendering; CSRF protection for cookie auth; audit destructive operations and model promotions.

---

# 11. Security, privacy, and operations

Threats: malicious PDFs/images, decompression bombs, memory exhaustion, path traversal, unauthorized document access, API key theft, cross-workspace leakage, unsafe checkpoint deserialization, supply-chain compromise, malicious annotation data, sensitive text in logs, and queue-based denial of service.

Controls:
- Bind localhost by default.
- Require explicit opt-in for public network binding.
- Hash API keys and show raw key once.
- Workspace scoping on every query.
- Roles: admin, operator, reviewer, read-only.
- Rate limits and bounded queues.
- Timeouts, cancellation, and quotas.
- Safe artifact loading and checksums.
- Dependency pinning and vulnerability scanning.
- Redacted structured logs; document text omitted by default.
- Configurable retention and deletion.
- No telemetry by default.
- No runtime network dependency.
- Separate training and inference privileges.

### Deployment
- Local Python installation.
- Docker Compose.
- Self-hosted Linux.
- Offline deployment.
- Multi-stage images, non-root runtime, explicit volumes, health checks, resource limits, pinned versions, no privileged container, no Docker socket mount.

### Free-first policy
No mandatory paid SaaS, cloud, model API, OCR service, storage, or tracker. Local filesystem, SQLite, PyTorch, and local tools must be sufficient for initial development. Users may still incur electricity, hardware, disk, bandwidth, or server costs. A 24 GB Apple Silicon laptop is suitable for architecture work, synthetic data, small experiments, and smoke training; it is not a promise of competitive large-scale multilingual training. Training configs must scale to larger optional hardware without making it mandatory.

---

# 12. Testing and release gates

### Unit tests
Unicode, grapheme segmentation, geometry, transforms, tokenizer round trips, CTC decoding, detection postprocessing, reading order, table relations, schemas, configs, and checkpoint metadata.

### Model tests
Forward shapes, gradient flow, tiny-dataset overfit, deterministic smoke training, save/load, resume, NaN handling, backend compatibility, and inference contract.

### Integration tests
Image OCR, multipage PDF, mixed scripts, batch, cancellation, worker crash recovery, authentication, workspace isolation, exports, dataset validation, training, and Studio journeys.

### Property/fuzz/security tests
Corrupt inputs, extreme dimensions, malformed PDFs, Unicode edge cases, long lines, invalid polygons, path traversal, oversized metadata, archive expansion, and untrusted artifacts.

### Golden test set
Legally approved fixtures across Latin, Devanagari, Gujarati, Bengali, Tamil, Telugu, Kannada, Malayalam, Gurmukhi, mixed scripts, tables, and handwriting where permitted. If fixtures cannot be redistributed, provide a checksum-verified import workflow.

### Release gates
A model is not stable until provenance, dataset rights, held-out metrics, Unicode tests, robustness, inference, model card, and artifact security pass. A product is not production-ready until installation, auth/isolation, resource limits, recovery, backup/restore, performance profiles, and security review pass.

---

# 13. Phased roadmap and exit criteria

| Phase | Deliverables | Exit criteria |
|---|---|---|
| 0. Foundation | Repo, ADRs, threat model, license policy, traceability, docs | Clean setup and checks work |
| 1. Data foundation | Manifest schema, validator, checksums, dedup, split checks | Unlicensed/unknown data fails closed |
| 2. Synthetic data | Script-aware line/page generator, geometry labels, seed reproducibility | Same seed/config yields equivalent dataset |
| 3. Recognition from scratch | Tokenizer, custom encoder, CTC, training, CER/WER, checkpoints | Tiny overfit, reload, inference and tests pass |
| 4. Detection from scratch | Custom detector, training, polygon postprocessing, metrics | Scratch training and geometry tests pass |
| 5. End-to-end image OCR | Preprocessing, detect/crop/recognize, reading order, JSON CLI | One command returns real model output |
| 6. PDF/batch | Safe rasterization, jobs, worker, persistence, exports | Multi-page and cancellation tests pass |
| 7. Indic expansion | Script datasets/recipes, mixed-script tests, per-script reports | Each claimed language has evaluation evidence |
| 8. Layout/tables | Custom region and table models, structure exports | Held-out layout/table metrics reported |
| 9. API/SDK/Studio | Authenticated API, Python SDK, web UI, annotation foundations | Critical user journeys and isolation tests pass |
| 10. Hardening | Docker, offline install, backups, security/perf review | Release candidate gates pass |
| 11. Research iteration | Handwriting, calibration, architecture comparisons, optimization | Every improvement has experiment evidence |

**Do not begin with a large dashboard.** The first verified vertical slice is a real scratch-trained recognition model with a tiny approved dataset, CTC loss, CER, checkpoint round-trip, inference, and tests.

---

# 14. Initial ADRs

Create:
1. Monorepo and package boundaries.
2. PyTorch and CPU/MPS/CUDA backend policy.
3. Model provenance and scratch-training definition.
4. Unicode normalization and grapheme evaluation.
5. Recognition baseline: custom encoder + CTC.
6. Detection baseline and geometry convention.
7. Dataset manifest and license enforcement.
8. Synthetic data architecture.
9. SQLite metadata and artifact storage.
10. API versioning.
11. Worker isolation and resource limits.
12. Checkpoint format and trust.
13. Studio API boundary.
14. Model maturity and benchmark policy.

Every ADR must include context, alternatives, decision, rationale, consequences, risks, and status.

---

# 15. Claude Code master implementation prompt

Paste the following prompt into Claude Code after placing this specification at the repository root as `StrataOCR_Master_Engineering_Specification.md`.

---

## Claude Code mission

You are the principal engineer and ML research implementation agent for StrataOCR. Build the product in this specification as a real, tested, independently developed OCR system. The primary detector and recognizer must use architectures implemented in this repository and weights trained from random initialization. Do not turn the project into a wrapper around an existing OCR engine.

### First actions
1. Inspect repository, Git status, existing code, hardware, OS, Python, PyTorch, MPS, CUDA, disk, Node, and Docker.
2. Read this entire specification.
3. Preserve existing user work; never overwrite without inspection.
4. Create/update `CLAUDE.md`, `IMPLEMENTATION_STATUS.md`, `TASKS.md`, `NEXT_SESSION.md`, `REQUIREMENTS_TRACEABILITY.md`.
5. Create architecture overview, research plan, data governance policy, threat model, and initial ADRs.
6. Map requirements to modules, tests, and evidence.
7. Record any machine-specific limitations honestly.

### Mandatory first vertical slice
Implement a real, runnable recognition training path:
1. Dataset manifest schema and fail-closed validator.
2. Tiny legal or generated dataset.
3. Unicode-aware tokenizer.
4. Custom recognition network with random initialization.
5. CTC loss and decoder.
6. Training and validation loops.
7. CER and WER evaluation.
8. Atomic checkpoint save/load and provenance metadata.
9. Inference on a sample line.
10. Tests for forward pass, gradients, tiny-dataset overfit, Unicode, checkpoint round-trip, and output schema.
11. CLI smoke-training command.
12. Documentation of architecture, training, limitations, and exact commands.

Do not stop after planning, directory creation, or mock APIs. This first vertical slice must run.

### Execution rules
- Work in small, dependency-ordered milestones.
- Build and test vertical slices.
- Use one coherent architecture and integrate all work.
- Subagents may perform bounded research/review, but you own integration.
- Never return fake successful results or placeholder metrics.
- Never claim training occurred unless a training job actually ran.
- Never claim a dataset is licensed when it is not verified.
- Never use external OCR engine inference in the default pipeline.
- Never use pretrained OCR weights in the scratch model track.
- Do not add paid APIs, cloud dependencies, telemetry, or mandatory hosted services.
- Do not log document contents by default.
- Do not build distributed features before single-node correctness.
- Record decisions and tradeoffs in ADRs.
- Ask the user only when a license, destructive operation, major scope change, or safety-critical ambiguity cannot be resolved.

### Model provenance
Every artifact must record model family/version, architecture version, initialization method, pretrained-weight flag, dataset IDs and manifest hashes, config hash, source commit, seed, framework version, checkpoint SHA-256, and evaluation report.

For scratch-trained models, require:
- `initialization_method: random`
- `pretrained_weights_used: false`

The registry must reject missing or contradictory provenance. Fine-tuned or external baseline models must be separately named and labeled.

### Mandatory project commands
Create a Makefile or task runner with equivalent commands:
```bash
make install
make format
make lint
make typecheck
make test
make test-unit
make test-integration
make test-security
make dataset-validate
make model-smoke
make train-recognition-smoke
make evaluate-recognition
make docs-check
make all-checks
```
If a command cannot run on the current machine, explain why and provide an exact alternative. Never silently skip checks.

### Session start
At every session:
1. Read `CLAUDE.md`.
2. Read implementation status, tasks, and next-session notes.
3. Inspect Git status.
4. Run relevant baseline tests.
5. Select the next dependency-ready task.

### Session end
At every session:
1. Run relevant tests and report exact commands/results.
2. Update status, tasks, traceability, and docs.
3. Record limitations and unresolved risks.
4. Update `NEXT_SESSION.md` with the next three actions.
5. Summarize changed files and evidence.
6. Do not claim production readiness prematurely.

### Definition of first successful delivery
A fresh developer can clone the repo, install free dependencies, generate/import a permitted tiny dataset, validate it, run scratch recognition training, save/reload a checkpoint, run inference, compute CER, inspect provenance, and run tests using documented commands.

Begin by inspecting the repository and environment. Then implement Phase 0 and the first vertical slice. Continue beyond planning until a real, tested milestone is complete.

---

# 16. First-run example configuration

This is an illustrative smoke config, not a production recipe:

```yaml
experiment:
  name: strataocr-recognition-smoke
  seed: 42
  output_dir: ./artifacts/experiments/recognition-smoke
model:
  family: strataocr-recognition-ctc
  architecture_version: 0.1.0
  initialization: random
  pretrained_weights: false
  input_height: 48
  max_width: 512
  encoder_channels: [32, 64, 128, 256]
  sequence_hidden_size: 256
  dropout: 0.1
tokenizer:
  type: unicode_grapheme
  vocabulary_manifest: ./configs/recognition/vocab-smoke.json
data:
  train_manifest: ./datasets/manifests/smoke-train.yaml
  validation_manifest: ./datasets/manifests/smoke-validation.yaml
  workers: 0
  batch_size: 4
  max_samples: 64
training:
  epochs: 2
  learning_rate: 0.001
  optimizer: adamw
  weight_decay: 0.0001
  gradient_clip_norm: 5.0
  checkpoint_interval_steps: 10
  device: auto
  mixed_precision: false
evaluation:
  metrics: [cer, wer, exact_line_accuracy]
  normalize_unicode: NFC
```

The vocabulary and tokenizer must be validated for the target script. A smoke run proves pipeline functionality, not useful production accuracy.

---

# 17. Final acceptance checklist

- [ ] Core detector and recognizer are implemented in-repository.
- [ ] Scratch-trained model provenance is verifiable.
- [ ] No external OCR engine is used by default.
- [ ] Dataset licenses and provenance are verified.
- [ ] Synthetic generator is deterministic and correctly labeled.
- [ ] Unicode and Indic script tests pass.
- [ ] CER/WER are reported by script/language.
- [ ] Detection/layout/table metrics use documented protocols.
- [ ] Checkpoint integrity and safe loading are tested.
- [ ] Input limits and worker isolation are enforced.
- [ ] API authentication and workspace isolation pass.
- [ ] Studio uses API only.
- [ ] Offline installation and self-hosted deployment work.
- [ ] Backup/restore is tested.
- [ ] Model and dataset cards are complete.
- [ ] Known limitations are published.
- [ ] No unsupported accuracy or performance claims are made.

**Guiding rule:** Build a real model first, prove it with reproducible experiments, then build the complete product around it. A polished interface cannot substitute for a working, independently trained OCR model.
