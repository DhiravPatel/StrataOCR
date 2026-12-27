# Architecture Decision Records

Each ADR has sections: Status, Context, Alternatives, Decision, Rationale, Consequences, Risks. Status values: Proposed, Accepted, Superseded. "Accepted" means the decision is in effect and, where stated, implemented; "Proposed" means no verified implementation exists.

| ADR | Title | Status |
|---|---|---|
| [0001](ADR-0001-monorepo.md) | Monorepo and package boundaries | Accepted |
| [0002](ADR-0002-compute-backends.md) | PyTorch and CPU/MPS/CUDA backend policy | Accepted |
| [0003](ADR-0003-model-provenance.md) | Model provenance and scratch-training definition | Accepted |
| [0004](ADR-0004-unicode-normalization.md) | Unicode normalization and grapheme evaluation | Accepted |
| [0005](ADR-0005-recognition-baseline.md) | Recognition baseline (StrataRecNet, CTC) | Accepted |
| [0006](ADR-0006-detection-baseline-geometry.md) | Detection baseline and geometry convention | Proposed |
| [0007](ADR-0007-dataset-manifest-license.md) | Dataset manifest and license enforcement | Accepted |
| [0008](ADR-0008-synthetic-data.md) | Synthetic data architecture | Accepted (lines, pages, crops, layout blocks) |
| [0009](ADR-0009-sqlite-artifact-storage.md) | SQLite metadata and artifact storage | Accepted (registry, tracker) |
| [0010](ADR-0010-api-versioning.md) | API versioning | Accepted (implemented in strataocr/api) |
| [0011](ADR-0011-worker-isolation-limits.md) | Worker isolation and resource limits | Accepted (T-032; see amendment) |
| [0012](ADR-0012-checkpoint-format-trust.md) | Checkpoint format and trust | Accepted |
| [0013](ADR-0013-studio-api-boundary.md) | Studio API boundary | Accepted (studio/ uses /api/v1 only) |
| [0014](ADR-0014-model-maturity-benchmarks.md) | Model maturity and benchmark policy | Accepted |
| [0015](ADR-0015-layout-model.md) | Layout model and layout-aware reading order | Accepted |
| [0016](ADR-0016-table-structure-baseline.md) | Table structure recognition baseline | Accepted (baseline) |
| [0017](ADR-0017-document-intelligence.md) | Document classification and evidence-only fields | Accepted |
| [0018](ADR-0018-release-hardening.md) | Release gates, benchmarks, ONNX parity, supply chain, operations | Accepted |
| [0019](ADR-0019-release-candidate-builds.md) | Reproducible release-candidate builds from a clean commit | Accepted |
| [0020](ADR-0020-learned-table-structure.md) | Learned table structure model (StrataTableNet) and hybrid table reader | Accepted |
| [0021](ADR-0021-users-sessions-csrf.md) | Users, browser sessions with CSRF protection, audit review | Accepted |
| [0022](ADR-0022-annotations.md) | Human annotations: revisions, four-eyes review, fail-closed dataset export | Accepted |
| [0023](ADR-0023-evaluation-comparison.md) | Comparing model versions on identical held-out data (noise-aware) | Accepted |
| [0024](ADR-0024-mfa-totp.md) | Multi-factor authentication (TOTP) for Studio users | Accepted |
| [0025](ADR-0025-bundle-signing.md) | Signed model bundles (Ed25519); servers can require trusted signatures | Accepted |
| [0026](ADR-0026-real-evaluation-wikisource.md) | Real held-out evaluation data from Wikisource validated pages (evaluation only) | Accepted |
| [0027](ADR-0027-deskew-word-centre-projection.md) | Page deskew from word-centre projection profiles, before orientation | Accepted |
| [0028](ADR-0028-profiles-crop-padding-retry.md) | Pipeline profiles, real-data crop padding, partial jobs and retry | Accepted |
| [0029](ADR-0029-word-confidence-calibration.md) | Word confidence calibration fitted on real validation pages | Accepted |
| [0030](ADR-0030-columns-reading-order.md) | Narrow-gutter columns in reading order, and newspaper/journal synthetic pages | Accepted |
| [0031](ADR-0031-layout-region-merging.md) | Merge overlapping and line-sharing text regions before reading order | Accepted |
| [0032](ADR-0032-tall-words-upright.md) | Read word boxes taller than wide upright | Accepted |
| [0033](ADR-0033-hybrid-aksara-tokenizer.md) | Hybrid aksara tokenizer for the recognizer (spec §3.3) | Model rejected; tokenizer opt-in |
| [0034](ADR-0034-undistorted-tall-training-crops.md) | Cut tall words undistorted in recognizer training data | Accepted; served (RC7) |
| [0035](ADR-0035-vertical-text.md) | Text printed sideways (vertical text) | Detectors rejected; reading opt-in, off |
| [0036](ADR-0036-pdf-text-layer.md) | Text stored in digital PDFs | Accepted |
| [0037](ADR-0037-varied-training-words.md) | Varied training words; word clean-up from context | Accepted; RC8 served |
| [0038](ADR-0038-old-print.md) | Old print in recognizer training data | Model rejected; option opt-in |
| [0039](ADR-0039-large-vocabulary.md) | Large real vocabulary and a recognizer that keeps vertical position | Model rejected as replacement; planned as second reader |
| [0040](ADR-0040-word-language-model.md) | Language model that re-ranks uncertain words | Accepted; on by default |
| [0041](ADR-0041-partner-recognizer.md) | A second recognizer reads every word | Validation gate passed; partner model not built yet |
| [0042](ADR-0042-real-training-pages.md) | Real training words from public-domain books | Accepted; real validation 0.138 → 0.101, RC10 live (0.101) |
| [0043](ADR-0043-orientation-margin.md) | A page is turned only when the turn clearly reads better | Accepted |
| [0044](ADR-0044-real-validation-decides.md) | Real validation decides release activations | Accepted |
| [0045](ADR-0045-rows-and-noise-lines.md) | Read lists row by row, drop noise lines, and finish column splits | Accepted |
| [0046](ADR-0046-mps-fixed-shapes.md) | Fixed batch shapes and a length-aware LSTM on Apple GPUs | Accepted |
| [0047](ADR-0047-word-counts.md) | Word counts from old books in the language model | Accepted |
| [0048](ADR-0048-validation-memory.md) | A training start reuses a passed validation of unchanged files | Accepted |
| [0049](ADR-0049-fairer-references.md) | Fairer references for the real evaluation set (version 0.3.0) | Accepted; both splits reviewed, no score yet |
| [0050](ADR-0050-light-text-on-dark.md) | Read light text on a dark ground (dark headers, table heads, posters) | Proposed; built, off, no official run yet |
| [0051](ADR-0051-strip-reading.md) | Read strips of neighbouring words as one more vote | Proposed; built and checked, off, no official run yet |
| [0052](ADR-0052-evaluate-variants.md) | Several variants are evaluated at once and share model results | Proposed; no official run yet |

## Process
1. Copy the section layout from an existing ADR; use the next number.
2. Open the ADR as Proposed in the same change that introduces the decision.
3. Mark Accepted when the decision is implemented and tested, or explicitly accepted as policy.
4. Do not edit an accepted ADR to reverse it; add a new ADR that supersedes it and update the status line of the old one.
