# TASKS

Status values: `done` (implemented, tests ran and passed), `partial`, `todo`, `blocked`.
Phase numbers follow the implementation prompt (P0–P18).

| ID | Phase | Description | Depends | Acceptance criteria | Status |
|---|---|---|---|---|---|
| T-001 | P0 | Repo skeleton, pyproject, Makefile, gitignore, README, CLAUDE.md | – | `make install` works; tracking files exist | done |
| T-002 | P0 | ADR-0001..0014, research notes, governance, threat model | – | Files in docs/; Proposed vs Accepted marked honestly | done |
| T-003 | P1 | Manifest schema + fail-closed license policy | T-001 | Unit tests reject UNVERIFIED/unknown/personal-data cases | done |
| T-004 | P1 | Dataset validator (checksums, corruption, Unicode, leakage, traversal) | T-003 | `tests/unit/test_dataset_validation.py` passes | done |
| T-005 | P2 | Font inventory (OFL, SHA-pinned) + fetch script | T-001 | `make fonts` verifies 22/22 | done |
| T-006 | P2 | Synthetic line generator (10 languages, mixed script, degradations) | T-004,T-005 | Same seed → byte-identical annotations; validator passes | done |
| T-007 | P2 | Synthetic page generator (7 layouts incl. letter/book, word boxes, categories/groups) | T-006 | Validator passes; geometry round-trip test | done |
| T-008 | P3 | Tokenizer, StrataRecNet, CTC, decoders | T-001 | Model tests: shapes, gradients, packing, decode | done |
| T-009 | P3 | Recognition trainer (resume, NaN guard, tracking, export) | T-008 | Tiny overfit passes; smoke run completes on MPS | done |
| T-010 | P3 | Recognition eval report + model card + registry lifecycle | T-009 | Candidate needs held-out eval; smoke never stable | done |
| T-011 | P4 | StrataDetNet, targets, postprocess, metrics, trainer | T-007 | Geometry round-trip F>0.97; smoke run completes | done |
| T-012 | P5 | Pipeline: input limits, detect, deskew, crop, recognize, reading order, schema | T-009,T-011 | Integration tests; `ocr image` emits real model output | done |
| T-013 | P6 | PDF rasterization in isolated process; exports json/txt/md/csv; batch CLI | T-012 | Multipage + malformed-PDF + page-limit tests | done |
| T-014 | P6 | Searchable PDF export (invisible text layer) | T-013 | Text selectable; Indic copy/paste verified | done (extraction verified for 7 scripts; selection geometry approximate) |
| T-015 | P7 | Multi-script recognizer smoke training + per-language report | T-006,T-009 | Per-language CER on synthetic test split | done for smoke (synthetic CER 0.013–0.127; not converged) |
| T-016 | P7 | Real held-out Indic evaluation data (licensed) | T-004 | Each claimed language has non-synthetic test evidence | blocked (needs licensed data from user) |
| T-017 | P8 | Learned layout model (regions + classes) using page categories | T-007 | Held-out layout metrics | done (synthetic F 0.955; reading order 0.963→0.970) |
| T-018 | P9 | Table structure recognition + HTML/CSV export | T-017 | Cell/row/col metrics; no invalid CSV | done (deterministic baseline; learned model = T-038) |
| T-019 | P10 | Handwriting track (adapters, writer-disjoint splits, model card) | T-016 | Measured on legitimate handwriting data | blocked (needs licensed data) |
| T-020 | P11 | Document classification + key-value extraction with provenance | T-017 | Field P/R/F; every field traceable to boxes | done (baseline F 0.587 synthetic; classifier 0.9875) |
| T-021 | P12 | Model registry API + evaluation comparison tooling | T-010 | Compare two versions on same split | partial |
| T-022 | P13 | REST API with auth, workspaces, jobs, rate limits | T-012 | API + security tests | done (worker child processes since T-032) |
| T-023 | P14 | Python SDK | T-022 | SDK tests via TestClient | done |
| T-024 | P15 | Studio (React/TS/Vite/Tailwind) wired to API | T-022 | Critical journeys work against the live API | done (API-level smoke; real-browser signed-in journey not yet automated) |
| T-025 | P16 | Users/roles management, audit review UI, CSRF for cookie auth | T-022 | Isolation tests | todo |
| T-026 | P17 | Dockerfile (non-root), compose, backup/restore, offline install | T-022 | `docker build` + restore drill | partial (backup/restore tested; `make docker-build` records evidence — not yet run: daemon off) |
| T-027 | P18 | Performance: benchmark tool, orientation cost, ONNX export parity | T-009 | Throughput report before/after | done (benchmark CLI; orientation early-accept 84/84 kept; ONNX parity for 4 models; stem redesign deferred to T-042) |
| T-028 | QA | Fix remaining mypy typing errors (15 left, OpenCV/Pillow stub issues) | – | `make typecheck` clean | todo |
| T-029 | QA | Initial git commit (requires user approval) so provenance records a commit | – | `git_commit` not `unknown` | blocked (awaiting user) |
| T-030 | P5 | Orientation (90°/180°) detection; RTL/vertical text | T-012 | Rotated-page tests | done for orientation (84/84 test); RTL/vertical todo |
| T-031 | P5/P7 | Train recognizer on word crops cut from degraded synthetic pages (page-level downscale/blur); re-measure E2E | T-012 | E2E word accuracy on degraded pages improves on the same test split | done (E2E en 0.780 → 0.857; all-language 0.730) |
| T-032 | P13 | Move OCR workers and PDF parsing into separate processes (ADR-0011) | T-022 | Native crash in a worker doesn't kill the API | done (child processes; see ADR-0011 amendment) |
| T-033 | P12 | Make detection trainer duration cumulative across resumes (recognition fixed) | – | provenance duration correct after resume | done |
| T-034 | P15 | Playwright journey test for Studio against a live API (sign in, upload, job, overlay, export) | T-024 | Runs headless in CI | todo |
| T-035 | P11 | Annotation API (save corrections, explicit export with provenance) | T-022 | Corrections never auto-enter training | todo |
| T-036 | P7 | Improve Bengali/Marathi recognition (highest crop CER) and tiny-degraded text (14 px + downscale) | T-031 | per-language crop CER < 0.10 | todo |
| T-037 | P18 | Longer training on larger hardware or more epochs (val CER was still falling) | T-031 | documented curve flattening | todo |
| T-038 | P9 | Learned table structure model (spans, unruled tables) + synthetic tables with merged cells | T-018 | beats ADR-0016 baseline on the same split | partial (span/unruled data + structure v0.2: 95% tables exact on tables-v2 test; learned model still todo) |
| T-039 | P11 | Field extraction: schema mapping (synonyms, multi-line values) — current F limited by OCR | T-020 | F improvement on same split | todo |
| T-040 | P8 | Footer class + real annotated layout eval data | T-017 | per-class F on real pages | blocked (licensed data) |
| T-041 | P13 | Move page-image/PDF-export decoding into worker processes too | T-032 | no untrusted decoding in API process | done (render pool; booby-trap test) |
| T-042 | P18 | Recognizer architecture v0.2 (cheaper stem, stride-2 first conv) with A/B benchmark | T-027 | same CER, lower latency on the same split | todo |
| T-043 | P18 | Release gate process: train release candidates from a clean commit, real-data eval, stable promotion | T-016 | `strataocr release check` exits 0 | blocked (real data) |
| T-044 | QA | Regenerate page-derived datasets with generator r2 and retrain (byte-reproducible datasets) | – | regenerated manifests reproduce across hash seeds | todo |
| T-045 | P18 | Release hardening: release gates, metrics, lockfile/audit/SBOM, CI, cache cap, hot reload, maintenance | – | tests + reports | done |
