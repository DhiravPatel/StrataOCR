# Requirements traceability

Source: `docs/StrataOCR_Master_Engineering_Specification.md` (spec §) and the implementation prompt.
Status: **met** (implemented and tested), **partial**, **not started**, **blocked**. Evidence points to tests
or artifacts that actually ran. See IMPLEMENTATION_STATUS.md for the latest measured numbers.

| Req | Requirement | Implementation | Tests | Evidence | Status |
|---|---|---|---|---|---|
| R-01 | Own detector + recognizer, random init (§3.1, Track A) | `strataocr/recognition/model.py`, `strataocr/detection/model.py` | `tests/model/test_recognizer_model.py::test_random_init_is_seeded_and_not_pretrained` | provenance.json in each artifact | met |
| R-02 | Registry rejects missing/contradictory provenance (§5) | `strataocr/registry/provenance.py`, `checkpoint.py`, `registry.py` | `test_contradictory_provenance_rejected`, `test_artifact_round_trip_and_integrity` | – | met |
| R-03 | No external OCR engine in default path (§1 non-goals) | pipeline uses only registry artifacts | `tests/integration/test_pipeline.py::test_no_model_is_unavailable_not_fabricated` | `grep` shows no tesseract/paddle/easyocr/doctr/trocr imports | met |
| R-04 | Unicode NFC, graphemes, script vs language (§2.2) | `strataocr/core/unicode.py`, ADR-0004 | `tests/unit/test_unicode.py`, property tests | – | met |
| R-05 | Dataset manifest + fail-closed license (§4.2–4.3) | `strataocr/data/{manifest,license_policy,validate}.py` | `tests/unit/test_license_policy.py`, `test_dataset_validation.py`, property `test_malformed_manifests_fail_closed` | – | met |
| R-06 | Checksums, duplicates, corruption, leakage, split checks (§4, prompt §7) | `strataocr/data/validate.py` | `test_dataset_validation.py` | – | met |
| R-07 | Dataset cards + import workflow | `strataocr/data/card.py`, `docs/data-governance/import-workflow.md` | `test_cli_validate_and_dataset_card` | – | met |
| R-08 | Deterministic synthetic generator, licensed fonts/text (§4.4) | `strataocr/synthetic/*`, `configs/fonts/inventory.yaml` | `tests/unit/test_synthetic.py::test_generation_is_deterministic` | dataset validation reports | met (lines + pages) |
| R-09 | Distortions incl. blur, perspective, stains, folds, bleed-through, illumination | `strataocr/synthetic/degrade.py` | `test_degrade_range_and_determinism`, `test_rotation_homography_maps_points` | – | met |
| R-10 | Templates: invoices, receipts, forms, tables, multi-column, books | `strataocr/synthetic/pages.py` | `tests/unit/test_detection_geometry.py` (fixture) | page previews | partial (no book/letter-specific templates) |
| R-11 | Recognizer: CNN + CTC + greedy/beam, variable width, masking (prompt §9) | `strataocr/recognition/*` | `tests/model/test_recognizer_model.py` | – | met |
| R-12 | Tiny-dataset overfit before large training | – | `test_tiny_dataset_overfit` | – | met |
| R-13 | Trainer: YAML config, resume, NaN guard, clipping, scheduler, interrupt, tracking (§5) | `strataocr/training/*` | `test_training_state_round_trip`, `test_training_resume_continues_from_checkpoint` (refusal on config change) | `artifacts/experiments/*` | partial (successful mid-run resume not yet integration-tested) |
| R-14 | CER/WER/GER/exact, strict+normalized, per language/script (§6) | `strataocr/evaluation/metrics.py` | `tests/unit/test_metrics.py`, property tests | evaluation reports | met |
| R-15 | Detector, P/R/F with IoU matching (§6) | `strataocr/detection/*`, `evaluation/detection_metrics.py` | `test_detection_geometry.py` | det evaluation report | met |
| R-16 | Benchmark reports record hardware/runtime/dataset/checkpoint/method (§6) | `evaluation/recognition_eval.py`, `detection_eval.py` | `test_evaluate_then_lifecycle` | `artifacts/models/*/evaluations/*.json` | met |
| R-17 | Evaluation never on training split | both eval modules | `test_evaluate_refuses_training_split` | – | met (id-based; see ADR-0014 risk) |
| R-18 | End-to-end image OCR with reading order + structured result (§7, §9) | `strataocr/pipeline/*` | `tests/integration/test_pipeline.py`, property reading-order test | E2E run in IMPLEMENTATION_STATUS | met (LTR only) |
| R-19 | Multi-page PDF, page isolation, cancellation, timeouts | `preprocessing/pdf.py`, `pipeline/ocr.py` | `test_multipage_pdf`, `test_page_failure_is_isolated`, `test_cancellation`, security PDF tests | – | met |
| R-20 | Exports json/txt/md/csv/html/table_csv; searchable PDF | `pipeline/export.py`, `pipeline/searchable_pdf.py` | export + searchable PDF round-trip tests | – | met |
| R-21 | Input security: sniffing, limits, bombs, traversal (§7) | `preprocessing/input.py`, `core/io.py` | `tests/security/test_inputs_and_artifacts.py`, `tests/unit/test_io.py` | – | met |
| R-22 | Safe checkpoint loading (§5, §11) | `registry/checkpoint.py` | `test_training_state_loader_refuses_pickled_code`, integrity test | – | met |
| R-23 | Model registry lifecycle: promote/rollback/no auto-promotion (§19) | `registry/registry.py` | `test_evaluate_then_lifecycle`, `test_candidate_requires_heldout_eval` | audit table | met (rollback untested) |
| R-24 | CLI commands (prompt §23) | `strataocr/cli/main.py` | `tests/integration/test_cli_lifecycle.py` | – | met for listed commands except `serve` (depends on API) |
| R-25 | Indic language support with per-language evaluation (§2.1, prompt §12) | multiscript configs | – | synthetic-only per-language report | partial; **no language is "supported"** (no real held-out data) |
| R-26 | Handwriting track (prompt §13) | – | – | – | blocked (licensed data required) |
| R-27 | Layout model + reading order (prompt §14) | `strataocr/layout/`, `pipeline/reading_order.py::assemble_blocks` | `tests/unit/test_layout.py`, property `test_assemble_blocks_assigns_every_line_once` | `benchmarks/reports/layout-smoke-synthetic-test.json` (F 0.955); reading order 0.9697 | met (synthetic only; no footer class) |
| R-28 | Tables: rows/cols/cells/spans, text-to-cell, HTML/CSV (prompt §15) | `strataocr/tables/`, `pipeline/export.py` | `tests/unit/test_tables.py`, `test_table_exports_html_and_csv_and_refuse_merged` | `tables-e2e-layout-test.json` (42/42 found, shape 0.952) | partial (deterministic baseline; spans only unit-tested) |
| R-29 | Document intelligence: classification, KV, provenance, ambiguity (prompt §16) | `strataocr/document/` | `tests/unit/test_fields.py` | `doccls-smoke-synthetic-test.json` (0.9875), `fields-layout-test.json` (F 0.587) | partial (rule-based fields; synthetic labels) |
| R-30 | REST API, auth, workspaces, rate limits, worker isolation (§9, §11) | `strataocr/api/` | `tests/integration/test_api.py`, `tests/security/test_api_security.py` | – | met (no memory limit without containers; see ADR-0011) |
| R-31 | Python SDK (prompt §22) | `strataocr/sdk/` | `tests/integration/test_sdk.py` | – | met |
| R-32 | Studio (§10) | `studio/` | `studio/src/test/*` (35) | live API smoke (39 checks) | partial (no automated browser journey yet, T-034) |
| R-33 | Docker, compose, backup/restore, offline (§11) | `deployment/`, `strataocr/ops/backup.py` | `tests/integration/test_backup_restore.py` | – | partial (Docker build unverified: daemon off) |
| R-34 | Device detection CPU/MPS/CUDA, honest logging (§5) | `core/device.py` | `test_mps_matches_cpu` | environment.json per run | met (CUDA untested: no hardware) |
| R-35 | No telemetry / no runtime network | – | – | code review: no outbound calls outside `scripts/fetch_fonts.py` | met |
| R-36 | Make targets (prompt §28) | `Makefile` | – | – | partial (studio/docker targets point at unbuilt components) |
| R-37 | Performance metrics: pages/s, p50/p95/p99, CPU/memory/accelerator, model size (prompt §18) | `strataocr/evaluation/benchmark.py`, `strataocr benchmark` | – | `benchmarks/reports/benchmark-*.json` | met (laptop numbers only) |
| R-38 | ONNX export validated against PyTorch before use (prompt §20) | `strataocr/registry/onnx_export.py` | `tests/model/test_onnx_export.py` | `onnx_parity.json` per artifact | met (optional format; not used by default pipeline) |
| R-39 | Release gates; no premature production claims (§12, prompt §31) | `strataocr/release/gates.py`, `strataocr release check` | `tests/integration/test_release_gates.py` | `benchmarks/reports/release-gates.json` (22/32) | met (mechanism); product NOT ready |
| R-40 | Dependency pinning + vulnerability scanning (§11) | `requirements.lock`, `make audit`, `make sbom` | gate P2/P3/P4 | `benchmarks/reports/security/` | met |
| R-41 | Metrics, diagnostics, retention, graceful ops (prompt §26) | `strataocr/api/metrics.py`, maintenance thread, hot reload | `test_metrics_endpoint_admin_only_prometheus`, `test_page_cache_cap_evicts_oldest`, `test_worker_hot_reloads_after_activation` | `docs/operations/production.md` | met |

