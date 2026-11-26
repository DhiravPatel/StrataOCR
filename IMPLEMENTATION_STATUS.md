# IMPLEMENTATION_STATUS

Last updated: 2026-11-25 (session 1). Hardware: Apple M4, 24 GB, MPS. torch 2.15.0, Python 3.13.11.

**Overall:** early research build. The first vertical slice (scratch recognizer) and the full detection →
recognition → reading order pipeline exist, are tested and were trained for real. Everything was trained
**only on synthetic data**. No accuracy on real documents has been measured, so **no language is "supported"**
and **nothing is production-ready**. No model is past `experimental`. Artifacts record `git_commit: unknown`
because the repository has no commits yet; see NEXT_SESSION.md.

## Measured evidence (all on synthetic, seed-pinned data)

| Item | Result | Source |
|---|---|---|
| Recognizer `strataocr-recognition-ctc@0.1.0+rec-smoke-en-20261125-115428` (2.32M params, random init, MPS, 2256 steps) | held-out **test** (500 lines): CER **0.0015**, GER 0.0015, WER 0.0115, exact-line **0.982**; 34.9 lines/s, batch-32 latency p50 816 ms / p95 1201 ms (measured while the detector trained on the same GPU) | `benchmarks/reports/rec-smoke-en-synthetic-test.json` |
| Same run, validation (model selection) | best CER 0.0011 @ step 2000 | provenance.json |
| Detector `strataocr-detection-seg@0.1.0+det-smoke-20261125-121651` (3.28M params, random init, MPS, 1800 steps, 1200 pages) | held-out **test** (60 pages): P **0.975** R **0.977** F **0.976** @IoU 0.5; small-text recall 0.969; per layout F 0.971–0.984; p50 145 ms/page, p95 318 ms | `benchmarks/reports/det-smoke-synthetic-test.json` |
| End-to-end (detector + English recognizer), English pages of the page **test** split (21 pages, 2368 words) | word accuracy **0.780**, E2E CER 0.131, detection recall 0.958, precision 0.969 | `benchmarks/reports/e2e-en-smoke-synthetic-test.json` |
| E2E per page | 0.88–1.00 on clean or lightly degraded pages. **0.09–0.44** on pages with page-level `downscale`/`motion_blur` (small fonts become very low resolution). Recognizer training data has no such page-level degradations: a distribution gap, see T-031 | per-page analysis in this session |
| Crop padding | tuned on the **validation** split only (vertical 0.25×h, horizontal 0): validation word accuracy 0.915 → 0.922 (0.881 with negative x-pad). The test split was not used for tuning | session log |
| Tiny-dataset overfit | 8 rendered lines memorized exactly (≈500–800 steps CPU) | `tests/model/test_recognizer_model.py::test_tiny_dataset_overfit` |
| Orientation correction (English pages rotated 0/90/180/270) | **84/84** correct on held-out page test split (24/24 on validation, where the all-4-candidates setting was chosen; the cheaper aspect-vote variant scored 18/24) | `benchmarks/reports/orientation-en-synthetic-test.json` |
| Interrupt and resume | the real run was stopped at step ~1800 (tool time limit) and resumed from `last.pt` step 1750 to completion. Also an automated test | `events.jsonl` ("resumed"), `tests/integration/test_resume.py` |
| Multi-script recognizer `0.1.0+rec-smoke-multiscript-20261125-124040` (10 languages, 30k lines, 3752 steps = 4 epochs) | held-out **test** (1500 lines): CER **0.091**, GER 0.105, WER 0.299, exact 0.443; **not converged** (val CER still falling) | `benchmarks/reports/rec-smoke-multiscript-synthetic-test.json` |

Tests: `.venv/bin/python -m pytest -q` → **205 passed, 1 warning** (90.6 s; later API additions: 52/52 API+SDK+security);
`ruff check` clean. `mypy`: 15 typing-only errors remain (T-028). Studio: `npm run typecheck` clean, `npm test` 26 passed, `npm run build` OK.

## Feature status

| Feature | Status | Path | Tests | Known limitations |
|---|---|---|---|---|
| Unicode/script utilities | done | `strataocr/core/unicode.py` | unit + property | LTR scripts only |
| Dataset manifest, fail-closed license policy, validator, cards | done | `strataocr/data/` | unit + property + CLI | evaluator leakage guard is by dataset id, not content hash |
| Font inventory (22 OFL Noto, SHA-pinned) | done | `configs/fonts/inventory.yaml`, `scripts/fetch_fonts.py` | `test_synthetic.py` | needs libraqm for Indic shaping |
| Synthetic lines (10 languages, code-mixing, 15 degradations) | done | `strataocr/synthetic/lines.py` | determinism test | small authored lexicons; syllable words may be implausible |
| Synthetic pages (paragraphs, invoice, receipt, form, table, letter, book) | done | `strataocr/synthetic/pages.py` | geometry round trip | no photos/figures/stamps/handwriting |
| StrataRecNet + CTC + greedy/beam + inference | done | `strataocr/recognition/` | model tests | python beam search is slow; recognizer stem dominates compute (T-027) |
| Recognition trainer (resume, NaN guard, interrupts, tracking, export) | done | `strataocr/training/recognition.py` | model + integration | DataLoader recreated per epoch |
| StrataDetNet (word-level seg.) + exact unshrink + metrics + trainer | done | `strataocr/detection/`, `strataocr/training/detection.py` | geometry + forward tests | detection trainer duration not cumulative across resumes yet |
| Pipeline: limits, PDF (isolated process), **orientation (0/90/180/270)**, deskew, crop, recognize, reading order, warnings | done | `strataocr/pipeline/`, `strataocr/preprocessing/` | integration + security + rotation mapping tests | orientation costs ~3 extra detections/page; LTR only; reading order is geometric (XY-cut) |
| Exports json/txt/md/csv + **searchable PDF** (image + invisible Unicode text layer); visualization | done | `pipeline/export.py`, `pipeline/searchable_pdf.py`, `pipeline/visualize.py` | `test_searchable_pdf_text_layer_round_trip` (Latin, ₹, Devanagari, Tamil, Gujarati, Gurmukhi, Malayalam extract back exactly), API PDF export test | text inserted unshaped (selection highlight approximate inside words); CSV = lines, not tables |
| Evaluation reports (recognition, detection, E2E) | done | `strataocr/evaluation/` | integration | – |
| Registry lifecycle (experimental/candidate/stable, audit, rollback, model cards) | done | `strataocr/registry/` | integration | rollback path untested |
| REST API (auth, roles, workspaces, jobs, rate limits, envelope) | done (delegated, verified by test run) | `strataocr/api/`, `docs/api/README.md` | 50 API/SDK/security tests | worker threads, not processes; cancel is cooperative; in-memory rate limits |
| Python SDK | done | `strataocr/sdk/` | `tests/integration/test_sdk.py` | – |
| CLI | done | `strataocr/cli/main.py` | integration | – |
| Backup/restore | done | `strataocr/ops/backup.py` | `test_backup_restore.py` | – |
| Docker/compose | written, **unverified** | `deployment/` | – | Docker daemon not running on dev machine; build not executed |
| Studio (React/TS/Vite/Tailwind) | done (delegated; verified: typecheck, 26 vitest tests, build, live API smoke 39 checks) | `studio/` | `studio/src/test/*` | signed-in screens not clicked through in a real browser; annotation/evaluation-comparison marked unavailable (no API) |
| Layout model (StrataLayoutNet), layout-aware reading order | done (synthetic evidence) | `strataocr/layout/`, `pipeline/reading_order.py` | `tests/unit/test_layout.py`, property tests | no footer class; synthetic only |
| Table structure (deterministic baseline), HTML/CSV export | done (baseline) | `strataocr/tables/` | `tests/unit/test_tables.py`, export tests | synthetic tables have no spans; learned model pending |
| Document classification (StrataDocNet) + evidence-only fields | done (baseline) | `strataocr/document/` | `tests/unit/test_fields.py` | template labels; rule-based fields |
| Handwriting | **not started** | – | – | blocked on licensed data |
| Indic language support | **not established** | – | – | synthetic only; needs licensed real test data (T-016) |

## Session 3 (2026-11-26): Phase 18 — performance and release hardening

**Verdict from `strataocr release check --run-tests`: NOT production ready (22/32 required gates).** It is blocked by
real-data evaluation (M5/P8), smoke models that are not stable (M6/M7), the training commit (M8: v3 was trained from
`72bbf2b-dirty`), and container build evidence (P6). Report: `benchmarks/reports/release-gates.json`.

| Item | Result (held-out synthetic unless noted) | Evidence |
|---|---|---|
| Recognizer v3 `0.1.0+rec-v3-crops-20261126-032117` (lines + crops v1 + crops v2 with more bn/mr, 12 px, heavier degradation; 11,850 steps) **now active** | test CER vs v2: crops v1 0.078→**0.045**, lines 0.047→**0.043**, crops v2 0.075→**0.050** | `benchmarks/reports/rec-v3-*.json` |
| E2E word accuracy with v3 | English pages 0.857→**0.877**; all 10 languages (layout test, 80 pages) 0.773→**0.819**, E2E CER 0.149→0.129 | `e2e-v3-en-synthetic-test.json`, `e2e-v3-layout-test.json` |
| Tables / fields with v3 | exact cell text 0.770→**0.825** (42/42 tables found); field F 0.587→**0.603** | `tables-e2e-v3-layout-test.json`, `fields-v3-layout-test.json` |
| Table structure v0.2 (delegated, T-038 data) | tables-v2 test (101 tables, 55 spans): table exact 0.950, cell structure incl. spans 0.989, span recall/precision 0.909/1.0; worst subset: no-rules tables 0.90 | `tables-structure-v2-synthetic-test.json`, ADR-0016 |
| Orientation early accept | A/B at similar load: **1.23 → 2.33 pages/s**, p50 828 → 414 ms; orientation accuracy kept at **84/84** (skipping 180° too would fail 1/84, so 180° is always checked) | `benchmark-orientation-{all4,early_accept}.json`, `orientation-early-accept-en-synthetic-test.json` |
| Full-pipeline benchmark (MPS, M4) | 1.55 pages/s, p50 593 ms, p95 1035 ms, peak RSS 2.35 GB | `benchmark-full-pipeline-v3-mps.json` |
| ONNX export | parity passed for detector, recognizer v2/v3, layout, classifier (max abs diff ≤ 3e-5; recognizer at batch 1) | `artifacts/models/*/onnx_parity.json`, `tests/model/test_onnx_export.py` |
| Supply chain | hash-pinned `requirements.lock`; pip-audit: 0 known vulns (34 deps); CycloneDX SBOM | `benchmarks/reports/security/` |
| Operations | admin `/metrics` (Prometheus), periodic retention + page-cache cap, worker hot reload on activation/rollback, render workers for page images and PDF export (T-041, delegated) | API tests (68+) |
| **Bug fixed:** page generator depended on `PYTHONHASHSEED` (set iteration) | found by regenerating pages-smoke (80/1200 pages differed); proven on HEAD (hash seeds 0 vs 3 differ); fixed + subprocess regression test | ADR-0008 amendment, `tests/unit/test_hashseed_reproducibility.py` |

Tests: `pytest -q` → **243 passed** (74.9 s); the release check run → 231 passed (unit/property/security/integration).
`ruff` clean. CI workflow written (`.github/workflows/ci.yml`) but **not yet run on GitHub**. Docker build **not
run** (daemon off); `make docker-build` now records evidence for gate P6.

## Session 2 (2026-11-25): layout, tables, document intelligence, worker isolation

All numbers are on held-out **synthetic** splits (`strata-synth-layout-smoke` test, 80 pages, 10 languages). They make
no claim about real documents.

| Item | Result | Report |
|---|---|---|
| StrataLayoutNet `strataocr-layout-seg@0.1.0+layout-smoke-20261125-145502` (scratch, MPS, 2805 steps, 10 classes) | class-aware **F 0.955** (P 0.952, R 0.958), macro F 0.963. Per class F: title 1.0, heading 1.0, header 1.0, caption 0.988, page_number 0.966, form_field 0.961, list 0.947, figure 0.935, paragraph 0.918, table 0.913 | `benchmarks/reports/layout-smoke-synthetic-test.json` |
| Reading order (pairwise word order, 1.25M pairs) | geometric XY-cut **0.9626** → layout-aware **0.9697** | `e2e-v2-geometric-order-layout-test.json`, `e2e-v2-layout-order-layout-test.json` |
| Tables, structure only (GT regions + GT words, validation 31 tables) | row/col count 1.0, text-to-cell 0.996, exact cell text 0.993 | `strataocr/tables/evaluate.py` |
| Tables, end to end (42 GT tables) | detected **42/42**, grid shape 0.952, exact cell text 0.770 (bounded by OCR word accuracy ≈ 0.77) | `benchmarks/reports/tables-e2e-layout-test.json` |
| StrataDocNet `strataocr-doc-classifier@0.1.0+doccls-smoke-20261125-151101` | **0.9875** accuracy (79/80; one article page read as book). Template classes are trivially separable; this is not evidence for real documents | `benchmarks/reports/doccls-smoke-synthetic-test.json` |
| Key-value extraction, end to end (28 pages, 275 GT pairs, exact match) | F **0.587** with layout vs 0.583 without: layout adds almost nothing because the colon rule covers most rows; key recall 0.65, so OCR errors dominate | `benchmarks/reports/fields-layout-test.json`, `fields-nolayout-test.json` |
| Layout target/postprocess round trip (no model) | F ≥ 0.98 for every class except page_number 0.83 at stride 2 (stride 4 gave form_field 0.57, so it was rejected) | `tests/unit/test_layout.py` |
| T-032 worker isolation | OCR jobs and previews run in killable child processes (hard timeout, crash → `worker_crashed` + restart, process-group kill, RLIMIT_CPU, graceful shutdown) | `strataocr/api/worker.py`, `jobs.py`; 59 API/SDK/security tests at handoff |

Also done:
- An evaluated-and-tested bug fix: polygon IoU could exceed 1 for near-degenerate polygons (found by Hypothesis, now clamped, regression example pinned).
- Searchable PDF and page-image endpoints. API exports `html` and `table_csv` (refused for merged cells).
- Studio shows block types, tables (spans, guarded CSV) and fields with source highlighting (35 UI tests).

Final checks this session:
- `.venv/bin/python -m pytest -q -p no:cacheprovider` → **223 passed, 1 warning** (68 s)
- `ruff check` → clean
- `mypy strataocr` → 18 stub-level errors
- `studio`: typecheck clean, 35 tests passed, build OK

## T-031: recognizer v2 trained on lines + page word crops (session 1, part 2)

`strataocr-recognition-ctc@0.1.0+rec-smoke-v2-crops-20261125-135619` was trained from scratch (random init, MPS,
8418 steps, 3 epochs) on 30k multi-script lines plus 59k word crops cut by the pipeline's own crop function
from degraded synthetic pages (`configs/synthetic/crops-multiscript-smoke.yaml`; the page seed differs from the
detector/E2E page test set). **It is now the active recognizer.**

| Held-out measurement (synthetic) | v1 | v2 | Report |
|---|---|---|---|
| E2E word accuracy, English pages (21 pages, 2368 words) | 0.780 (en-only recognizer) | **0.857** | `benchmarks/reports/e2e-v2-en-synthetic-test.json` |
| E2E CER, English pages | 0.131 | **0.111** | same |
| E2E word accuracy, all 60 test pages, 10 languages (8485 words) | – | **0.730** (CER 0.151) | `benchmarks/reports/e2e-v2-all-synthetic-test.json` |
| Multi-script line test CER (1500 lines) | 0.091 (multiscript v1) | **0.047** (exact 0.641) | `benchmarks/reports/rec-v2-crops-synthetic-lines-test.json` |
| Page-crop test CER (2396 crops) | – | 0.078 (en 0.020; bn 0.274 is worst, mr 0.155) | `benchmarks/reports/rec-v2-crops-synthetic-crops-test.json` |
| Worst degraded pages (word acc.) | 0.094 / 0.435 / 0.112 / 0.670 | 0.531 / 0.855 / **0.129** / 0.904 | per-page analysis |

Remaining weakness: 14 px text that is downscaled and noisy (test-000030) is still at 0.13. Bengali and Marathi
crops have the highest error. Throughput is 345 crops/s at batch 32 (p50 91 ms) on MPS.

## Multi-script v1 (synthetic test split, 1500 lines, strict NFC)

| lang | CER | GER | WER | exact | n |
|---|---|---|---|---|---|
| en | 0.013 | 0.013 | 0.072 | 0.837 | 153 |
| hi | 0.093 | 0.107 | 0.312 | 0.425 | 160 |
| mr | 0.072 | 0.082 | 0.244 | 0.479 | 140 |
| gu | 0.088 | 0.106 | 0.240 | 0.466 | 133 |
| bn | 0.120 | 0.145 | 0.372 | 0.372 | 156 |
| ta | 0.077 | 0.104 | 0.289 | 0.433 | 171 |
| te | 0.127 | 0.146 | 0.392 | 0.329 | 155 |
| kn | 0.122 | 0.146 | 0.380 | 0.351 | 131 |
| ml | 0.118 | 0.161 | 0.432 | 0.280 | 168 |
| pa | 0.088 | 0.093 | 0.258 | 0.481 | 133 |

The validation CER curve was 0.877 (step 750), 0.339, 0.164, 0.110, then 0.094 (step 3752), so the 4-epoch laptop budget
stops well before convergence. Throughput was 186 lines/s, batch-32 p50 168 ms, on an otherwise idle MPS.
**These are synthetic-data numbers. They do not establish support for any of these languages.**
