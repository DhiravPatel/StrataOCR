# IMPLEMENTATION_STATUS

Last updated: 2026-12-27 (session 43). Hardware: Apple M4, 24 GB, MPS. torch 2.15.0, Python 3.13.11.

**Overall:** research build with a complete, tested product around scratch-trained models. Models were trained only on
synthetic data until session 41; since then a recognizer is also trained on **real words from public-domain books**
(ADR-0042): served since RC10/RC11: real validation page CER 0.138 → **0.096**, real test (read once) 0.237 (RC8) → **0.166**,
word recall 0.502 → 0.703. Since session 20 they are also **evaluated on real scanned books** (Wikisource, all ten
languages, 120 books per split).
- **In the working tree, not deployed (session 43):** on real validation, page rules 1 to 10 (ADR-0045) take the RC11 models
  from 0.096 to 0.077, word counts from old books (ADR-0047) to 0.069, the RC11 partner to **0.063** (word recall 0.828),
  and `rec-v19-wide` as main reader to **0.062** (0.830). With rules 11 and 12 and cleaned word counts the RC11 models also reach
  **0.0622** (0.831); faster page reading (ADR-0046, 1.58x, same output) is merged. Merged but off or without effect until activated: a third reader with a
  second look at uncertain words (T-122, replay -0.24 points) and a better letter model for new words (T-123, -0.08 points).
  The test split has not been read for any of these. 
- **Best measured, not deployed (2026-12-27):** `rec-v20-wide` with three readers, second look and strips: real validation page CER **0.0563** (0.0439 on
  the repaired references), word recall 0.846; the RC11 models with the same rules have 0.0612 (0.0486).
  With words joined over line ends (`join_line_ends` 6.0) **0.0548** (0.0423), word recall 0.851.
  With the page rules of T-130 to T-132 as well (2026-12-29) **0.0527** (0.0404), word recall 0.854. With `rec-v22-strips` and `loose_marks` (2026-12-30) **0.0515** (0.0391), word recall 0.859. `rec-v20-wide` alone is within noise of `rec-v19-wide`.
- **Fairer references** (ADR-0049): version 0.3.0 of the real set, both splits reviewed against the scans. The release
  gate for quality uses the hardest version of the test set.
- **Light text on a dark ground** (ADR-0050, T-125): merged and off. CPU readings only: three posters 403 -> 226 errors, one Telugu page 1,418 -> 1,462,
  six generated modern pages 862 -> 1. No official run and no real modern page yet.
- **Release preparation:** `configs/release/rc12.yaml` is ready but not built. It needs a commit, because release models train from a clean one.
  Training runs now record the commit they started with (ADR-0018 amendment).
- Tests 2026-12-27 14:54, everything merged: `pytest tests/unit` **1,195 passed, 1 skipped**; `tests/integration` test_pipeline + test_sdk 34, test_api 42,
  test_compare_api + test_pagetext_eval 13 passed.
- **Real-page quality is much better but still not good enough to claim support.** Until RC10 the served pipeline had real
  test page CER **0.236** (word recall 0.502; `accurate` profile 0.231). It was the RC5 detector, **RC8 recognizer**
  (ADR-0037, varied training words) and 14-class layout model, with the ADR-0037 word clean-up and joined dandas, ADR-0027 deskew,
  ADR-0028 crop padding, the ADR-0005 am. 3 Latin prior, ADR-0030 columns, ADR-0031 region merging and ADR-0032
  upright tall words. That is down from 0.356 with RC7 (session 34), 0.369 at session 31, 0.383 at session 28,
  0.403 at session 24 and 0.427 at session 23.
- Word confidence is calibrated on real pages (ADR-0029): with RC11 as served, `calibrated_confidence` has test ECE 0.032.
  The ADR-0045 settings change the fingerprint, and calibrations now name their layout model, so it is `null` until
  `strataocr calibrate` is run again.
- Rotated pages are now handled. With the session-28 models, real pages rotated ±7.5–15° read at CER 0.36–0.38, against 0.342 unrotated
  (validation). Before ADR-0027 they read at 0.50–0.85.
- So **no language is "supported"** (the `/capabilities` status is evidence-based: all ten are experimental, alpha)
  and **nothing is production-ready**.

`strataocr release check --run-tests` reports **34/37** required gates (P1: 703 tests). The remaining blockers are
owner decisions:
- **Stable promotion** (M7, detector and recognizer).
- **Per-language quality targets** (gate P10, `configs/release/quality-targets.yaml`). Today's models would not
  meet any sensible target.

The repository has commits (`72bbf2b`…`99c0b2a`), and RC builds record clean commits.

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
| Pipeline: limits, PDF (isolated process), **orientation (0/90/180/270)**, deskew, crop, recognize, reading order, warnings | done | `strataocr/pipeline/`, `strataocr/preprocessing/` | integration + security + rotation mapping tests | orientation costs ~3 extra detections/page; LTR only; reading order is XY-cut with a topological fallback (ADR-0030) |
| Exports json/txt/md/csv + **searchable PDF** (image + invisible Unicode text layer); visualization | done | `pipeline/export.py`, `pipeline/searchable_pdf.py`, `pipeline/visualize.py` | `test_searchable_pdf_text_layer_round_trip` (Latin, ₹, Devanagari, Tamil, Gujarati, Gurmukhi, Malayalam extract back exactly), API PDF export test | text inserted unshaped (selection highlight approximate inside words); CSV = lines, not tables |
| Text stored in digital PDFs: read, checked, reported separately (`pdf_text_layer`, schema 1.5); labelled `best_txt` export; Studio tab | done (ADR-0036) | `preprocessing/pdf_text.py`, `pipeline/pdf_text_check.py` | unit + security; `benchmarks/reports/pdf-text/validation.json` (25 of 30 PDFs accepted, 100 % exact words) | measured on two producers only; no protection against forged PDFs; visual-order vowel signs are rejected, not repaired |
| Word clean-up from line and page context (dandas, split vowel signs, ornament noise) | done (ADR-0037) | `pipeline/cleanup.py` | `test_cleanup.py`; real validation −0.0086 [−0.0184, −0.0026] with the new recognizer | a lone Roman `I` in a Hindi, Bengali or Punjabi line becomes a danda |
| Evaluation reports (recognition, detection, E2E) | done | `strataocr/evaluation/` | integration | – |
| Registry lifecycle (experimental/candidate/stable, audit, rollback, model cards) | done | `strataocr/registry/` | integration | rollback path untested |
| REST API (API keys + user sessions with CSRF, roles, workspaces, jobs, rate limits, envelope, filtered audit) | done | `strataocr/api/`, `docs/api/README.md`, ADR-0021 | API/SDK/security tests incl. `tests/security/test_sessions_csrf.py` | in-memory rate limits; no MFA/SSO (T-049) |
| Python SDK | done | `strataocr/sdk/` | `tests/integration/test_sdk.py` | – |
| CLI | done | `strataocr/cli/main.py` | integration | – |
| Backup/restore | done | `strataocr/ops/backup.py` | `test_backup_restore.py` | – |
| Docker/compose, offline bundle, signed model bundles | done (gates P6, P9) | `deployment/`, `scripts/offline_bundle.py`, `scripts/deploy_smoke.py` | `tests/unit/test_container_evidence.py`, `tests/security/test_bundle_signing.py`; image smoke and deployment smoke (offline install with `--network none`, compose, signatures enforced) re-run 2026-12-09 | Linux aarch64 verified; x86_64 not verified |
| Studio (React/TS/Vite/Tailwind) | done (password or API-key sign-in, Users and Audit pages) | `studio/` | `studio/src/test/*` (58), `studio/e2e/` (7 Playwright journeys) | annotation/evaluation-comparison marked unavailable (no API, T-035); Chromium only in e2e |
| Layout model (StrataLayoutNet, 14 classes incl. footer, footnote, signature, stamp), layout-aware reading order with narrow-gutter columns (ADR-0030) and region merging (ADR-0031) | done (synthetic layout evidence; real reading-order evidence via page CER) | `strataocr/layout/`, `pipeline/reading_order.py` | `tests/unit/test_layout.py`, `test_reading_order_columns.py`, `test_region_merge.py`, property tests | trained on synthetic pages only; no real annotated layouts or newspapers to measure layout F on (T-040) |
| Table structure: rule-based + learned StrataTableNet (hybrid reader), HTML/CSV export | done (synthetic evidence) | `strataocr/tables/` | `tests/unit/test_tables.py`, `tests/model/test_table_net.py`, routing + export tests | synthetic tables only; unruled tables not improved by the learned model (T-047) |
| Document classification (StrataDocNet) + evidence-only fields | done (baseline) | `strataocr/document/` | `tests/unit/test_fields.py` | template labels; rule-based fields |
| Handwriting | **not started** | – | – | blocked on licensed data |
| Indic language support | **not established** (all ten experimental) | `/capabilities` | `benchmarks/reports/real/` | evaluated on real Wikisource books (evaluation-only, ADR-0026): test page CER 0.109 (kn) to 0.347 (ta), en 0.458 from a few very bad pages; no owner quality targets (P10); trained on synthetic data only |

## Session 40 (2026-12-19): large real vocabulary and a wider recognizer, word language model (T-104, T-105)

| Item | Result | Evidence |
|---|---|---|
| **Word lists** (`strataocr/synthetic/lexicon/words/`, `text: v4`) | 25,000 real words per language from CC0-1.0 text (Common Voice, Wikidata). They raise the share of real validation words covered from 12–59 % to 29–90 %. `v2`/`v3` draws unchanged | `tests/unit/test_words.py`, `scripts/build_word_lexicon.py`, source README |
| **Recognizer option `height_features: concat`** (architecture 0.3.0) | Feature rows kept apart instead of averaged; default unchanged, RC8 loads as before | `tests/model/test_recognizer_model.py` |
| **Partner trained with old print** (`rec-v16-partner`, T-107) | **Accepted:** 0.1405 → **0.1381**, −0.0024 [−0.0038, −0.0010], word recall 0.670; Gujarati and Hindi better, none significantly worse. Not served: needs the RC9 build | ADR-0041, `benchmarks/reports/real/comparisons/partner16-vs-partner15-validation.json` |
| **Two recognizers read together** (`strataocr-recognition-partner`, T-106) | Real validation page CER 0.1554 → **0.1405**, −0.0148 [−0.0179, −0.0118]; word recall 0.627 → 0.666; eight languages better, two within noise. Not served: needs the RC9 build | ADR-0041, `benchmarks/reports/real/comparisons/rc8-lm-partner-vs-rc8-lm-validation.json` |
| **Word language model** (`lm_weight`, on by default) | Real validation page CER 0.1765 → **0.1554**, −0.0211 [−0.0235, −0.0187]; word recall 0.549 → 0.627; all ten languages better. Test split not read | ADR-0040, `benchmarks/reports/real/comparisons/rc8-lm-validation.json`, `tests/unit/test_language_model.py` |
| Experiment `rec-v15-vocab` (5.2 million parameters, 73,662 steps) | **Rejected as replacement:** real validation page CER +0.0019 [−0.0082, +0.0186]; five languages better, Gujarati, Hindi and English worse. Both recognizers plus the language model reach 0.1395 in an experiment on saved readings (T-106) | ADR-0039, `benchmarks/reports/real/comparisons/v15-vocab-validation.json` |

## Session 39 (2026-12-19): old-print recognizer trained and rejected (T-103)

| Item | Result | Evidence |
|---|---|---|
| `rec-v14-text4` (RC8 recipe, text4 crops, vocabulary v2, 73,779 steps) | **Rejected.** Real validation page CER 0.1765 → 0.1772, +0.0007 [−0.0022, +0.0036]. Telugu better (−0.0149); Gujarati (+0.0102) and Bengali (+0.0090) worse. RC8 stays served; test split not read | ADR-0038, `benchmarks/reports/real/comparisons/v14-text4-validation.json` |
| Line dataset regenerated | Train and validation splits byte-identical to the ones RC8 was trained on | split SHA-256 in RC8 provenance |
| Disk | All generated datasets deleted after the run (3.9 GB freed), at the owner's request | – |

Tests: no product code changed. `make test-unit` at the session start → **510 passed, 2 skipped** (both need
`strata-synth-layout-r2`, which is not on this machine); docs check OK.

## Session 38 (2026-12-09): deployment from the session-37 commit; old print in training data (T-103, in progress)

| Item | Result | Evidence |
|---|---|---|
| Container image, signed bundles, deployment smoke from commit `e7c592a` (joined dandas, calibration `3b1198c88483b759`) | Built from a clean clone: image `sha256:32824b9442f0…` (smoke passed, runs as `strata`); model bundle signed and verified (5 models, 79 files); offline bundle `source_commit` `e7c592a`, `source_dirty` false; compose OCR job succeeded (22 lines), read-only root and artifacts | `benchmarks/reports/{docker-build,deploy-smoke}.json`, `artifacts/logs/run-deploy-s38{,b}.log` |
| Error analysis of RC8 for old print (real validation) | Telugu `ఁ` 0 of 187 read (10 books); Malayalam `ൎ` 0 of 64 and old `ു` endings dropped 186 times; Hindi old `अ` (shaped like `ग्र`): 38 % of `अ`/`आ`/`औ` right, 6 of 12 books; Gujarati two-piece `ો`: `ો`→`ા` 232 times, 7–8 of 12 books; English `ſ` not in vocabulary v1 | ADR-0038 |
| **`old_print` option** (pages and crops configs, `strataocr/synthetic/oldprint.py`) | Old spellings in the label (Telugu `ఁ`, Malayalam `ൎ` and `ു`/`ു്` endings); old letter forms in the drawing only (Hindi `अ` as `ग्र`, Gujarati `ો` as `ેા`). Own RNG stream: other pages byte-identical; unset leaves earlier datasets unchanged | `tests/unit/test_oldprint.py` (10 tests) |
| Experiment `rec-v14-text4` | RC8 recipe on eight `text4` crop datasets (`old_print: 0.3`, `long_s: 0.04`, same seeds) with vocabulary v2. **Not run yet**: data generation stopped when the disk filled (4 of 8 datasets), and the text4 data was then deleted to free space. Rerun with `artifacts/logs/run-rec-text4.sh`; it will be judged on real validation against the served pipeline (page CER 0.1765) | `configs/recognition/v14-text4.yaml`, `artifacts/logs/rec-v14-text4.log` |

Tests: `make test-unit` → **512 passed** (baseline 502); ruff clean on the changed files; `make docs-check` OK.

## Session 37 (2026-12-09): RC8 recognizer served, test split read once, deployment refreshed (T-101)

| Item | Result | Evidence |
|---|---|---|
| **RC8 recognizer** `0.1.0+rc8-recognizer-20261209-043314`, **active** (candidate) | Clean commit `c9aff73`; weights identical to the experiment `rec-v13-text3` (SHA-256 `4bd1c92b947b…`), real validation CER identical (0.177408). Build verdict: real validation −0.1213 [−0.1331, −0.1106], activated | `artifacts/rc/rc8-c9aff733/report.md` |
| **Real test split, read once** | Served page CER 0.3560 → **0.2369**, −0.1191 [−0.1368, −0.1008]; word recall 0.290 → 0.502; **all ten languages better**. Model's own gain (RC7 with clean-up → RC8): 0.3527 → 0.2369, −0.1157 [−0.1338, −0.0977] | `comparisons/rc8-served-{validation,test}.json`, `comparisons/rc8-recognizer-test.json`, ADR-0037 amendment |
| Test CER per language | kn 0.109, mr 0.113, bn 0.159, pa 0.160, gu 0.197, hi 0.215, te 0.250, ml 0.293, ta 0.347, en 0.458 (en and ta: a few very bad pages, wide intervals) | `strata-real-wikisource-0.2.0-test.json` |
| Calibration refit | Report `7d5c3b35090efceb`; test ECE 0.358 → **0.042** | ADR-0029 amendment 2026-12-09 (RC8) |
| **Joined dandas** (T-102, `attach_dandas`, on by default) | From an error count of RC8 on real validation (ADR-0037 amendment): Hindi and Bengali books print a space before the danda. Validation −0.0009 [−0.0015, −0.0005]; **test (read once) 0.2369 → 0.2365**, −0.0005 [−0.0008, −0.0002]; hi and bn better, others unchanged. Gurmukhi left out (Punjabi recall fell) | `tests/unit/test_cleanup.py`, `comparisons/attach-dandas2-validation.json`, `attach-dandas-served-{validation,test}.json` |
| Calibration refit for joined dandas | Report `3b1198c88483b759`; test ECE 0.356 → **0.039** | ADR-0029 amendment |
| Profiles (validation / test page CER), with joined dandas | fast 0.180 / 0.238, balanced 0.176 / 0.236, accurate 0.172 / 0.231 (RC8 before the rule: 0.181 / 0.238, 0.177 / 0.237, 0.173 / 0.232) | `benchmarks/reports/real/profiles/*-s37b-*.json`, `*-s37-*.json`, `docs/api/README.md` |
| Error analysis of RC8 (validation) | Old spellings never in training (Telugu `ఁ`, Malayalam `ൎ`, English `ſ`); faint thin marks in old Gujarati type (`ે`/`ો` read 60–63 %); split or joined words rare. Becomes T-103 | ADR-0037 amendment |
| Crop padding with RC8 (exploration, **not adopted**) | Real validation page CER 0.15 (served) 0.177, 0.20 0.191, 0.25 0.206 | `comparisons/rc8-pad{20,25}-validation.json` |
| Container image (gate P6) | Rebuilt from `c9aff73`'s code; image smoke passed. colima stopped afterwards | `benchmarks/reports/docker-build.json`, `artifacts/logs/docker-build-s37.log` |
| **Deployment smoke, signatures required** (gate P9) | Signed model bundle (RC8 + its calibration) and Linux aarch64 offline bundle from a clean clone of `c9aff73` (`source_dirty: false`). Offline install with `--network none` 31 s + OCR; compose served an OCR job (22 lines), read-only, uid 10001 | `benchmarks/reports/deploy-smoke.json`, `artifacts/logs/run-deploy-s37.log` |
| Detector input size (exploration, **not adopted**) | Real validation page CER with `max_side` 1024 / 1152 / **1280 (served)** / 1536: 0.190 / 0.189 / **0.177** / 0.192. 1536 is significantly worse (+0.0150 [+0.0025, +0.0387]). The detector was trained at 1280, so the spec's 1536 default does not apply to it. Most real pages are 960 px wide because that is the native scan size: sharper copies do not exist | `comparisons/maxside-{1024,1152,1536}-validation.json` |

Tests (session 37):
- `make test-unit` → **502 passed** (baseline 493); ruff and mypy clean.
- `strataocr release check --run-tests` → P1 pass (**703 tests**), M5 and P8 pass for RC8, P6 and P9 pass with 2026-12-09
  evidence, **34/37**; only M7 ×2 and P10 fail among required gates (owner decisions) (`artifacts/logs/release-check-s37.log`).

## Session 34 (2026-12-08): RC7 recognizer served, deployment refreshed with signed bundles (T-099)

| Item | Result | Evidence |
|---|---|---|
| **RC7 recognizer** `0.1.0+rc7-recognizer-20261208-063357`, **active** (candidate) | Clean commit `e0310a8`, byte-identical to the experiment. Real **test** page CER 0.369482 → **0.356035**, −0.0134 [−0.0169, −0.0101]; word recall 0.257 → 0.290; 6 languages better, none worse | `artifacts/rc/rc7-e0310a8a/report.md`, `comparisons/rc7-recognizer-{validation,test}.json` |
| Calibration refit | Report `ae15189083dcb490`; test ECE 0.464 → 0.037 | ADR-0029 amendment 2026-12-08 |
| Calibration refit for the word clean-up (session 36) | Report `367559043bc91057`; validation ECE 0.456 → 0.043 (test not read) | ADR-0029 amendment 2026-12-09 |
| Profiles with RC7 (validation / test page CER) | fast 0.304 / 0.357, balanced 0.302 / 0.356, accurate 0.299 / 0.350 | `benchmarks/reports/real/profiles/*-s34-*.json` |
| Container image (gate P6) | Rebuilt from `e0310a8`'s code; image smoke passed. colima stopped afterwards | `benchmarks/reports/docker-build.json` |
| **Deployment smoke, signatures required** (gate P9) | Linux aarch64 offline bundle from a clean clone (`source_dirty: false`). Install with `--network none` 40 s + OCR; compose healthy in 6 s, OCR job succeeded, read-only, uid 10001. Project test key `9e4c6dcc…`. x86_64 not verified | `benchmarks/reports/deploy-smoke.json`, `artifacts/logs/run-deploy-s34.log` |
| Line grouping (exploration, **not adopted**) | Six sturdier variants of `group_lines`: best change in real validation page CER −0.0004 [−0.0014, +0.0003], within noise | not committed |
| `.dockerignore` | Also excludes `dist` (test signing key) and `datasets/real`. Neither was copied into the image before | `.dockerignore` |

Tests (session 34):
- `strataocr release check --run-tests` → P1 pass (**599 tests**), P6 and P9 pass with 2026-12-08 evidence, **34/37**; only M7 ×2 and P10 fail among required gates (owner decisions) (`artifacts/logs/release-check-s34.log`).

## Session 33 (2026-12-08): undistorted tall training crops, sideways text (T-099, T-097, ADR-0034, ADR-0035)

Nothing served changed: same models, same default settings.

| Item | Result | Evidence |
|---|---|---|
| **Recognizer `0.1.0+rec-v10-upright-20261207-163908`** (RC6 recipe, tall training crops undistorted), **waits for the RC7 build** | Real validation page CER 0.316019 → **0.301868**, −0.0141 [−0.0172, −0.0107]; word recall 0.300 → 0.332; 8 languages better, bn and ml within noise, none worse. One training run. Test not read | ADR-0034, `benchmarks/reports/real/comparisons/v10-upright-validation.json` |
| RC builds reuse earlier crop datasets again | `upright_tall_words` no longer changes their config hash while off | `tests/unit/test_dataset_config_hash.py` |
| Sideways text reading, opt-in (`vertical_min_aspect`, schema 1.4 `Line.rotation`) | With the served RC5 detector 26 % of sideways words on synthetic pages are read (almost none when off); real validation +0.0003, so off by default | ADR-0035, `benchmarks/reports/vertical/` |
| Detectors `det-v5-vertical` and `det-v5b-vertical`, both **rejected** | v5b reads 50 % of sideways words, but real validation page CER +0.0068 [+0.0019, +0.0115], pa +0.042. v5: no better on sideways words, pa +0.025 | ADR-0035 |
| Orientation check | Served models 159/160, with v10-upright 159/160 (40 synthetic pages × 4 rotations) | `scripts/orientation_eval.py` |

Tests (session 33):
- `make test-unit` → **405 passed** (baseline 392); `make test-model` → **20 passed**; ruff, mypy and Studio typecheck
  clean.
- `strataocr release check --run-tests` → P1 pass (**599 tests**), **34/37**; only M7 ×2 and P10 fail among required gates (owner decisions) (`artifacts/logs/release-check-s33.log`).

## Session 32 (2026-12-07): hybrid aksara tokenizer built, trained and rejected (T-098, ADR-0033)

| Item | Result | Evidence |
|---|---|---|
| Hybrid tokenizer (spec v2 §3.3) | 587 aksara tokens + code-point fallback (1,531 tokens); exact round trip; opt-in, nothing served changes | `tests/unit/test_hybrid_tokenizer.py` |
| Model `0.1.0+rec-v9-aksara-20261207-132028` (RC6 recipe, only the tokenizer changed), **rejected** | Real validation page CER 0.3160 → **0.5045**, +0.1885 [+0.1669, +0.2133]; all ten languages worse. Test not read | `comparisons/v9-aksara-validation.json` |
| Cause | Words whose aksaras all have tokens: CER 0.030 → 0.013. Words with an aksara that has none: 0.311 → 0.455 (synthetic crops) | `benchmarks/reports/aksara-coverage-v9-validation.json` |

Tests (session 32):
- `make test-unit` → **392 passed** (baseline 386); `make test-model` → **20 passed**; ruff and mypy clean; `strataocr release check --run-tests` → P1 pass (**585 tests**), **34/37**; only M7 ×2 and P10 fail among required gates (owner decisions) (`artifacts/logs/release-check-s32.log`).

## Session 31 (2026-12-07): tall words read upright, calibration refit, T-085 closed (T-096, ADR-0032)

| Item | Result | Evidence |
|---|---|---|
| Diagnosis (real **validation**) | `crop_word` stretched word boxes taller than wide sideways into a wide image (first described as "turned 90°", corrected in ADR-0034): 9.4 % of real words (Hindi 20 %, Punjabi 15 %). Training crops are cut the same way | ADR-0032 |
| **`tall_words = "upright"`** (T-096), default | Real validation page CER 0.317438 → **0.316019**, −0.0014 [−0.0020, −0.0009], word recall +0.0041. **Test** (read once): 0.370736 → **0.369482**, −0.0013 [−0.0018, −0.0007], 6 languages better, none worse. No extra cost (cut upright at once) | `comparisons/tall-words-{validation,test}.json` |
| Calibration refit (ADR-0029 rule) | Report `d2da79b7e0521f18`; test ECE 0.483 → 0.032; every word of a served page calibrated | `benchmarks/reports/real/calibration/` |
| `CropsConfig.upright_tall_words` | Training crops can match serving; default off, so earlier datasets are byte-identical | `tests/unit/test_crops_and_concat.py` |
| Vertical text (REQ-OCR-010) | Not supported: the detector splits vertical phrases into letter-sized boxes on a rendered test page. Recorded as T-097 | ADR-0032 |
| T-085 closed | The served layout model has all 14 classes, with held-out F 0.84–0.98 for the new ones | TASKS |

Tests (session 31):
- `make test-unit` → **386 passed** (baseline 377); ruff clean; mypy clean on `strataocr/pipeline`.
- Profiles re-measured (real validation / test page CER): fast 0.319 / 0.370, balanced 0.316 / 0.369, accurate 0.311 / 0.364 (`benchmarks/reports/real/profiles/*-s31-*.json`; `docs/api/README.md`).
- `strataocr release check --run-tests` → P1 pass (**579 tests**), **34/37**; only M7 ×2 and P10 fail (owner decisions) (`artifacts/logs/release-check-s31.log`).

## Session 30 (2026-12-07): layout region merging, 14-class layout model activated (T-095, T-092, ADR-0031)

| Item | Result | Evidence |
|---|---|---|
| Diagnosis (real **validation**) | The layout-v3-mix model's real-book loss (session 29) came from (1) boxes of differently labelled regions overlapping over the same lines (paragraph/list alternating) and (2) centred lines split down the middle into a left and a right region. Overlapping boxes occur on 198/220 pages even with the old model | ADR-0031 |
| **Region merging** (T-095), default on | Overlap ≥ 0.5 of the smaller box, types `text`, plus regions sharing a line (≥ 0.25 of the line in each) after the gutter split. Real validation page CER 0.318123 → **0.316239**, −0.0019 [−0.0037, −0.0005], no language worse | `comparisons/region-merge-validation.json` |
| **Layout model `0.1.0+layout-v3-mix-20261206-170514` activated** (T-092) | With merging in both: real validation +0.0012 [−0.0020, +0.0047] vs the old model, no language worse; layout F r2 0.960 → 0.953 (margin), v2 0.848 → 0.911, v3 test 0.290 → 0.616; synthetic newspaper order within articles 0.881 → 0.889 | `comparisons/layout-v3-mix-merge-validation.json`, `benchmarks/reports/columns/*merge*` |
| **Served pipeline, real test** (read once) | Page CER **0.382704 → 0.370736**, −0.0120 [−0.0225, −0.0036]; en, te better, no language worse. Validation 0.318737 → 0.317438 (within noise) | `comparisons/served-s30-vs-20261204-{validation,test}.json` |
| `pipeline_config_with` | `null` accepted for every optional setting (an on-by-default stage can be switched off per run) | `tests/unit/test_region_merge.py` |
| Owner's pages | Chemistry journal: clean title/author/columns/heading/structures order. Malayalam broadsheet: lead headline now a heading; many article bodies still without a region | qualitative |

Tests (session 30):
- `make test-unit` → **377 passed** (baseline 367); ruff clean; mypy clean on changed modules.
- Profiles re-measured (real validation / test page CER): fast 0.321 / 0.372, balanced 0.317 / 0.371, accurate
  0.312 / 0.365 (`benchmarks/reports/real/profiles/*-s30-*.json`; `docs/api/README.md`).
- `strataocr release check --run-tests` → P1 pass (**569 tests**), **34/37**; only M7 ×2 and P10 fail (owner decisions). New layout model: M1–M4, M6, M9 pass; M10 ONNX parity pass after `strataocr models export-onnx` (max abs diff 4e-5); M5 (no real layout eval), M7 (experimental) and M8 (trained from a dirty tree) are advisory fails (`artifacts/logs/release-check-s30.log`).

## Session 29 (2026-12-06/07): multi-column reading order, newspaper/journal pages, calibration fix (T-092…T-094, ADR-0030)

| Item | Result | Evidence |
|---|---|---|
| **Narrow-gutter columns** (T-093): gutter split, column order inside paragraph regions, column gap 0.5, topological fallback; all on by default, switchable with `--set` | Real validation page CER 0.318742 → 0.318123, −0.0006 [−0.0016, +0.0003], no language worse. Synthetic validation reading order: journal 0.677 → 0.752, newspaper within articles 0.836 → 0.890. The owner's chemistry journal page now reads column by column | `comparisons/columns-validation.json`, `benchmarks/reports/columns/` |
| **Calibration fix** (T-094) | `layout_min_area` (session 28) changed the config fingerprint, so `calibrated_confidence` was silently empty since session 28. Layout and reading-order settings are now ignored by the fingerprint, and a test makes every setting choose a side | `tests/unit/test_calibration.py` |
| **Newspaper and journal generator** (T-092) | Layouts `newspaper`, `journal` (outside the default mix; layout-v2 and layout-r2 regenerate byte-identical); dataset strata-synth-layout-v3 2000/120/160 pages, validation passed | `tests/unit/test_newspaper_journal_synthetic.py` |
| **Layout model `layout-v3-mix`** (T-092) | Layout F: layout-v3 **test** 0.290 → 0.616; layout-v2 validation 0.848 → 0.911; layout-r2 validation 0.960 → 0.953 (in margin). Real validation CER +0.0032 [−0.0007, +0.0080], en/pa/te worse; synthetic newspaper order within articles 0.890 → 0.846. **Registered experimental, not activated** | `benchmarks/reports/layout-v3-mix/`, `comparisons/layout-v3-mix-validation.json` |
| `--layout` on `ocr image`, `ocr pdf`, `batch` | A layout model other than the active one per run (results record it) | `tests/unit/test_reading_order_columns.py` |
| E2E evaluator speed-up | Box prefilter before polygon IoU; identical metrics | ADR-0030 |

Tests (session 29):
- `make test-unit` → **367 passed**; `ruff check strataocr tests scripts` clean.
- `strataocr release check --run-tests` → P1 pass (**559 tests**), **34/37**; only M7 ×2 and P10 fail, all owner decisions (`artifacts/logs/release-check-s29.log`).

## Session 28 (2026-12-06): deployment proven on the current commit, layout speckle fix (T-091)

| Item | Result | Evidence |
|---|---|---|
| Bundles from clean `09df916` | Model bundle (verified, includes the calibration file) and Linux aarch64 offline bundle (`source_dirty: false`) | `artifacts/logs/bundles-s28.log` |
| Container image (`make docker-build`, colima, quiet host) | Built from the clean tree; image smoke passed: non-root uid 10001, read-only root filesystem, torch 2.15.0+cpu, no build tools (gate P6) | `benchmarks/reports/docker-build.json` |
| **Deployment smoke** (`scripts/deploy_smoke.py`) | Offline install with `--network none` and a real OCR job; compose with read-only models served an OCR job (22 lines). **Passed** (gate P9 evidence refreshed for 09df916). colima stopped afterwards | `benchmarks/reports/deploy-smoke.json` |
| Layout `list` diagnosis (validation) | The mix model's low list F on layout-r2 came from 1–3 px speckle regions along receipt price columns, not missed lists | ADR-0015 am. 2026-12-06 |
| **`MIN_AREA_PX` 2 → 8** (T-091) | Active model validation F: layout-r2 0.954 → 0.960, layout-v2 0.819 → 0.848; page_number recall unchanged; real validation page CER identical. The mix model is now within margin on layout-r2 but real reading order is still +0.0037 [0.000, +0.0085]: not activated | `comparisons/layout-minarea8-validation.json`, `tests/unit/test_layout.py` |

Tests (session 28):
- `strataocr release check --run-tests` → P1 pass (**536 tests**), P6 and P9 pass with 2026-12-06 evidence,
  **34/37**. Only M7 ×2 and P10 fail, all owner decisions.
- `make test-unit` 344 passed; ruff clean; docs-check OK.
- P9 ran without enforced bundle signatures (ADR-0025): see NEXT_SESSION.

## Session 27 (2026-12-05/06): bundles after commit, 14-class layout second run, typography experiment (T-085, T-089)

| Item | Result | Evidence |
|---|---|---|
| Bundles from clean `26ea606` | Model bundle (5 models, verified; includes the recognizer's calibration file) and Linux aarch64 offline bundle (`source_dirty: false`). The container deploy smoke test was not re-run (host load ~190; P9 evidence still current: deployment files unchanged) | `dist/`, `artifacts/logs/bundles-s27.log` |
| Layout 14 classes, second run (`v2-mix`: + layout-r2 data, signature relabelling, `extra_train` support) | layout-r2 **validation** F 0.930 vs active 0.954; `list` collapses (0.378 vs 0.933); real reading order +0.0037 [0.000, +0.0085]. **Not activated**; served model keeps 10 classes | ADR-0015 am. 2026-12-05, `benchmarks/reports/layout-v2-mix/` |
| inventory-v4 (17 OFL book/text faces, pinned google/fonts `4662aa0`, licenses read from name tables; Gidugu excluded), `long_s` page option, vocabulary v2 (+ ſ), crops-v6 | Earlier datasets byte-identical (21 sample pages); 70/70 font pins verified | ADR-0008 am. 2026-12-05, `tests/unit/test_orthography_synthetic.py` |
| **rec-v8-type** (v5-book recipe, crops-v4 → crops-v6, vocab v2) | Real validation +0.0004 [−0.003, +0.004]; bn better, en −0.011 (p 0.056), kn and gu worse. **Rejected**. Three synthetic experiments (v6, v7, v8) leave real validation at ~0.319: real licensed training text is the next lever (T-090, owner) | `comparisons/rec-v8-type-validation.json` |

Tests (session 27):
- `strataocr release check --run-tests` → P1 pass (**535 tests**), **34/37**. Only M7 ×2 and P10 fail, all owner
  decisions.
- `ruff check strataocr tests scripts` clean; docs-check OK.

## Session 26 (2026-12-04/05): recognizer experiments, layout classes, Latin prior, text dedup, calibration (T-084…T-088)

Decisions were made on the real **validation** split. The test split was used once per change.

| Item | Result | Evidence |
|---|---|---|
| Error profile (RC6, padding 0.15, validation) | ml/te/ta still drop vowel signs and stacked conjuncts (ന്നു→ന, ങ്ങ→ങ, ము→మ); en has stray Gujarati letters (a→ટ) and a long s (ſ, 0.6% of en characters) that vocabulary v1 cannot output | scratch error profile, ADR-0008 am. 2026-12-04 |
| **rec-v6-pad** (crops-v5 = crops-v4 cut at padding 0.15) | Real validation +0.005 [−0.001, +0.014]; ta, kn worse. **Rejected** | `comparisons/rec-v6-pad-validation.json` |
| **rec-v7-h64** (v6 + input height 64) | +0.005 [−0.002, +0.015]; ta, kn, gu worse; v6 = v7. **Rejected**: geometry and resolution are not the bottleneck; the typography/orthography gap is | `comparisons/rec-v7-h64-validation.json` |
| **Latin page prior** (T-086, ADR-0005 am. 3) | `page_latin_min_share` 0.97 (default). Validation en −0.003 [−0.005, −0.002], overall −0.0003. Test within noise (0.3830 → 0.3827) | `comparisons/latin-prior-*.json` |
| **Layout classes footer/footnote/signature/stamp** (T-085) | Generator option `layout_classes: v2` (own RNG stream; 21 sample pages of 7 existing configs byte-identical), dataset `strata-synth-layout-v2`, 14-class training, HTML tags, Studio styles, annotation category. First model (layout-v2): new classes F 0.87–1.0, but layout-r2 test 0.922 vs active 0.955 and real reading order +0.005, so **not activated**. Second run (`configs/layout/v2-mix.yaml`: + layout-r2 data, signature relabelling) is training (unregistered); its validation-split and real reading-order checks run when it finishes | ADR-0015 am. 2026-12-05, ADR-0008 am. 2026-12-04, `benchmarks/reports/layout-v2/` |
| `evaluate-pages --layout` | Real reading-order check of a candidate layout model; never written to model evaluations | `tests/integration/test_pagetext_eval.py` |
| **Near-duplicate text** (T-087, ADR-0007 am.) | MinHash char-5-grams, LSH 16×4, exact Jaccard ≥ 0.8, texts ≥ 40 chars, hash-seed independent. Real set: 1,872 lines, 0 cross-split pairs | `tests/unit/test_dedup.py` |
| **Word confidence calibration** (T-088, ADR-0029) | `strataocr calibrate`: Platt scaling on logit(raw score), fitted on validation, checked once on test, only for the exact detector + recognizer + settings, else `null`; schema 1.3; install guard. Report `9175285e188671a8`: validation ECE 0.465 → 0.034, **test 0.481 → 0.033**, Brier 0.406 → 0.149. The first fit diverged (scores pile up near 1.0) and was removed before any result used it | `tests/unit/test_calibration.py`, `benchmarks/reports/real/calibration/` |

Tests (session 26):
- `make test-unit`: 340 passed.
- `tests/integration/test_sdk.py` and `test_api.py` retry tests: pass.
- `ruff check strataocr tests scripts` clean; `mypy strataocr` clean (118 files); docs-check OK; OpenAPI check OK.
- Studio: typecheck clean, 138 tests pass.
- `strataocr release check --run-tests` reported 33/37, with P1 failing on 1 of 532 tests:
  `test_profiles_partial_results_and_retry`.
  - It was a race in the test: the fake worker can finish a retried job before the API response is built.
  - The assertion was fixed, and the retry tests now pass.
  - The full gate was not rerun after the fix; rerun it after the layout run.

## Session 25 (2026-12-04): pipeline profiles, real-data crop padding, partial jobs and retry, OpenAPI (T-080…T-083)

All settings were chosen on the real **validation** split. The test split was used once per change, to confirm.

| Item | Result | Evidence |
|---|---|---|
| Bundles after RC6 (T-083) | Model bundle (5 models, verified) and Linux aarch64 offline bundle from clean `99c0b2a`. They predate the crop-padding change: rebuild after committing this session | `dist/`, `artifacts/logs/bundles-s25.log` |
| **Pipeline profiles** (T-080, ADR-0028) | `fast` / `balanced` / `accurate` as presets over the same models (`OCRPipeline.with_config`, per-profile cache in worker children). On jobs, previews, results (schema 1.2), reports, `/capabilities`, CLI `--profile`, SDK, Studio | `tests/unit/test_profiles.py`, `test_recognition_tta_keeps_the_highest_scoring_reading`, `test_profiles_with_real_models` |
| **Crop padding 0.25 → 0.15** (`balanced`) | 0.25 had been tuned on synthetic data. Real validation sweep: 0.25 → 0.342, 0.20 → 0.329, **0.15 → 0.319**, 0.10 → 0.322. **Test 0.403 → 0.383** (CI95 [−0.026, −0.015]; 7 languages better, none worse). Synthetic validation E2E CER +0.004 (layout) and +0.002 (pages), within the 0.01 margin. Real orientation (44 pages × 4 turns) 172/176 → 173/176 | `benchmarks/reports/real/profiles/`, `comparisons/crop-pad-15-test.json` |
| `accurate` = recognition TTA (pads 0.10, 0.20) | Validation 0.314, test **0.377** (−0.006 vs balanced, CI95 [−0.007, −0.004]), about 2.5× time. TTA toward looser crops hurts (pad 0.35 alone +0.005): the raw score picks well among tighter crops only | `comparisons/profile-accurate-test.json` |
| `fast` = no layout model, axis orientation, rule tables | Validation within noise of balanced (−0.002), test within noise (0.383). Time about 0.85–0.95× on book pages. A 1024 px detector variant was rejected (ta +0.027) | `comparisons/profile-fast-*.json` |
| **Partial jobs and retry** (T-081, REQ-BAT-001) | `partial` when some pages fail (result kept). All pages failed → `failed` with the first page's error. `POST /ocr/jobs/{id}/retry` (failed, cancelled, partial; `STRATAOCR_MAX_JOB_ATTEMPTS`, default 3; audited; queue-full rollback). Store migration 5 (`profile`, `attempts`) | `test_partial_job_retry_and_limits`, `test_profiles_partial_results_and_retry`, `studio/src/test/Jobs.test.tsx` |
| **OpenAPI document** (T-082, spec §16.4) | `docs/api/openapi.json`, byte-stable across hash seeds; a test requires it to be current and its hash noted in the API changelog | `tests/unit/test_openapi.py`, `make openapi` |

Tests (end of session): `strataocr release check --run-tests` → P1 pass (**514 tests**), **34/37** (failing only M7 ×2
and P10, all owner decisions). `make test-unit` 322 passed; `make test-model` 20 passed. `ruff check strataocr tests
scripts` clean; `mypy strataocr` clean (116 files); docs-check OK; OpenAPI check OK. Studio: typecheck clean, 137 tests
pass.

## Session 24 (2026-12-03): spec v2 conformance, RC6 activated, deskew fixed on real pages (T-067…T-079)

All model and pipeline decisions were made on the real **validation** split. The test split was used once per
change, to confirm.

| Item | Result | Evidence |
|---|---|---|
| Spec v2.0 conformance review (T-068) | Every REQ/NFR ID mapped to a status with evidence. Gaps became T-069…T-079; open items are T-076; owner decisions are T-077 | `REQUIREMENTS_TRACEABILITY.md` "Spec v2.0 requirement catalogue" |
| Aksara error rate (T-069) | Orthographic-syllable segmenter from the vendored, SHA-pinned UCD 15.1.0 `IndicSyllabicCategory.txt`. AER is reported next to CER and GER in recognition and page reports, comparisons, the CLI and model cards. Decisions stay on CER | `strataocr/core/aksara.py`, `tests/unit/test_aksara.py` (30), ADR-0004 amendment |
| ALTO v4 and hOCR exports (T-070) | API, CLI `ocr --format` and Studio. A real page validates against the official ALTO 4.4 XSD | `tests/unit/test_export_alto_hocr.py`, R-60 |
| Multi-page TIFF (T-071) | Every frame is a page, with a per-document page limit and `max_total_pixels` | ADR-0011 amendment, R-61 |
| Confidence spans, script score (T-072) | Result schema 1.1 (additive): `min_char_score`, `min_token_score`, `low_confidence_spans` (grapheme offsets), `script_score` | `tests/unit/test_confidence_spans.py`, R-62 |
| CLI exit codes 0/1/2/3/4 (T-073) | Spec §18 | `tests/unit/test_cli_exit_codes.py`, R-63 |
| Evidence-based language status (T-074) | `/capabilities` languages: `maturity` alpha with the real test report of the served pair; `supported` only when the owner's P10 target is met | `release/gates.py::language_status` |
| Near-duplicate images across splits (T-078) | pHash-64 with a banded index. Real set: 0 pairs. Synthetic crops-v2-r2: 612 cross-split pairs (mostly the same word), so synthetic test CER is somewhat optimistic | ADR-0007 amendment, R-64 |
| **RC6** (`configs/release/rc6.yaml`, clean commit `5ce7853`, 1 h 56 min) | Recognizer `0.1.0+rc6-recognizer-20261203-094620`, **bit-identical** to the session-23 experiment `rec-v5-book` (SHA-256 c76346c8). Synthetic crops-v2-r2 0.0357 → 0.0326 (CI95 [−0.0061, −0.0005]). Real validation check −0.025 (CI95 [−0.032, −0.020]). **Activated**; ONNX parity true | `artifacts/rc/rc6-5ce7853c/report.md` |
| Official real reports (rc5 detector + rc6 recognizer) | Validation 0.343, test **0.427 → 0.403** (identical to the session-23 candidate run). Per-language test: mr 0.285, kn 0.325, gu 0.332, hi 0.340, bn 0.346, pa 0.378, ta 0.463, te 0.485, en 0.522, ml 0.565 | `benchmarks/reports/real/strata-real-wikisource-0.2.0-{validation,test}.json` |
| **Rotation robustness** (T-075; validation, ±7.5/±15°) | The old deskew **never worked on real pages**: error p50 = the full rotation, 0 % within 1°. CER: 0.498, 0.524 (±7.5°) and 0.846, 0.848 (±15°). At ±15°, 105–107 of 220 pages were turned 90/270° by mistake. Cause: 81–92 % of detected word boxes on tilted pages are axis-aligned, so the median box angle was 0 | `benchmarks/reports/real/robustness/*-rot*.json`, `comparisons/rotation*-validation.json` |
| **Deskew fix** (T-079, ADR-0027) | Projection-profile skew estimate from word centres. It is orientation-independent and costs ~1.5 ms/page. The page is deskewed **before** orientation, on an expanded paper-colour canvas; reading order and layout run in the deskewed frame; polygons are mapped back. Validation: error p50 0.3–0.5°, 90–96 % within 2°. CER ±7.5° **0.36/0.37**, ±15° **0.37/0.38** (paired −0.13 to −0.47). Wrong 90/270 turns 4–5. Unrotated within noise (−0.0005, CI95 [−0.0014, +0.0003]). Real test unchanged (0.4032). Synthetic RC6 E2E unchanged (layout CER 0.06684 → 0.06677) | `tests/unit/test_deskew.py` (10), `test_skewed_page_is_deskewed_and_mapped_back`, `benchmarks/reports/real/robustness/deskew-v2/`, `comparisons/deskew-v2-*.json` |
| Fix: stale test | `test_cli_admin_create_and_list_keys` expected exit 2 for a rejected workspace name. Under spec §18 that is a validation failure (3) | `tests/integration/test_api.py` |

Tests (end of session): `strataocr release check --run-tests` → P1 pass (**504 tests**), **34/37** (failing only M7 ×2
and P10, all owner decisions). `make test-unit` 316 passed; `make test-model` 20 passed. `ruff check strataocr tests
scripts` clean; `mypy strataocr` clean (115 files); docs-check OK. Studio: typecheck clean, 134 tests pass.

## Session 23 (2026-12-03): RC5 activated; recognizer fixes for traditional orthography and oblique type (T-065, T-066)

All decisions were made on the real **validation** split. The test split was used once per change, to confirm.

| Item | Result | Evidence |
|---|---|---|
| **RC5** (`configs/release/rc5.yaml`, clean commit `6c25549`, 1 h 23 min) | Detector `0.1.0+rc5-detector-20261203-031052`, **bit-identical** to the session-22 experiment `det-v4-book` (SHA-256 7c5e4dc4). Synthetic pages-r2 test F 0.974 → 0.990, paired CI95 [+0.011, +0.022]. Real validation check −0.033, CI95 [−0.054, −0.018] (better). **Activated**; ONNX parity true | `artifacts/rc/rc5-6c255499/report.md` |
| Official real reports refreshed (active rc5 detector + rc4 recognizer) | Validation 0.368; test page CER **0.473 → 0.427** (identical to the session-22 candidate run) | `benchmarks/reports/real/strata-real-wikisource-0.2.0-{validation,test}.json` |
| Recognizer error profile (validation, grapheme-aligned) | ml/te/ta: attached vowel signs and stacked conjuncts read as the bare letter (കു→ക, ന്ന→ന, ൾ→ഠം; ము→మ, ని→న; து→த, கு→க). Real Malayalam books use the traditional orthography, which both Noto faces draw in reformed form; real Telugu letterpress draws the ra-vattu as a bracket; many Tamil books are set in **oblique** faces. Tamil also wrote ன் as னஂ (30×): the v1 syllable generator labelled the dot-above glyph both as anusvara (U+0B82) and as pulli. English validation errors are small (CER 0.20) | ADR-0008 amendment 2026-12-03 |
| **inventory-v3** | v2 + Rachana regular/bold (SMC, tag Version7.0.3; traditional Malayalam for old books) + Mandali, Peddana, Suranna (google/fonts @90abd17). OFL-1.1 in every name table; URLs pinned to commits; 53/53 verified | `configs/fonts/inventory-v3.yaml` |
| **`oblique`, `syllables: v2`** (opt-in synthetic options) | Oblique: per-page probability, words sheared 0.12–0.30 inside upright boxes, own RNG stream. v2 syllables: Tamil without anusvara and with dead consonants; Malayalam chillus and final viramas; other scripts unchanged. HEAD vs new code renders identical pages for 6 existing configs | `tests/unit/test_orthography_synthetic.py` (5) |
| `strata-synth-crops-v4` | 2,500 + 60 + 60 pages (99,732 train crops): inventory-v3, print realism 0.6, letter spacing 0.25, oblique 0.2, v2 syllables, weighted ml 3, te/ta 2.5. Validates for commercial training | `configs/synthetic/crops-v4.yaml` |
| **Recognizer `rec-v5-book`** (experiment; random init; v4-book recipe + crops-v4; 25,566 steps) | Real validation **0.368 → 0.343** (CI95 [−0.032, −0.020]; ta −0.084, ml −0.053, te −0.036, kn/mr/gu/bn better; en/hi/pa within noise; none worse). **Real test confirmation 0.427 → 0.403** (CI95 [−0.030, −0.017]; ta −0.063, ml −0.041, te −0.034, en −0.031, kn/gu/mr better; bn/hi/pa within noise; none worse; pa word recall −0.014). **Not activated** (dirty tree): RC6 | `benchmarks/reports/real/comparisons/rec-v5-book-{validation,test}.json` |
| Synthetic held-out test CER, paired against the active rc4 recognizer (same samples) | crops-v2-r2 0.0357 → **0.0326** (CI95 [−0.0061, −0.0005]); crops-v3-r4 0.118 → 0.096 (CI95 [−0.027, −0.017]); crops-v4 0.188 → 0.100 (CI95 [−0.096, −0.080]). Non-inferior on the older data, much better on the new | `artifacts/models/strataocr-recognition-ctc/0.1.0+rec-v5-book-20261203-034210/evaluations/`, `artifacts/logs/synth-eval-rec-v5.log` |
| Real test per language (rc5 + rec-v5-book) | mr 0.284, kn 0.325, gu 0.331, hi 0.341, bn 0.346, pa 0.379, ta 0.463, te 0.485, en 0.521, ml 0.565 | `…/candidates/strata-real-wikisource-0.2.0-test-rec-v5-book.json` |
| RC6 plan | `configs/release/rc6.yaml`: recognizer only, `real_evaluation` on validation, non-inferiority margin 0.01 | `tests/unit/test_release_candidate.py` (plan check) |

Tests (end of session): `strataocr release check --run-tests` → P1 pass (427 tests), **34/37** (failing only M7 ×2
and P10, all owner decisions). `make test-unit` 248 passed; `make test-model` 20 passed. `ruff check strataocr tests
scripts` clean; `mypy strataocr` clean (109 files); docs-check OK.

## Session 22 (2026-12-02): RC4 activated; word fragmentation diagnosed and fixed in detector training data (T-062, T-064)

All decisions were made on the real **validation** split. The test split was used once per change, to confirm.

| Item | Result | Evidence |
|---|---|---|
| **RC4** (`configs/release/rc4.yaml`, clean commit `b6cbe48`, 1 h 57 min) | Recognizer `0.1.0+rc4-recognizer-20261202-064430`. It is **bit-identical** to the session-21 experiment `rec-v4-book` (same safetensors SHA-256), so the clean rebuild reproduced the experiment exactly. Synthetic crops-v2-r2 test CER 0.0460 → 0.0357, paired CI95 [−0.0135, −0.0069]. **First use of the RC real check:** real validation CER −0.088, CI95 [−0.113, −0.065]. **Activated**; ONNX parity true | `artifacts/rc/rc4-b6cbe48c/report.md` |
| Official real reports refreshed (active rc3 detector + rc4 recognizer) | Test page CER **0.535 → 0.473**, paired CI95 [−0.090, −0.039]; validation 0.401 | `benchmarks/reports/real/strata-real-wikisource-0.2.0-{validation,test}.json`, `…/comparisons/rc4-recognizer-test.json` |
| Detector-side error analysis (validation) | Missing output explains only about 3% of unmatched words. Words are **split into fragments**: median output words per reference word te 1.57, ml 1.36, ta 1.29, kn 1.19. On sampled pages, boxes per reference word were ml 1.95 and te 1.47, with recognised spaces adding almost nothing. Drawn boxes: letterpress Malayalam and Telugu set aksharas apart about as widely as words, and the detector had only seen Noto Sans pages | ADR-0006 amendment 2 |
| **Rejected: geometric word merge** (`PipelineConfig.word_merge_gap`, off) | Validation sweep, paired: gap 0 within noise; 0.1 makes hi/mr/kn worse; 0.2 gives CER +0.016; 0.3 gives +0.043. `det_threshold` 0.2 is within noise and worse for kn. Gaps inside a word overlap the spaces between words | `artifacts/logs/merge-sweep-validation.log`, `benchmarks/reports/real/candidates/*-v4-merge*.json` |
| `evaluate-pages --set key=value` | Type-checked `PipelineConfig` overrides. They are recorded in the report and never written into model evaluations | `tests/integration/test_pagetext_eval.py` (+1), `tests/unit/test_word_merge.py` (4) |
| **Letter-spaced synthetic pages** (ADR-0008 amendment) | `letter_spacing`: per-page probability of akshara-spaced type, 0.08–0.35 em, one box per word, own RNG stream. Spacing units never split conjuncts (Gurmukhi ਪ੍ਰ and Kannada ನ್ನ, which UAX #29 splits, are handled). HEAD vs new code renders identical pages for existing configs | `strataocr/synthetic/render.py::spacing_units`, `tests/unit/test_book_print_synthetic.py` (+3) |
| `strata-synth-pages-v3-book` | 1,500 + 60 + 60 pages: inventory-v2 fonts, print realism 0.6, 40% letter-spaced, book-weighted. Validates for commercial training | `configs/synthetic/pages-v3-book.yaml` |
| **Detector `det-v4-book`** (experiment; random init; RC3 recipe + pages-v3-book via new `data.extra_train_manifests`; 4,044 steps, 41 min) | Synthetic F, paired against rc3: pages-r2 test 0.974 → **0.990** (CI95 [+0.011, +0.022]); book-print test 0.726 → 0.978. Real validation CER **0.401 → 0.368** (CI95 [−0.054, −0.018]; 6 better, 4 within noise, none worse). **Real test confirmation 0.473 → 0.427** (CI95 [−0.078, −0.023]; ta −0.112, ml −0.060, kn −0.033, te −0.023, bn/gu/hi better; en/mr/pa within noise; none worse). **Not activated** (dirty tree): RC5 | `benchmarks/reports/real/comparisons/det-v4-book-{validation,test}.json` |
| Real test per language (det-v4-book + rc4) | mr 0.296, gu 0.344, hi 0.345, kn 0.348, bn 0.353, pa 0.372, te 0.519, ta 0.525, en 0.552, ml 0.607 | `…/candidates/strata-real-wikisource-0.2.0-test-det-v4-book.json` |
| RC5 plan | `configs/release/rc5.yaml`: detector only, `real_evaluation` on validation, non-inferiority margin 0.02 | `tests/unit/test_release_candidate.py` (plan check) |

Tests (end of session): `strataocr release check --run-tests` → P1 pass (421 tests), **34/37** (failing only M7 ×2
and P10, all owner decisions). Unit tests 241 passed. `ruff check strataocr tests scripts` clean; `mypy strataocr` clean.

## Session 21 (2026-12-02): real-data error analysis and the first real-data improvements (T-062)

All decisions were made on the real **validation** split. The test split was used once per change, to confirm.

| Item | Result | Evidence |
|---|---|---|
| Error analysis (validation pages, overlays) | Detection and reading order are mostly right. **Recognition dominates**: character confusions, and whole words decoded in a *wrong script* (Bengali/Tamil in Hindi, Telugu in Kannada, Gujarati in Malayalam). Synthetic data had only Noto Sans (2 faces per script); real books are serif letterpress | session log |
| **Page-level script prior** (ADR-0005 amendment 2, default on) | When one Indic script holds ≥ 75% of a page's recognised letters, only words with another Indic script are re-read restricted to {that script, Latin}. Validation: CER 0.498 → 0.489, 146 pages better / 1 worse. **Test confirmation: 0.544 → 0.535, paired CI95 [−0.0113, −0.0071]**, all 9 Indic languages better (each CI excludes 0), en unchanged | `benchmarks/reports/real/comparisons/page-script-prior-{validation,test}.json` |
| **Book-print synthetic data** (ADR-0008 amendment) | `inventory-v2` (48 pinned OFL fonts: Noto Serif for all scripts, Tiro letterpress-style Indic, Old Standard, Manjari) and `print_realism` (ink spread/starve, aged paper, bitonal). Both opt-in; HEAD vs new code renders byte-identical pages for existing configs. `crops-v3`: 119,740 training crops, validates for commercial training | `configs/fonts/inventory-v2.yaml`, `configs/synthetic/crops-v3.yaml`, `tests/unit/test_book_print_synthetic.py` (5) |
| **Recognizer `rec-v4-book`** (experiment; random init; RC3 recipe + crops-v3; 19,332 steps on MPS) | Real validation CER **0.489 → 0.401** (CI95 [−0.113, −0.065], every language better; kn −0.32, ml −0.14). **Real test confirmation 0.535 → 0.473** (CI95 [−0.090, −0.039]): 7 languages better, en/pa/ta within noise, none worse. Synthetic held-out CER: crops-v2-r2 0.0471 → 0.0357, crops-v1-r2 0.0458 → 0.0344, lines 0.0420 → 0.0401 (decoders differ, so a formal comparison comes from RC4). **Not activated**: trained from a dirty tree (gate M8), so it is rebuilt by RC4 | `benchmarks/reports/real/candidates/`, `…/comparisons/rec-v4-book-{validation,test}.json` |
| Real test per language (v4 + prior) | mr 0.301, hi 0.354, gu 0.356, bn 0.362, kn 0.381, pa 0.454, te 0.542, en 0.622, ta 0.637, ml 0.667 | `…-test-rec-v4-book.json` |
| Candidate tooling | `evaluate-pages --recognizer/--detector/--label/--out-dir` (unregistered reports stay out of artifacts); `compare-pages` (paired over books, B − A, verdicts) | `tests/integration/test_pagetext_eval.py` (+1) |
| **RC real-data check** | Plan key `real_evaluation` (never a test split): the RC detector/recognizer must not be significantly worse on the real split, paired over books, or it is not activated. `configs/release/rc4.yaml` (recognizer only) uses it | `strataocr/release/candidate.py::real_check`, ADR-0026 amendment |
| Official real reports | Regenerated for the active models with the served pipeline (prior on) | `benchmarks/reports/real/strata-real-wikisource-0.2.0-{validation,test}.json` |
| Note | The machine slept for about 10 h mid-training (steps 8000–10000 at 1–2 samples/s); the run continued unharmed. Long runs now use `caffeinate -i` | `artifacts/logs/train-rec-v4-book.log` |

Tests (end of session): `strataocr release check --run-tests` → P1 pass (unit + property + security + integration,
412 tests), **34/37** (failing only M7 ×2 and P10, all owner decisions). `tests/model` → 20 passed. `ruff check
strataocr tests scripts` clean; `mypy strataocr` clean (108 files).

## Session 20 (2026-12-01): real held-out evaluation (Wikisource, T-016/T-061), RC3, quality gate P10

| Item | Result | Evidence |
|---|---|---|
| **RC3 finished** (clean commit `f0eb82b`) | Activated: detector (non-inferior, replaces the untraceable smoke model, so M6/M8 now pass), classifier (equal), **table** (cell-structure F1 **0.982 vs 0.706**, paired CI95 [+0.23, +0.32], p = 0.0005). Kept: recognizer (within noise but worse on the aggregate) and layout (worst case −0.0215 exceeds the 0.02 margin) | `artifacts/rc/rc3-f0eb82ba/report.md` |
| RC3 P1 failures | 3 failures, all `test_committed_release_plans…`: the test required gitignored datasets to exist, so it fails in a clean worktree or fresh clone. It now checks that a manifest the plan does not regenerate is reproducible from a committed generator config | `tests/unit/test_release_candidate.py` |
| **Wikisource import** (owner-approved, ADR-0026) | `strata-real-wikisource` v0.2.0: **220 validation / 215 test pages, 12 books per split per language**, book-disjoint. Evaluation-only: the licence policy refuses training. Fully reproducible from the cache (`--offline` rebuild checked) | `datasets/real/strata-real-wikisource/manifest.yaml` (gitignored) |
| Licence fail-closed in practice | Rejected scans: CC BY-SA 3.0 / 2.5 / CC BY 3.0 (not on the accepted list), 48 with missing licence metadata (42 of them ml) | import report in the manifest notes |
| Importer robustness | Retries on connection resets (the first run died on one), atomic cache writes | `strataocr/data/wikisource.py` |
| **Ground-truth defects found and fixed** | (1) Malayalam 2014 contest banners inside the page text (typist username + score table, 13 pages): tables linking to User/Project pages are dropped; an audit of all cached pages shows no other change. (2) Validator judged language per line, so Latin page numbers like `vii` failed: now per page, matching the importer. (3) A blind visual review of all 441 pages found 3 handwritten books and 1 translation; they are excluded via the committed `configs/datasets/wikisource-review.yaml`. (4) An illegible 391 px scan fell under the new floor of 200 px per character. v0.1.0 was withdrawn and its reports deleted | ADR-0026 amendments; 4 new unit tests |
| **Real results, test split** (detector rc3 + recognizer rc1, served pipeline, script-consistent decoding) | Page **CER 0.544**, GER 0.614, WER 1.08, word recall **0.164**, precision 0.149, 0 failed pages, 0.82 s/page. Per language (CER, book-clustered 95% CI): mr 0.347 [0.28, 0.42], gu 0.394 [0.33, 0.47], hi 0.417 [0.35, 0.51], bn 0.455 [0.40, 0.54], pa 0.477 [0.32, 0.62], en 0.601 [0.37, 0.71], te 0.640 [0.54, 0.78], kn 0.645 [0.56, 0.74], ta 0.671 [0.45, 0.80], ml 0.805 [0.72, 0.89] | `benchmarks/reports/real/strata-real-wikisource-0.2.0-test.json` |
| Validation split | Page CER 0.498, word recall 0.196. English clean book pages reach CER 0.08–0.18; posters fail | `…-0.2.0-validation.json` |
| Interpretation | Synthetic test CER is about 0.05; on real pages it is about 0.5. The gap comes from old typefaces and orthography, degraded scans and unseen layouts. This is the first honest measure of the product on real documents, and the main work ahead is real-data robustness, not more synthetic tuning | ADR-0026 "First results" |
| Gates | M5 (real held-out evaluation) now passes for detector and recognizer. P8 passes (10/10 languages, 12 books each). **New required P10**: per-language real CER (upper 95% bound, active detector + recognizer) at or below the owner's declared target; it fails without targets, so readiness can't follow from evidence alone. Languages with real results count as evaluated. 34/37 | `strataocr/release/gates.py`, `tests/integration/test_pagetext_eval.py` (3) |

Tests: `.venv/bin/python -m pytest -q tests/unit tests/property tests/security tests/integration` → **404 passed**
(64.7 s). `tests/model` → **20 passed**. `ruff check strataocr tests scripts` clean; `mypy strataocr` clean (108 files).
`strataocr release check --run-tests` → **34/37** (P1 pass; failing: M7 ×2, P10).

## Session 19 (2026-12-01): fuzzing (T-059) and signed model bundles (T-060)

| Item | Result | Evidence |
|---|---|---|
| **Fuzzing** | Targets: image decoding (mutated PNG/JPEG/TIFF/BMP/GIF/WebP and noise), PDF rasterizer (isolated process), annotation JSON, dataset manifests, bundle manifests, MFA code parsers, upload endpoint (never 500, never stores client paths). 1000 examples per target clean after fixes; CI runs 300, deterministically | `tests/security/test_fuzz_inputs.py` |
| Bug 1 (found by the random campaign) | A corrupt multi-frame TIFF raises `TypeError: Missing dimensions` inside Pillow's `n_frames`. `decode_image` caught only 4 exception types, so the upload would have been an HTTP 500. Any parser exception is now `InputRejected` (`MemoryError` → `LimitExceeded`); the dataset validator is fixed the same way. The campaign fails on the old code (checked). Hypothesis alone missed it because its shrinking favours edits near the header | `strataocr/preprocessing/input.py`, `strataocr/data/validate.py` |
| Bug 2 (found by Hypothesis) | `verify_bundle` crashed (`AttributeError`) on a non-object manifest and would on a corrupt registry. Now `IntegrityError` | `strataocr/registry/bundle.py`, `tests/integration/test_model_bundle.py` |
| **Signed bundles** | ADR-0025: Ed25519 over the bundle manifest (domain-separated). Keys: 0600, never overwritten, optional passphrase. `STRATAOCR_TRUSTED_KEYS` makes the server verify at startup and refuse to start on unsigned/untrusted/tampered bundles; `/health/ready` reports `bundle_signed_by`. Compose (`STRATAOCR_TRUSTED_KEYS_DIR`, read-only) and offline install support it | `tests/security/test_bundle_signing.py` (7) |
| Deployment smoke, signatures required | Offline install (network none) verified the signature by trusted key `9e4c6dcc…`, OCR 22 lines, 81 s. Compose started only after verification, `bundle_signed_by` reported, OCR job succeeded with 22 lines. P9 now states whether signatures were enforced | `benchmarks/reports/deploy-smoke.json` |
| Docs | Threat-model known gaps updated (signing, details exposure, fuzzing). ADR index: 0024 now Accepted, 0025 added | `docs/security/threat-model.md`, `docs/decisions/README.md` |
| RC3 | Layout model at step 2525/2805 (validation F 0.939 at step 2500); classifier, table, comparison and pipeline evaluation still to come | `artifacts/logs/rc3-build.log` |

Tests:
- `pytest -q -p no:cacheprovider` → **412 passed** (290 s, while RC3 trained).
- ruff clean (after test lint fixes; the 22 security tests were rerun and passed). mypy Success (106 files). docs-check OK.
- `release check` → 28/36 (P6 and P9 pass).

## Session 18 (2026-12-01): deployment verified end to end (T-026, gate P9)

| Item | Result | Evidence |
|---|---|---|
| Relocatable, read-only model registry | Registry rows may hold paths relative to the registry root. A registry in a non-writable directory opens read-only (`immutable=1` only when no `-shm` can be created). Writes then fail instead of silently converting to WAL | `strataocr/registry/registry.py` |
| Model bundles | `strataocr models bundle`: active models only, each verified first, plus a fresh registry with relative paths and a rollback journal. `verify-bundle` checks file hashes and registry *content*, because a WAL conversion legitimately rewrites the file. The tests caught that byte-hashing the registry broke after normal use | `strataocr/registry/bundle.py`, `tests/integration/test_model_bundle.py` (3) |
| Compose | Mounts the bundle `:ro`. Refuses to start without `STRATAOCR_SECRET_KEY`. CPU/memory limits come from the environment (defaults 4 CPUs / 6 GB), because the 4-CPU default could not start in a 3-CPU VM | `deployment/compose/docker-compose.yml` |
| Offline bundle | `scripts/offline_bundle.py`: hash-checked wheelhouse from the container lock (40 wheels), source, fonts, model bundle, sample, `install.sh` (SHA256SUMS, `--no-index --require-hashes`, `pip check`, verify-bundle). Refuses a dirty tree unless `--allow-dirty` (recorded) | 380 MB for linux-aarch64 |
| **Deployment smoke (P9)** | **Offline:** pinned base image, `--network none`, install 59 s, then OCR of the sample page: 22 lines. **Compose:** healthy in 6 s, `/health/ready` 200 with the bundled models, upload 201, job 202 → succeeded, result 22 lines, `/artifacts` and rootfs not writable, uid 10001. P9 fails when the compose file, Dockerfile, lock or offline script changes after the run | `benchmarks/reports/deploy-smoke.json`, `tests/unit/test_container_evidence.py` |
| Release check | **28/36** (new gate P9 passes; P6 passes on the rebuilt image `sha256:c9c73ecd…`) | `strataocr release check` |
| RC3 | Recognizer done (11:04 UTC). Layout training at step 1375/2805 at session end; classifier, table, comparison and pipeline evaluation still to come | `artifacts/logs/rc3-build.log` |

Tests:
- `pytest -q -p no:cacheprovider` → **389 passed** (276 s, while RC3 trained).
- ruff clean; mypy Success (105 files); docs-check OK.

## Session 17 (2026-12-01): hash-locked container, MFA e2e, per-group uncertainty, script-consistent decoding

| Item | Result | Evidence |
|---|---|---|
| **RC3 build** | Started from the user's commit `f0eb82b` on a quiet host. Regenerated r2 datasets are byte-identical: test annotation SHA-256 equals the earlier reports for pages-r2 and tables-v2-r2. Detector trained fresh in 814 s (not reused); recognizer stage running at session end | `artifacts/rc/rc3-f0eb82ba/`, `artifacts/logs/rc3-build.log` |
| **Container supply chain (T-057)** | Base image pinned by digest; `requirements-docker.lock` (uv, CPU torch, 40 pins incl. build backend, identical for x86_64/aarch64); installs with `--require-hashes`, project `--no-deps --no-build-isolation`, `pip check`.<br>First build caught that torch needs setuptools at runtime (kept; `wheel` removed).<br>Smoke test passed: non-root, read-only rootfs, `/health/live`, torch `2.15.0+cpu`, no CUDA, no build tools. P6 now checks the Dockerfile/lock SHA-256 (stale evidence fails) | `benchmarks/reports/docker-build.json`, `tests/unit/test_container_evidence.py` (4), `pip-audit-docker.json` (40 deps, 0 vulnerable; torch+cpu not auditable) |
| **MFA journey (T-056)** | Playwright journey 10 against the live API: policy-forced enrollment, Node TOTP, replay refused, recovery code, admin reset, audit, policy restored. The Playwright Chromium build had to be reinstalled (`npx playwright install chromium`) | `make studio-e2e` → **10 passed** |
| **T-036 resolved as a sampling artifact** | hi test CER 0.153 rested on 5 pages: page-clustered CI95 [0.042, 0.302], 84% of errors on 2 pages. mr [0.041, 0.067]. On validation hi 0.061 < mr 0.102. Reports now include `metrics.uncertainty` (page-clustered CER/GER CI95, `comparable` below 10 pages, listed in limitations) | `tests/unit/test_clustered_breakdown.py`, `docs/evaluation/recognition-metrics.md` |
| **Script-consistent decoding** (default) | Validation: 62 better / 8 worse among changed outputs, sign test p = 1.8e-11; mixed-script words 123 → 0 (ground truth has none).<br>One held-out confirmation: CER 0.0466 → 0.0451 (CI95 of change [−0.0022, −0.0008]) and 0.0461 → 0.0448 ([−0.0024, −0.0006]). RC3 itself still evaluates with plain greedy (built at `f0eb82b`) | ADR-0005 amendment, `tests/unit/test_script_consistent_decode.py` (4), `benchmarks/reports/recognition/script-consistent-decoding-confirmation.json` |
| T-047 follow-up | Word-evidence rule for unruled column merges: validation tables exact unchanged; 2/29 genuine spans lost. **Rejected**, code reverted | ADR-0020 amendment, `benchmarks/reports/tables-learned/t047-colmerge-word-rule-validation.json` |

Tests:
- `pytest -q -p no:cacheprovider` → **385 passed** (156 s, while RC3 trained).
- `ruff check strataocr tests scripts studio/e2e` → clean. `mypy strataocr` → Success (104 files). `docs_check` → OK.
- `make studio-e2e` → 10 passed. `strataocr release check` → 27/35, P6 PASS on the new evidence.

## Session 16 (2026-11-30): MFA, replacement rule, latency A/B, unruled tables, container build

| Item | Result | Evidence |
|---|---|---|
| **MFA (T-049)** | ADR-0024 Accepted. `cryptography` 50.0.2 pinned (lock: +cryptography/cffi/pycparser only; `pip-audit`: 38 deps, 0 vulnerable; SBOM updated).<br>AES-256-GCM sealed seeds; key from `STRATAOCR_SECRET_KEY` or `<data>/keys/secret.key` (0600), and `keys/` is excluded from backups.<br>Two-step sign-in with single-use, hashed, attempt-limited challenges; enrollment (signed in or forced by policy at login); HMAC-keyed recovery codes; atomic replay refusal.<br>Policy none/admin/all; admin reset (not self); CLI break-glass; fail-closed 503 `mfa_unavailable`.<br>Studio: verify/enroll sign-in steps, Settings two-factor section, Users MFA column/reset/policy | `tests/security/test_mfa.py` (14); Studio `Mfa.test.tsx` (8) + client (4) |
| Bug found by the MFA tests | `ensure_workspace` inserted positionally, so migration 4 (new workspace column) broke it; now uses named columns | – |
| **T-042 latency A/B** (quiet host, load ≈ 2–3) | RC2 recognizer (`stem_downsample`) vs RC1, same 20 batches × 32 lines, 5 interleaved rounds: **CPU ratio 0.613** [0.607, 0.618], **MPS 0.711** [0.699, 0.722], both `valid`. Accuracy (paired, crops-v2-r2 test): CER +0.0033, CI95 [−0.00007, +0.0066], p = 0.057 (within noise) | `benchmarks/reports/latency/rec-rc1-vs-rc2-stem-{cpu,mps}.json` |
| **Replacement rule (T-054)** | `replacement_rule: prefer_traceable` + per-model `non_inferiority_margin` (≤ 0.05); `strataocr release decide`. RC2 re-decided with margins 0.02 fixed in advance: **detector eligible** (worst case −0.0069), layout not (−0.0215), recognizer stays (active already traceable). `--apply` was refused by the environment's permission policy, so activation is the owner's call | ADR-0019 amendment, `artifacts/rc/rc2-0e411aad/reports/redecide-*.json`, unit test |
| **Unruled tables (T-047)** | Generator option for varied unruled tables; datasets tables-v3 (seed 47047), v3b (47147), held-out (91047, test only).<br>v3 iteration 1 rejected: v2-r2 cell F1 regressed, p = 0.006. v3b (experimental): held-out tables exact **0.929** vs active 0.490, unruled **0.896** vs 0.075; v2-r2 test equal.<br>Target > 0.96 unruled **not met**: spurious column merges, span precision 0.568 | ADR-0020 amendment, `benchmarks/reports/tables-learned/t047-*` |
| **T-036 re-measured** | RC1, crops-v2-r2 test: bn 0.042, mr 0.054 (both < 0.10); **hi 0.153**, te 0.092, gu 0.076 | RC1 evaluation report |
| **Container (T-026, gate P6)** | colima VM; `make docker-build` passed in 1960 s (image `sha256:733ad6a3…`, user `strata`). Run with `--read-only`: `/health/live` 200; `/health/ready` 503 `model_unavailable` on an empty volume (correct fail-visible); `cryptography` and CPU torch inside. **P6 PASS → 27/35** | `benchmarks/reports/docker-build.json` |
| RC3 plan | `configs/release/rc3.yaml`: prefer_traceable with margins fixed in advance; v3b table recipe compared on a **new** held-out seed (91347); stem recognizer; T-052 layout recipe | plan tests (9 passed) |

Tests:
- `pytest -q -p no:cacheprovider` → **375 passed** (87 s), the final run after all changes.
- `ruff check strataocr tests scripts` → clean. `mypy strataocr` → Success (104 files). `docs_check` → OK.
- Studio: `npm run typecheck` clean, `npm test` **132 passed**, `npm run build` OK. Playwright e2e not run this session.

## Session 15 (2026-11-28): RC2 recovery, dataset incident, latency A/B tool

| Item | Result | Evidence |
|---|---|---|
| **Dataset incident** | At 18:22:02–04 local (12:52 UTC) `train.jsonl` was removed from **both** `strata-synth-layout-r2` and `strata-synth-layout-smoke`. Images, validation and test files were untouched, and a Finder `.DS_Store` appeared 2 min later. No StrataOCR code deletes single dataset files (the generators replace whole directories), and no StrataOCR process was writing datasets then, so the removal came from outside StrataOCR; whether it was intentional is unknown. Validation then failed closed, which stopped RC2 at its layout evaluation. RC2's layout training was **not** affected: records were loaded at startup, before the removal | `stat` timestamps, integrity check of all 12 manifests (only these 2 files missing) |
| Restore of `layout-r2/train.jsonl` | Regenerated into a scratch directory with the recorded generator config. **All three splits byte-identical** to the SHA-256 recorded in the manifest (train `776537d8…`). Only that file was copied back; `dataset validate` (with images) PASSED | – |
| `layout-smoke/train.jsonl` | **Not restorable**: it was produced by the pre-r2 generator, whose output depended on `PYTHONHASHSEED`. The dataset now fails closed. Its test split is intact but cannot be validated on its own; RC builds do not use it. `make benchmark` was switched to `layout-r2` | Makefile |
| RC orchestration | Completed training is **reused** (verified artifact and matching config; an edited recipe retrains), interrupted training is **resumed**, otherwise training starts fresh. RC2's layout stage reused its 2-hour training after the restore | `completed_stage_artifact`, `resumable_run`, ADR-0019 amendment, tests |
| RC2 layout | Reproduced the validated experiment metric for metric: test F 0.9460, macro 0.9598, page_number 0.963 (RC1 0.000) | `strataocr evaluate` report |
| Latency A/B | `strataocr models latency-ab`: interleaved paired benchmark with bootstrap CI; marked `unreliable` when the host load exceeds the CPU count | `strataocr/evaluation/latency_ab.py`, tests, ADR-0023 amendment |
| Environment | Docker is **not installed** (`/usr/local/bin/docker` is a dangling symlink), so P6 stays blocked; CLAUDE.md corrected | CLAUDE.md |

Tests: `pytest -q -p no:cacheprovider` → **355 passed** (291 s, shared with RC2). `ruff` is clean. `mypy` → Success (102 files).

## Session 14 (2026-11-28): RC2 build, resumable RC stages, field-extraction ceiling (T-039)

Committed by the user as `0e411aa`; RC2 is building from it.

| Item | Result | Evidence |
|---|---|---|
| RC2 build | Started at clean commit `0e411aa`. The r2 pages/layout/tables datasets were reused; the crops were regenerated **byte-identically** (same split SHA-256 as the existing reports). The detector stage crawled at 0.1 crops/s under host load 56 (unrelated builds), so it was stopped at step 143 and **resumed** after the change below (18 crops/s) | `artifacts/logs/rc2-build.log`, `artifacts/rc/rc2-0e411aad/` |
| Resumable RC training stages | An interrupted stage continues from `last.pt` (tracker status decides; the trainer refuses a config mismatch); `resumed_from` is recorded | `resumable_run`, `tests/unit/test_release_candidate.py`, ADR-0019 amendment |
| T-039 field extraction | New oracle evaluation (ground-truth OCR through the unchanged extractor): **F 0.996 on test** vs **0.630 end to end**, so the rules are not the bottleneck and no rule change is warranted; the gap is recognition, detection and layout | `evaluate_fields_oracle`, `tests/unit/test_fields_oracle.py`, `benchmarks/reports/fields/` |

Tests: `pytest -q -p no:cacheprovider` → **349 passed** (495.5 s, shared with the RC2 build). `ruff` is clean. `mypy` → Success.

## Session 13 (2026-11-28): T-052 resolved

The work is uncommitted.

| Item | Result | Evidence |
|---|---|---|
| 50/50 mix (resumed and completed) | Test: page_number 0.889, overall F 0.930. Significantly worse than RC1 (p = 0.031) and the active model (p = 0.0005) → rejected | `strataocr models compare` |
| Method | Per-class validation F is read from provenance (the evaluator refuses training/validation splits by design). From now on the mix is chosen on validation, with one test check. Training logs per-class validation F (`f_<class>`) | ADR-0015, `test_validation_logs_per_class_f_as_scalars` |
| **0.2 mix** (`data.class_mean_mix`) | Val: F 0.939, pn 0.889. **Test: page_number 0.963 (RC1 0.000), overall F 0.946, not worse in the paired test vs RC1 (p = 0.83) or vs the active model (p = 0.16), no collapse warning** → T-052 acceptance met. Now the RC2 layout recipe; not activated by hand (strict rule vs active: −0.009, within noise = the open policy question) | `configs/release/rc2.yaml`, ADR-0015 |
| RC plan safety | The plan test applies each model's overrides like the orchestrator and validates the result (a misspelled key is rejected) | `tests/unit/test_release_candidate.py` |

Tests:
- `pytest -q -p no:cacheprovider` → **346 passed** (157.6 s).
- `ruff` is clean.
- `mypy` → Success.
- `release check` → 26/35, P7 OK.

## Session 12 (2026-11-27/28): T-052 root cause found; candidate fix in progress

The work is uncommitted.

| Item | Result | Evidence |
|---|---|---|
| Diagnostic tool | `scripts/layout_overfit_trace.py`: overfits pages that contain a class and traces its probability, argmax share, logit gap and the winning class, with loss modes and `--init` | `artifacts/diagnostics/t052/*.jsonl` |
| **Root cause** | Pixel-mean CE gives a ≈24-px class ≈0.004% of the gradient, so from-scratch training never learns page_number. From scratch, the current loss, CE without Dice, weight ×10 and 1024 px all stay at p≈0.06 with 0% of pixels won. **Class-mean CE learns it within 100 steps** (p 0.92–0.99, 93–100% won). Fine-tuning the working pre-git model with the current loss keeps it, so the targets are correct | ADR-0015 updates |
| Full run `class_mean` | page_number **0.00 → 0.78** on the r2 test split, but overall F **0.948 → 0.823** (paired CI [−0.154, −0.094]). **Rejected**; it stays experimental | `strataocr models compare` |
| Full run `pixel_plus_class_mean` | Val F 0.859 at step 1000 (default loss 0.872, class_mean 0.477). **Paused at step 1685/2805** by host overload (≈3 steps/h), stopped with SIGINT, resume state saved, no artifact, **no result claimed** | `artifacts/logs/layout-pixclass-r2.log` |
| Code | `data.loss_reduction: pixel_mean (default) \| class_mean \| pixel_plus_class_mean`; existing configs are unchanged | `tests/unit/test_layout_class_weights.py` (5) |

Tests:
- `pytest -q -p no:cacheprovider` → **344 passed** (79.1 s), after fixing 1 failure and 2 mypy errors from this session's change.
- `ruff` is clean.
- `mypy` → Success.
- `release check` → 26/35, P7 OK.

## Session 11 (2026-11-27): table-structure editing (T-050), TOTP core (T-049), T-052 hypothesis refuted

The work is uncommitted.

| Item | Result | Evidence |
|---|---|---|
| T-052 controlled retraining | Resumed from step 550 and completed (2805 steps, val F 0.943). Held-out: page_number is **still 0/27**; overall F 0.950 vs RC1 0.948 (paired, within noise). **The class-weighting hypothesis is refuted.** Targets are aligned with the ink, and a 16-page overfit cannot learn page_number even with weight 10 → a training-pipeline issue; root cause open. The model stays experimental; the RC collapse block would refuse it | ADR-0015 update, `strataocr models compare` output |
| T-050 (delegated, re-verified by me) | Studio table editing: rows and columns, merge/split spans, create a table from a region, delete; `validateTables` mirrors the server rules; data router + `useBlocker` unsaved-changes guard | `npm test` 120 passed; `make studio-e2e` 9 passed |
| Flaky Studio tests (found while verifying) | Reproduced by running two suites in parallel: up to 6 failures, from 5 s test and 1 s wait budgets, plus one real test race (the list and editor pages share an h1 "Annotation"). Fixed with budgets (`testTimeout` 30 s, `asyncUtilTimeout` 10 s) and by waiting for an editor-only landmark. **6/6 runs green under parallel load** | `studio/vite.config.ts`, `src/test/setup.ts`, `Annotation.test.tsx` |
| T-049 | RFC 6238 TOTP core with the RFC 4226/6238 test vectors, skew and replay refusal. Seed storage needs authenticated encryption at rest; adding `cryptography` **was refused by the environment's permission policy** and was not worked around. ADR-0024 is Proposed | `tests/unit/test_totp.py` (9) |
| Docs fix | The documented resume command was wrong (`--resume` needs the run dir); corrected | ADR-0015, TASKS |

Tests:
- `pytest -q -p no:cacheprovider` → **342 passed** (83.1 s).
- `ruff` is clean.
- `mypy` → Success (101 files).
- Studio: typecheck clean, 120 tests passed, build OK, e2e **9 passed (38.2 s)**.
- `release check` → `production_ready: False (26/35)`, with P7 OK.

## Session 10 (2026-11-27): layout class collapse (T-052) and a clean type check (T-028)

The work is uncommitted.

| Item | Result | Evidence |
|---|---|---|
| Root cause of the RC1 `page_number` collapse | The model never learned the class: mean P inside the GT boxes is 0.08 (previous model 0.55), predicted on 3/27 pages. Data, config, loss code and checkpoint selection were ruled out. The class is **0.02% of foreground target pixels** with uniform CE weights, so learning it is trajectory-dependent | ADR-0015 amendment |
| Fix (opt-in) | `data.class_weighting: inverse_sqrt_frequency` with a cap, computed deterministically from the targets and recorded in provenance. The default `none` keeps configs reproducible | `tests/unit/test_layout_class_weights.py` |
| Controlled retraining | `configs/layout/weighted-r2.yaml` (RC1 recipe + weighting). **Paused at step 550/2805**: host memory pressure from unrelated workloads (≈30 GB swap, load 173) stalled MPS for 78 min. It was stopped with SIGINT, resume state was saved (`--resume <run dir>`), and no artifact was exported. **No result is claimed** | `artifacts/logs/layout-weighted-r2.log` |
| RC safety | RC activation now also requires no significant breakdown collapse (`block_on_collapse`, default true; it only makes activation stricter). Decisions record `blocked_by_collapse` | `activation_decision`, `tests/unit/test_release_candidate.py`, ADR-0019 amendment |
| T-028 | `mypy strataocr` → **no issues** (was 16). Annotation-only fixes; the hash-seed and synthetic reproducibility tests pass | – |

Tests:
- `pytest -q -p no:cacheprovider` → **333 passed** (121.7 s).
- `ruff` is clean.
- `mypy` → Success.

## Session 9 (2026-11-26): paired statistics for model comparison (T-053)

The work is uncommitted.

| Item | Result | Evidence |
|---|---|---|
| Report v2 | Every evaluator (recognition, detection, layout, classification, table) writes a per-sample **count-only** sidecar, with a deterministic gzip and its SHA-256 in the report. The rows come from the same counting code as the totals | `tests/unit/test_samples.py` (Hypothesis: rows sum to totals), `test_per_sample_sidecar_matches_report_totals` |
| Paired comparison | Seeded percentile bootstrap (2,000 resamples) on aligned sample ids decides better / worse / within noise, and reports the CI and p-value. Otherwise the labelled unpaired band is used. A metric with no estimate is `untested`. A collapsed breakdown group raises a warning. The CLI, API and Studio show the paired CI | `tests/unit/test_compare.py`, `tests/unit/test_samples.py`, `test_compare_api.py`, Studio `Evaluation.test.tsx` |
| Determinism check | Re-evaluating 10 reports reproduced **40/40** headline metrics exactly | `artifacts/logs/reeval-v2.sh`, `reeval-v2.log` |
| **Findings** | The RC1 classifier regression **is real** (paired CI [−0.100, −0.0125], p = 0.031); the unpaired band from session 8 had called it noise. **RC1 layout lost `page_number`** (0/27 found) while its overall F was within noise → T-052. Detector, layout overall and recognizer stay within noise | `benchmarks/reports/compare/README.md` |
| RC builds | The compare stage records the paired evidence and collapse warnings next to each decision (`state.json`, `report.md`). The replacement rule is unchanged | `strataocr/release/candidate.py` |

Tests:
- `pytest -q -p no:cacheprovider` → **329 passed** (151.5 s).
- `ruff` is clean.
- `mypy` reports 16 errors, all pre-existing.
- Studio: typecheck clean, 78 tests passed, build OK, e2e **9 passed (26.4 s)**.
- `release check` → `production_ready: False (26/35)`, with P7 docs OK.

## Session 8 (2026-11-26): evaluation comparison (T-021) and the noise finding

The work is uncommitted.

| Item | Result | Evidence |
|---|---|---|
| Comparison engine | Pairs reports only on byte-identical split annotations. A pair is **not comparable** (no verdict) when the methodology or sample counts differ. Per-task metric specs with direction; primary verdict = the RC replacement rule; breakdowns by language, layout or class; an approximate unpaired 95% noise band → `within_noise`. Reports only: nothing is recomputed, and unreadable reports are skipped | `strataocr/evaluation/compare.py`, `tests/unit/test_compare.py` |
| Interfaces | `GET /models/{f}/versions/{v}/evaluations` (summaries, never error samples), `GET /models/{f}/compare?a=&b=`, `strataocr models compare A B [--json]`, Studio Evaluation page (all roles with `models:read`) | `tests/integration/test_compare_api.py` (two really trained versions, real reports) |
| **Finding** | Every RC1 replacement decision was within sampling noise, including the classifier "regression" (−0.050, band ±0.058, 80 pages). The strict rule decides on noise near equality. Policy not changed (human decision) | `benchmarks/reports/compare/README.md` |
| Real-browser check (by me) | The built Studio, the real API, the real registry and a readonly key showed the detector comparison exactly as the CLI reports it, with the synthetic warning | session log |
| Studio (delegated, re-verified by me) | Selectors, comparison tables with noise badges, non-comparable reasons, breakdown, one-sided splits, honest empty states | `npm test` 77 passed; `make studio-e2e` 9 passed |

Tests:
- `pytest -q -p no:cacheprovider` → **321 passed** (87.2 s).
- `ruff` is clean.
- `mypy` reports 16 errors, all pre-existing.
- Studio: typecheck clean, 77 tests passed, build OK, e2e **9 passed (20.6 s)**.

## Session 7 (2026-11-26): annotation API, review workflow and fail-closed dataset export (T-035)

The work is uncommitted, so RC2 is still waiting for a commit.

| Item | Result | Evidence |
|---|---|---|
| Annotation content (untrusted input) | Strict `PageAnnotation` v1 (word, line and block regions, tables), with bounded counts, an 8 MB streamed body cap, finite in-page polygons with non-zero area, and allow-listed ids, languages and categories. Cells must tile the table grid exactly. Text is NFC, with whitespace canonicalized and checked by the **same `validate_label` rules as datasets**; scripts must be supported and must match the language. Anything that can be saved can be exported | `tests/unit/test_annotation_schema.py` (30) |
| History and concurrency | Append-only revisions stored on disk under generated ids, with SHA-256 verified on every read (tampering → `integrity_check_failed`). Each revision records change counts but never text. Optimistic concurrency (`base_revision`, otherwise 409); identical saves create no revision; revert writes a new revision | `tests/integration/test_annotations.py` |
| Review | draft → submitted → approved / rejected (a rejection needs a comment). Any edit resets the review. **Four-eyes rule:** nobody approves their own revision. Roles: write = reviewer, operator, admin; review = reviewer, admin; export = admin | same |
| Export | Admin-only background build of **approved** pages through the isolated render pool, at most 2,000 pages per export, into a `strata-pages-jsonl` archive. Contents: table cells as `t<k>-r..-c..-rs..-cs..` groups, `PROVENANCE.json` with every revision, author and approver, a deterministic `tar.gz` with SHA-256, and no original filenames. The manifest is `user_provided` with license **UNVERIFIED** and consent unknown, so `dataset validate` fails closed until a human records evidence. The build itself runs the validator: structure OK, license blocked | same, plus `docs/data-governance/import-workflow.md` |
| Deletion | Deleting a document deletes its annotations and every export that contains it, archives included; an export still being built is discarded | same |
| **Bug found by the Studio e2e and fixed** | Exports of pages prefilled from OCR results failed with `label_script_not_allowed`: the manifest declared only annotated languages, and save-time text rules were weaker than the dataset label rules. Fix: one shared rule set at save time, and the manifest now declares the scripts present (candidate languages are listed and labelled as such) | `test_prefilled_multiscript_export_passes_the_dataset_validator` |
| Studio (delegated, re-verified by me) | Annotation list and editor: overlay, region editing, drawing, vertex drag, read-only table grid, history and revert, workflow bar with four-eyes hint, admin exports panel with the "License UNVERIFIED" notice, authenticated download | `npm test` 68 passed; `make studio-e2e` 8 passed |
| **Bug fixed:** `polygon_iou` asymmetric on near-degenerate polygons (found by Hypothesis at session start) | Replaced `cv2.intersectConvexConvex` with exact float64 convex clipping. Compared with the old version on 20,000 realistic word-quad pairs: max difference 3.5e-6, 0 changed decisions at IoU 0.5 | `tests/property/test_properties.py` (pinned example) |

Tests:
- `pytest -q -p no:cacheprovider` → **315 passed** (109.8 s).
- `ruff` is clean.
- `mypy` reports 16 errors, all pre-existing.
- Studio: typecheck clean, `npm test` 68 passed, build OK, `make studio-e2e` → **8 passed (19.5 s)**.
- `release check` → `production_ready: False (26/35)`, with P7 docs OK.

## Session 6 (2026-11-26): users, sessions, CSRF and audit review (T-025, phase P16)

The work is uncommitted, so RC2 is still waiting for a commit.

| Item | Result | Evidence |
|---|---|---|
| Users | Workspace-scoped users with the four spec roles. Passwords are stored as scrypt hashes (N=2^14, r=8, p=1, random salt) under a length policy of 12–256 characters (NFKC). After 5 consecutive failures an account is locked for 15 min (both configurable). Unknown, disabled and locked accounts all get the same 401 and the same hashing cost | `strataocr/api/accounts.py`, `storage.py` migration 2, ADR-0021 |
| Browser sessions | 256-bit token in an `HttpOnly`, `SameSite=Strict`, `Secure` cookie with `Path=/api/v1`; only its hash is stored. Sessions expire after 30 min idle or 12 h. They are revoked on sign-out, password change or reset, role change, disable and re-login. The maintenance thread purges dead sessions, and **backups never contain sessions** (the snapshot is now self-contained, with no WAL) | `test_idle_and_absolute_expiry`, `test_backup_never_contains_browser_sessions` |
| CSRF | Synchronizer token (`X-CSRF-Token`) on every cookie-authenticated write, plus `Sec-Fetch-Site` and `Origin` checks, including on login. API-key header auth is exempt and takes precedence over the cookie | `test_session_identity_and_csrf_enforced_on_state_changes`, e2e journey 7 (in-page POST without token → 403) |
| User administration | `/admin/users` (create with a one-time password, role change, disable, reset) and CLI `admin create-user / list-users / reset-password / set-user`. The CLI never takes a password in argv. Admins can't change their own role, and no change may remove the last active admin (users and admin keys count). Everything is audited | `test_user_admin_roles_isolation_and_guards`, `test_cli_user_administration` |
| Audit review | Audit events now record the user actor. `/audit` has filters (action or prefix, actor, since/until; LIKE wildcards escaped) and a total count. Studio has an Audit page | `test_audit_records_user_actors_and_filters` |
| Studio (delegated, re-verified by me) | Password sign-in is the default, with API key as an alternative. The CSRF token is kept in memory only. Users and "Your account" pages; Audit page | `npm test` 58 passed; `make studio-e2e` 7 passed |
| Docs | ADR-0021, API reference (auth and endpoints), threat model (stale rows corrected), operations guide (first admin, proxy origins, incident playbook, backup sensitivity) | – |

Tests:
- `pytest -q -p no:cacheprovider` → **283 passed** (87.4 s).
- `ruff` is clean.
- `mypy` reports 16 errors, all pre-existing.
- Studio: `npm run typecheck` is clean; `npm test` → 58 passed; `npm run build` OK; `make studio-e2e` → **7 passed (10.0 s)**.
- `release check` → `production_ready: False (26/35)`, with P7 docs OK.

## Session 5 (2026-11-26): learned table structure (T-038) and checkpoint tie fix

The work is uncommitted, so RC2 is still waiting for a commit.

**Verdict (`release check`, main checkout, without `--run-tests`):** `production_ready: False (26/35 required gates)`. The new active table model passes its required safety gates M1–M3. Its quality gates are advisory, like the layout and classifier models.

| Item | Result | Evidence |
|---|---|---|
| StrataTableNet `strataocr-table-split@0.1.0+table-split-smoke-20261126-112006` | 3.35 M params, random init. 2,720 steps (40 epochs, 545 tables) on MPS in 26.9 min. Best validation cell F1 0.9646 at the last step, using v0.1 postprocessing. Status **candidate** and **active** | `artifacts/models/strataocr-table-split/…/provenance.json`, model card |
| Head to head, tables-v2-r2 **test** (101 tables), same evaluator | tables exact: **hybrid 0.980** / baseline 0.950 / learned 0.921. Cell F1 0.997 / 0.992 / 0.991. Span recall 1.0 / 0.909 / 0.836. Hybrid ≥ baseline on every subset; unruled is a tie (0.96) | `benchmarks/reports/tables-learned/report.md`, `test-split-head-to-head.json` |
| Postprocessing v0.2 (validation-only diagnosis) | v0.1 over-counted rows by exactly 1 (a frame response). Fix: drop a narrow, word-free edge band, and set `present_thr` 0.5. Validation row accuracy 0.595 → 1.0. **Disclosure:** the first test run (v0.1: learned 0.505 exact) was seen before the fix | report §disclosure, ADR-0020 |
| Pipeline integration | `PipelineConfig.table_reader` (`rules` / `learned` / `hybrid`, default hybrid **only when a table model is active**). The model ref is in `models.table`; `structure_version` names the reader. Verified end to end with `strataocr ocr image` on a test page | `tests/integration/test_pipeline.py::test_table_reader_routing` |
| Evaluation, release and ONNX | `strataocr evaluate` handles table artifacts and writes one report with learned, hybrid and baseline results. The RC orchestrator compares table models by hybrid cell F1, and `rc2.yaml` builds one. Release gates treat the family as optional. ONNX parity passes (≤ 1.8e-4) | `strataocr/evaluation/table_eval.py`, `onnx_parity.json` |
| Fix: best-checkpoint ties | RC1's classifier exported step 250 of 744, because validation saturated at 1.0 and the strict `>` kept the earliest step. Ties now go to the later step (detection-family and recognition trainers) | `tests/integration/test_resume.py::test_best_checkpoint_ties_prefer_later_step` |
| RC plan validation | Every committed `configs/release/*.yaml` must load: configs, families, metrics and datasets are checked | `tests/unit/test_release_candidate.py` |

| Ops: `strataocr models deactivate <family>` | An audited off switch for an optional model; the version stays registered. Before this, `rollback` was the only option, and it needs an archived stable version | `test_deactivate_switches_a_family_off_audited` |

Tests: `pytest -q -p no:cacheprovider` → **265 passed, 9 warnings** (79.4 s). `ruff` is clean. `mypy` reports 16 errors (was 20), all pre-existing (T-028) and none in the new modules. `release check` → P7 docs-check OK; `production_ready: False (26/35)`.

## Session 4 (2026-11-26): reproducible release-candidate build (RC1)

**Verdict (`release check --run-tests` inside RC1):** not production ready, **24/32 required gates** (was 22). The
active recognizer now passes M6 (not smoke) and M8 (clean commit). Remaining blockers:
- real-data evaluation (M5, P8)
- stable promotion (M7, a human decision)
- the old active detector (M6/M8)
- Docker build evidence (P6)

| Item | Result | Evidence |
|---|---|---|
| RC orchestrator `strataocr release build-rc` | Trains, evaluates and exports in a clean `git worktree` of HEAD. Resumable, with an evidence-based replacement rule. A dry run with a tiny plan passed every step; all RC models record the clean commit `8df84b2` although the main checkout was dirty | ADR-0019, `tests/unit/test_release_candidate.py` |
| RC1 build (3 h 12 min, M4/MPS) | 5 datasets regenerated with generator r2 (`*-r2` v0.2.0); 4 models trained; all ONNX parity checks passed; all promoted to **candidate** | `benchmarks/reports/rc1/report.md`, `state.json` |
| Replacement decisions (same r2 held-out split) | recognizer CER 0.0471 vs 0.0501 → **activated**; detector F 0.9740 vs 0.9759, layout F 0.948 vs 0.955, classifier 0.9375 vs 0.9875 → kept the previous active models | `benchmarks/reports/rc1/state.json` (`compare`) |
| RC1 pipeline (RC detector + recognizer + layout, r2 test splits) | words 0.830 on 10-language pages (11.8k words), 0.890 on English pages; reading order 0.972; tables 42/42 found, shape 0.929, cell text 0.801; fields F 0.630; 1.23 pages/s at load 4.4 | `benchmarks/reports/rc1/*.json` |
| T-034 Studio real-browser journeys (delegated, re-run by me) | **6 passed (18.2 s)** against the real API and models | `studio/e2e/`, `make studio-e2e` |
| T-042 recognizer v0.2 stem | −47% FLOPs (17.2 vs 32.2 GFLOPs, batch 8×512), same parameters and time axis. Accuracy A/B is planned in `configs/release/rc2.yaml` (not built) | `tests/model/test_recognizer_model.py` |
| T-046 persistent data-loader workers | One loader per run, with the epoch carried in sample keys. Found because RC1 layout stalled ~15 min at an epoch boundary while macOS `syspolicyd` assessed newly spawned workers | `tests/unit/test_persistent_loader.py` (2 real workers) |
| RC reuse of datasets | regeneration is skipped only when both the config hash and the generator-code id match. The crops generator id now includes the pages generator revision | `strataocr/release/candidate.py` |

Tests: `pytest -q` → **248 passed** (85.7 s). `ruff` clean. Studio: 35 unit tests and 6 e2e journeys passed.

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
