# NEXT_SESSION

## Session 42 (2026-12-22/23)
- **RC10 is live**: real validation 0.1011; **real test, read once: 0.1702** (RC8 0.2369), word recall 0.692.
  Calibration `57db82d0f1deba86` (fitted before ADR-0043; refit with the margin before RC11 trains).
- **Round 2 of real words** (T-109): 12,108 pages, ~785,000 crops; `rec-v18-real2` 0.1011 → **0.0959** with the new
  page-direction margin (T-110, ADR-0043), eight languages better, none worse.
- **RC11 recognizer live** via `release decide --rule real_first` (ADR-0044): real validation **0.0959**. The RC11
  partner (−0.0096 more on real) is kept back by the 0.01 synthetic margin: owner decision.
  Real test (read once) 0.1702 → **0.1658**, word recall 0.703; calibration `642a902766620823` (test ECE 0.032).
  Test en 0.42 and ta 0.31 come from a few pages (wide CIs); look for the cause on validation, never tune on test.
- The aligner now skips only quarter-turned pages (1,360 deskewed pages were dropped in round 2): rerun it for round 3.
- Delete after RC11: round-1 pages and words (`strata-train-wikisource`, `strata-train-words`).

## Session 41 (2026-12-20/21)
- **Real training words** (T-090, T-108, ADR-0042): 4,028 public-domain Wikisource pages, 279,068 labelled word crops.
  `rec-v17-real`: real validation page CER **0.1381 → 0.1011**, word recall 0.670 → 0.762, all ten languages better.
  Not served yet; test split not read.
- **RC9 partner is live** (activated by the build): with the language model 0.1554 → 0.1381. Calibration refit
  (`ea439c7c8609c856`, validation ECE 0.256 → 0.031).
- **Next:** owner commits; `nohup caffeinate -i .venv/bin/strataocr release build-rc --plan configs/release/rc10.yaml >
  artifacts/logs/rc10-build.log 2>&1 &` (needs `datasets/real/strata-train-words` and the r9 crop sets); after
  activation refit the calibration, read test once, refresh the deployment.
- **Round 2** (T-109): download running (`artifacts/logs/run-import-train2.sh`, out `strata-train-wikisource-r2`);
  then `artifacts/logs/run-r2.sh` (log `r2.log`) aligns with the served reader, trains `rec-v18-real2` and
  `rec-v18-partner` and compares each with the served pipeline on real validation. The winners still need an RC.
- Keep `strata-train-words`, the round-1 pages and the r9 crop sets until RC10 is built; delete afterwards.

## Last completed (session 40, 2026-12-19/20)
- **Owner's target: 1 % errors, 100 % of words.** Error breakdown in ADR-0041.
- **Word language model** (T-105, ADR-0040): on by default. Real validation page CER 0.1765 → **0.1554**.
- **Partner recognizer** (T-106, ADR-0041): with `rec-v15-vocab` as partner **0.1405**, word recall 0.666. Not served yet.
- **`rec-v16-partner`** (T-107), trained with old print, is the better partner: **0.1381**, word recall 0.670.
- **Next:** owner commits; build RC9 (`configs/release/rc9.yaml`; it needs `strata-synth-lines-multiscript-smoke`, which is
  generated); refit the calibration; measure speed and profiles; read the test split once; refresh the deployment.
  Then: extra and missing text on pages (about 25 % of the remaining errors).
- The page-direction check turned one 1689 page upside down with the new recognizer; keep RC8 for page direction.
- All generated crop datasets and the downloads were deleted. Word lists can be rebuilt from the sources in
  `strataocr/synthetic/lexicon/words/README.md`.
- `pytest tests/unit` → 529 passed, 2 skipped.

## Session 39 (2026-12-19)
- **T-103 finished: the old-print recognizer is rejected** (ADR-0038). Real validation page CER +0.0007
  [−0.0022, +0.0036]; Telugu better, Gujarati and Bengali worse. **RC8 stays live**, no RC9, test split not read.
- Generated datasets were deleted after the run (owner's standing request). `datasets/synthetic/` is empty: regenerate
  what a job needs from `configs/synthetic/`. The real evaluation set is intact.
- `make test-unit` -> 510 passed, 2 skipped (they need `strata-synth-layout-r2`). No product code changed.

## Session 37 (2026-12-09)
- **RC8 recognizer is live** (T-101 done, ADR-0037 amendment): built from clean `c9aff73`, weights identical to the
  experiment. **Real test page CER 0.356 → 0.237**, word recall 0.290 → 0.502, all ten languages better (test read once).
  The model's own gain, with the clean-up on both sides: −0.1157 [−0.1338, −0.0977].
- **Error analysis of RC8** on real validation (ADR-0037 amendment). From it, **joined dandas** (T-102, `attach_dandas`,
  on): Hindi and Bengali books print a space before the danda. Test (read once) 0.2369 → **0.2365**,
  −0.0005 [−0.0008, −0.0002]. Also found: old spellings never in training and faint old Gujarati marks (T-103).
- Calibration refit twice (last `3b1198c88483b759`, test ECE 0.039); profiles: fast 0.180 / 0.238, balanced
  0.176 / 0.236, accurate 0.172 / 0.231 (validation / test).
- Crop padding and detector input size re-checked with RC8: the served 0.15 and 1280 stay best.
- `make test-unit` → **502 passed** (baseline 493); ruff and mypy clean.
- Container image rebuilt and deployment smoke re-run with signed bundles (gates P6, P9), Linux aarch64.
- Detector input size swept on validation (1024–1536): the served 1280 is best; not changed. Low-resolution pages
  (960 px) are the native scans: no sharper copies exist.
- `strataocr release check --run-tests` → P1 pass (**703 tests**), **34/37**; only M7 ×2 and P10 fail among required gates (owner decisions) (`artifacts/logs/release-check-s37.log`).

## Session 36 (2026-12-09)
- **Varied training words** (T-101, ADR-0037): about two thirds of the old training words came from 50-word lists. With
  varied words and longer training, real validation page CER is 0.302 → **0.177**, word recall 0.332 → 0.546, and all ten
  languages are better. The recognizer `rec-v13-text3` is **not served**: rebuild it as RC8. Test split not read.
- **Word clean-up** (`pipeline/cleanup.py`, on by default): dandas, split vowel signs, ornament noise. The RC7 calibration
  was refit for it (`367559043bc91057`).
- Page direction, synthetic rotation test with the new recognizer: 158 of 160 (RC7 159). Illustrated posters can still be turned wrongly.
- RC builds: a training step may run for 24 hours (was 4).
- `make test-unit` → **493 passed** (baseline 435); `make test-model` → **20 passed**; ruff, mypy and docs check clean.
- `strataocr release check --run-tests` → P1 pass (**694 tests**), **34/37**; only M7 ×2 and P10 fail among required gates (owner decisions) (`artifacts/logs/release-check-s36.log`).

## Session 35 (2026-12-08)
- **Text stored in digital PDFs** (T-100, ADR-0036): read in the PDF child process, checked against the page and the
  OCR result, and reported separately as `Page.pdf_text_layer` (schema 1.5). New export `best_txt`; new Studio tab.
  The OCR output and the calibration are unchanged.
- `scripts/pdf_text_eval.py`: 25 of 30 test PDFs accepted, all with 100 % exact words. The threshold was set on the same
  PDFs, and PDFs from real use are not measured.
- `make test-unit` → **435 passed** (baseline 405); `make test-model` → **20 passed**; Studio `npm test` → 149 passed,
  build OK; ruff, mypy and docs check clean.
- `strataocr release check --run-tests` → P1 pass (**636 tests**), **34/37**; only M7 ×2 and P10 fail among required gates (owner decisions) (`artifacts/logs/release-check-s35.log`).

## Session 34 (2026-12-08)
- **RC7 recognizer is live** (ADR-0034): real test page CER 0.369 → **0.356**, word recall 0.257 → 0.290, no language
  worse. Calibration refit; profiles re-measured.
- **Deployment refreshed** from `e0310a8` with signed bundles enforced (gates P6, P9). Linux aarch64 only.
- Sturdier line grouping was tried on real validation: within noise, not adopted.
- `strataocr release check --run-tests` → P1 pass (**599 tests**), P6 and P9 pass with 2026-12-08 evidence, **34/37**; only M7 ×2 and P10 fail among required gates (owner decisions) (`artifacts/logs/release-check-s34.log`).

## Session 33 (2026-12-08)
- **Better recognizer, ready for RC7** (T-099, ADR-0034): the RC6 recipe with undistorted tall training crops. Real
  validation page CER 0.316 → **0.302**, word recall 0.300 → 0.332, no language worse. Not served yet; test not read.
- **Sideways text** (T-097, ADR-0035): reading is opt-in (`vertical_min_aspect`, off). Two retrained detectors were
  rejected on real pages (Punjabi worse). RC5 stays.
- `make test-unit` → **405 passed** (baseline 392); `make test-model` → **20 passed**; ruff, mypy, Studio typecheck clean.
- `strataocr release check --run-tests` → P1 pass (**599 tests**), **34/37**; only M7 ×2 and P10 fail among required gates (owner decisions) (`artifacts/logs/release-check-s33.log`).

## Session 32 (2026-12-07)
- **Hybrid aksara tokenizer** (spec §3.3, T-098, ADR-0033): implemented and trained, and the **model was rejected**.
  Real validation page CER 0.3160 → 0.5045, all ten languages worse; the test split was not read. The served pipeline
  is unchanged. Do not retry without real training text (T-090).
- `make test-unit` → **392 passed** (baseline 386); `make test-model` → **20 passed**; ruff and mypy clean; `strataocr release check --run-tests` → P1 pass (**585 tests**), **34/37**; only M7 ×2 and P10 fail among required gates (owner decisions) (`artifacts/logs/release-check-s32.log`).

## Session 31 (2026-12-07)
- **Tall words read upright** (ADR-0032, T-096):
  - word boxes taller than wide (9 % of real words, 20 % in Hindi) were stretched sideways before recognition, and
    now are not;
  - real test page CER 0.370736 → **0.369482**, −0.0013 [−0.0018, −0.0007], with 6 languages better and none worse;
  - the calibration was refit (test ECE 0.032).
- `CropsConfig.upright_tall_words` makes training crops match serving. **Set it for the next recognizer data.**
- T-085 closed: the served layout model has 14 classes.
- Vertical text is not detected at all (T-097, new).
- Earlier in this stretch (session 30): region merging (ADR-0031), the 14-class layout model activated, and real test
  CER 0.3827 → 0.3707.
- Profiles re-measured (real validation / test page CER): fast 0.319 / 0.370, balanced 0.316 / 0.369, accurate 0.311 / 0.364 (`benchmarks/reports/real/profiles/*-s31-*.json`; `docs/api/README.md`).
- `strataocr release check --run-tests` → P1 pass (**579 tests**), **34/37**; only M7 ×2 and P10 fail (owner decisions) (`artifacts/logs/release-check-s31.log`).

## Branch / working tree
`master` @ `d4e24d3` (session 38, committed by the user) plus **uncommitted** session 39: docs and the two T-103 reports.
The deployment in `dist/` and the docker image are from `e7c592a`; nothing served has changed since.

Registry state is not in git (`artifacts/registry.sqlite`). To undo the RC8 activation:
`strataocr models activate 0.1.0+rc7-recognizer-20261208-063357`.

Disk: check free space before a recognizer experiment or RC build (about 4 GB of crops).

The user commits; do not commit or push.

## Next three actions
1. **Measure run-to-run variation** before more recognizer experiments: one recipe, two or three seeds, on real
   validation. Per-language changes of about 0.01 cannot be judged without it (Bengali moved 0.009 with no change to its data).
2. Other RC8 errors from the analysis: Bengali `।`/`খ`/`ূ`; straight quotes in references versus curly quotes in print
   (a metric question, needs an ADR before any change); Malayalam `ൾ` read as `ം`.
3. **T-090 (owner): a first use case with real pages**, 50–100 with correct text to measure. Also real digital PDFs.

Notes:
- The API server started earlier on port 8765 runs pre-session-29 code. Restart it to serve sessions 29–38 and RC8.

## Outstanding decisions / inputs for the user
- Commit session 39.
- Real annotated newspaper/journal pages (T-040), needed to measure and train for that use case.
- **T-063:** quality targets for P10 (`configs/release/quality-targets.yaml`).
- **T-077:** spec v2 deviations (upper-case error codes; `readonly` export; AER as the Indic decision metric).
- Stable promotion (M7) only after P10 can pass.
