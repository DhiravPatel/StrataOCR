# NEXT_SESSION

## Last completed (session 33, 2026-12-08)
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
`master` @ `8e37869` plus **uncommitted** session-30, 31, 32 and 33 changes:
- `strataocr/pipeline/{reading_order,ocr,calibration}.py`, `strataocr/synthetic/crops.py`,
  `scripts/columns_order_eval.py`;
- tests: `test_region_merge.py`, `test_tall_words.py`, plus additions to `test_pipeline.py` and
  `test_crops_and_concat.py`;
- docs: ADR-0031, ADR-0032, and amendments to ADR-0015, ADR-0029 and ADR-0030; `docs/api/README.md`;
- session 32: `strataocr/recognition/{tokenizer,decode,inference}.py`, `strataocr/training/{config,data,recognition}.py`,
  `scripts/{build_aksara_vocab,aksara_coverage_eval}.py`, `configs/recognition/{v9-aksara.yaml,vocab-hybrid-v1*.json}`,
  `test_hybrid_tokenizer.py`, ADR-0033;
- session 33: `strataocr/pipeline/{vertical,ocr,schema,calibration}.py`, `strataocr/synthetic/pages.py`,
  `strataocr/training/detection.py`, `scripts/{vertical_text_eval,orientation_eval}.py`, `configs/release/rc7.yaml`,
  `configs/synthetic/{crops-v*-upright,pages-v4-vertical}.yaml`, `configs/recognition/v10-upright.yaml`,
  `configs/detection/v5{,b}-vertical.yaml`, `test_vertical_text.py`, `test_dataset_config_hash.py`, ADR-0034, ADR-0035;
- reports in `benchmarks/reports/{real,columns}` and `benchmarks/reports/aksara-coverage-v9-validation.json`.

Registry state is not in git (`artifacts/registry.sqlite`): the layout activation and the calibration file next to
the recognizer. To undo the layout activation: `strataocr models activate 0.1.0+layout-smoke-20261125-145502`.

The user commits; do not commit or push.

## Next three actions
1. **RC7 (after the owner commits sessions 30–33):**
   - `nohup caffeinate -i .venv/bin/strataocr release build-rc --plan configs/release/rc7.yaml > artifacts/logs/rc7-build.log 2>&1 &`
     (Mac plugged in, lid open);
   - if it is activated: `strataocr calibrate --manifest datasets/real/strata-real-wikisource/manifest.yaml --split
     validation --check-split test`, re-measure the profiles, and read the real test split once.
2. **Deployment refresh (after RC7):** rebuild the bundles and the container image from the clean commit, then run
   `deploy_smoke.py`, with signed bundles enforced if possible (ADR-0025). Use colima on a quiet host and stop it
   afterwards. The P6/P9 evidence refers to the session-28 commit.
3. **T-090 (owner): real training text.** Recognition still dominates the error. Always set `upright_tall_words: true`
   in new crops configs (ADR-0034).

Notes:
- The API server started earlier on port 8765 runs pre-session-29 code. Restart it to serve sessions 29–33.

## Outstanding decisions / inputs for the user
- Commit sessions 30, 31, 32 and 33.
- Real annotated newspaper/journal pages (T-040), needed to measure and train for that use case.
- **T-090:** a source of real, licensed training pages, or annotators.
- **T-063:** quality targets for P10 (`configs/release/quality-targets.yaml`).
- **T-077:** spec v2 deviations (upper-case error codes; `readonly` export; AER as the Indic decision metric).
- Stable promotion (M7) only after P10 can pass.
