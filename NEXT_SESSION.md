# NEXT_SESSION

## Last completed (session 26, 2026-12-04/05): calibration, Latin prior, text dedup, layout classes, recognizer experiments
- **Word confidence calibration** (ADR-0029):
  - `strataocr calibrate` fits on real validation and checks on test;
  - `calibrated_confidence` (schema 1.3) is filled only for the exact served configuration;
  - test ECE 0.48 → 0.03.
- **Latin page prior** (ADR-0005 am. 3, default 0.97): en validation −0.003; test within noise. Official real test
  CER is **0.3827**.
- **Near-duplicate text across splits** in the dataset validator (MinHash; ADR-0007 am.).
- **Layout classes footer/footnote/signature/stamp:**
  - generator option, dataset, 14-class training, exports and Studio are done;
  - the first model is not activated (10-class regression);
  - the second run (`v2-mix`): training in the background (`artifacts/logs/train-layout-v2-mix.log`); evaluation queued (`artifacts/logs/layout-mix-eval.log`).
- **Recognizer experiments rejected:**
  - v6: crop padding matched to serving;
  - v7: input height 64.
  - The gap is typography/orthography, not geometry.
- `evaluate-pages --layout` added.

## Branch / working tree
`master` @ `99c0b2a` plus **uncommitted** session-25 **and** session-26 changes. The user commits; do not commit or
push.

New files to commit:
- ADR-0029;
- `configs/synthetic/{crops-v5,layout-v2}.yaml`, `configs/recognition/{v6-pad,v7-h64}.yaml`,
  `configs/layout/{v2,v2-mix}.yaml`;
- `strataocr/pipeline/calibration.py`, `strataocr/evaluation/calibration_eval.py`;
- the tests;
- reports under `benchmarks/reports/{layout-v2,real/calibration,real/comparisons,real/candidates}`.

Gitignored, local:
- `datasets/synthetic/strata-synth-{crops-v5,layout-v2}`;
- the experiment models;
- the installed calibration under the RC6 recognizer's `calibration/` directory.
  - It is an artifact file. It is rebuilt with `strataocr calibrate --manifest
    datasets/real/strata-real-wikisource/manifest.yaml --split validation --check-split test`.

## Next three actions
1. **Commit**, then rebuild the bundles (`make model-bundle offline-bundle PLATFORM=linux-aarch64`).
   - Then `make deploy-smoke` with colima, so P9 ships the ADR-0027/28/29 pipeline.
   - The model bundle copies and checksums the whole active artifact directory, so the recognizer's `calibration/`
     file ships with it (`strataocr/registry/bundle.py`).
2. **Layout:** read `artifacts/logs/layout-mix-eval.log` and `benchmarks/reports/layout-v2-mix/`.
   - Compare on the validation splits: mix vs the active model on layout-r2 (within the 0.02 margin?) and on
     layout-v2 (the new classes).
   - Check real reading order: `comparisons/layout-v2-mix-validation.json`, which must not be worse.
   - If it passes, add a layout RC plan with `real_evaluation`, and test once.
   - Rerun `strataocr release check --run-tests`.
3. **Recognizer data, judged on real validation:**
   - typography and orthography variety is the lever (v6/v7 showed geometry is not);
   - candidates: more Indic book/DTP faces under OFL; old English print with long s (needs vocabulary v2); Tamil stem
     confusions (ந்→த், எ→ள).
   - Then an RC, followed by `strataocr calibrate` again: a new recognizer turns calibration off until refitted.

## Outstanding decisions / inputs for the user
- Commit sessions 25 and 26.
- **T-063: quality targets for P10** (`configs/release/quality-targets.yaml`). These still block readiness on purpose.
- **T-077 spec v2 deviations:** upper-case error codes; `readonly` export; AER as the Indic decision metric.
- Stable promotion (M7) only after P10 can pass.
- Modern real documents (forms, receipts, invoices, photos) for evaluation and calibration.
