# NEXT_SESSION

## Last completed (session 27, 2026-12-05/06)
- **Bundles rebuilt** from the clean commit `26ea606`. The model bundle includes the recognizer's calibration file.
- **14-class layout, second run (v2-mix): not activated.** On the 10-class held-out validation it scores 0.930 against
  0.954, and the `list` class collapses. The served layout model keeps 10 classes.
- **Typography experiment, rejected:**
  - what was added: inventory-v4 (17 OFL book faces, IM Fell with the long s), a `long_s` page option, vocabulary v2,
    crops-v6;
  - rec-v8-type is within noise overall, with kn and gu worse.
- **Conclusion:** three synthetic-data recognizer experiments (v6, v7, v8) left real validation at about 0.319.
  Synthetic data has plateaued for real books.
- `release check --run-tests`: **34/37**, with P1 passing all 535 tests.

## Branch / working tree
`master` @ `26ea606` plus **uncommitted** session-27 changes. The user commits; do not commit or push.

New files:
- `configs/fonts/inventory-v4.yaml`, `configs/recognition/{vocab-v2.json,v8-type.yaml}`,
  `configs/synthetic/crops-v6.yaml`, `configs/layout/v2-mix.yaml`;
- reports in `benchmarks/reports/layout-v2-mix/` and `benchmarks/reports/real/comparisons/`.

Local and gitignored:
- the fonts in `assets/fonts` (`make fonts` fetches them);
- `datasets/synthetic/strata-synth-crops-v6`;
- the experiment models.

## Next three actions
1. **T-090 (owner): real training text.** This is the main lever for real-page quality. Options:
   - a licensed corpus of page images with transcriptions (verify the licence; manifest for training-commercial);
   - pages annotated in the Studio (ADR-0022 export, then `dataset validate`).
   - Never the Wikisource evaluation set.
   - Then retrain, judged on real validation.
2. **Layout:** fix the `list` collapse (class weighting or schedule, on validation) before adding classes again. Then
   build a layout RC with `real_evaluation`.
3. **Deployment:** run `make deploy-smoke` with colima on a quiet host, so P9 proves the 26ea606 bundles. Stop colima
   afterwards.

## Outstanding decisions / inputs for the user
- Commit session 27.
- **T-090:** a source of real, licensed training pages, or annotators.
- **T-063:** quality targets for P10 (`configs/release/quality-targets.yaml`).
- **T-077:** spec v2 deviations (upper-case error codes; `readonly` export; AER as the Indic decision metric).
- Stable promotion (M7) only after P10 can pass.
