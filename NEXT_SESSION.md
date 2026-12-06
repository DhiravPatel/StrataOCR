# NEXT_SESSION

## Last completed (session 28, 2026-12-06)
- **Deployment proven on the current commit (`09df916`):**
  - bundles rebuilt;
  - container image rebuilt (P6 smoke passed);
  - `scripts/deploy_smoke.py` passed: offline install with no network, plus a compose OCR job with read-only models
    (P9 evidence refreshed);
  - colima stopped.
- **Layout speckle fix** (ADR-0015 am., T-091):
  - minimum region area 2 → 8 output pixels;
  - the active model's validation F improves on both datasets, and real book output is unchanged;
  - the 14-class mix model is now within margin on synthetic data, but real reading order is borderline worse, so it
    is still not activated.
- `release check --run-tests`: **34/37**, with P1 passing all 536 tests.

## Branch / working tree
`master` @ `09df916` plus **uncommitted** session-28 changes:
- `strataocr/layout/inference.py`, `strataocr/pipeline/ocr.py` (`layout_min_area`);
- tests and docs;
- the P6/P9 evidence JSON;
- new reports in `benchmarks/reports/real/{candidates,comparisons}`.

The user commits; do not commit or push.

## Next three actions
1. **T-090 (owner): real training text.** This is the main lever for real-page quality. Three synthetic experiments
   plateaued at about 0.319 real validation CER.
2. **Signed-bundle deployment** (ADR-0025):
   - sign the model bundle (`strataocr models bundle --sign-key <key>`, or `strataocr models sign-bundle`; keys come from `strataocr models keygen` — the smoke keys are in `dist/smoke-keys`);
   - run `deploy_smoke.py` with signatures enforced on a quiet host (colima; stop it afterwards);
   - the P9 detail then reads "signed bundles enforced".
3. **Layout:** the 14-class model's real reading order. Analyse which real books get worse with the mix model, on
   validation only, before another training run. The served model keeps 10 classes until it is at least as good.

## Outstanding decisions / inputs for the user
- Commit session 28.
- **T-090:** a source of real, licensed training pages, or annotators.
- **T-063:** quality targets for P10 (`configs/release/quality-targets.yaml`).
- **T-077:** spec v2 deviations (upper-case error codes; `readonly` export; AER as the Indic decision metric).
- Stable promotion (M7) only after P10 can pass.
