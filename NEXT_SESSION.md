# NEXT_SESSION

## Last completed (session 29, 2026-12-07)
- **Multi-column reading order** (ADR-0030, T-093):
  - narrow-gutter split, column order in paragraph regions, column gap 0.5 and a topological fallback, all on by default;
  - real validation within noise with no language worse; synthetic journal and newspaper order better.
- **Calibration fix** (T-094): `calibrated_confidence` had been silently off since session 28; it works again, and a
  test now catches the cause.
- **Newspaper/journal synthetic pages** and dataset strata-synth-layout-v3 (T-092).
- **Layout model `0.1.0+layout-v3-mix-20261206-170514`:**
  - much better on newspaper/journal pages (layout-v3 test F 0.290 → 0.616);
  - worse on real books for en, pa and te, and synthetic newspaper order within articles is 0.890 → 0.846;
  - registered experimental, **not activated**; usable per run with `--layout` (new on `ocr image/pdf` and `batch`).
- `strataocr release check --run-tests` → P1 pass (**559 tests**), **34/37**; only M7 ×2 and P10 fail, all owner decisions (`artifacts/logs/release-check-s29.log`).

## Branch / working tree
`master` @ `5802d6c` plus **uncommitted** session-29 changes:
- `strataocr/pipeline/{reading_order,ocr,calibration}.py`, `strataocr/synthetic/pages.py`,
  `strataocr/evaluation/e2e_eval.py`, `strataocr/cli/main.py`;
- configs `configs/synthetic/layout-v3.yaml` and `configs/layout/v3-mix.yaml`, plus `scripts/columns_order_eval.py`;
- tests and docs (ADR-0030);
- reports in `benchmarks/reports/{columns,layout-v3-mix,real}`.

The user commits; do not commit or push.

## Next three actions
1. **T-090 (owner): real training text.** This is still the main lever for real-page quality.
2. **Layout on real pages:**
   - The v3-mix model over-fragments real book pages (validation diagnosis in ADR-0030). Before another training run,
     either get real layout annotations (T-040; newspapers are needed to *measure* that use case), or add book-like
     pages to the v3 mix and penalise small paragraph splits.
   - Then judge the new model the same way: layout-r2/v2 validation, real validation paired, newspaper within-article
     order.
3. **Signed-bundle deployment** (ADR-0025): sign the model bundle, then run `deploy_smoke.py` with signatures enforced
   on a quiet host (colima; stop it afterwards).

Notes:
- The API server started earlier on port 8765 runs pre-session-29 code. Restart it to serve the column handling.
- Tiny false `figure` regions remain; a per-class minimum area is a possible follow-up.

## Outstanding decisions / inputs for the user
- Commit session 29.
- Real annotated newspaper/journal pages (T-040), needed to measure and train for that use case.
- **T-090:** a source of real, licensed training pages, or annotators.
- **T-063:** quality targets for P10 (`configs/release/quality-targets.yaml`).
- **T-077:** spec v2 deviations (upper-case error codes; `readonly` export; AER as the Indic decision metric).
- Stable promotion (M7) only after P10 can pass.
