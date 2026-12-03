# NEXT_SESSION

## Last completed (session 23, 2026-12-03): RC5 activated; recognizer fixes for old Indic print (T-065, T-066)
- **RC5** (`artifacts/rc/rc5-6c255499`):
  - Its detector is bit-identical to the session-22 experiment `det-v4-book`.
  - Real validation check: −0.033 (better), so it was **activated**.
  - Official real test page CER **0.473 → 0.427**.
- **Recognizer error profile** (validation only): ml/te/ta read attached vowel signs and stacked conjuncts as the bare
  letter.
  - Real Malayalam books use the traditional orthography; real Telugu letterpress has a bracket-form ra-vattu.
  - Many Tamil books are oblique.
  - The v1 syllable generator gave the Tamil dot-above glyph two labels (anusvara U+0B82 and pulli).
- **Fixes (ADR-0008 amendment 2026-12-03):**
  - `inventory-v3`: Rachana; Mandali, Peddana, Suranna.
  - Synthetic options `oblique` and `syllables: v2`.
  - Dataset `crops-v4`.
  - Experiment recognizer `rec-v5-book`.
- **rec-v5-book results:**
  - Real validation 0.368 → 0.343.
  - **Real test 0.427 → 0.403** (CI95 [−0.030, −0.017]); 7 languages better, none worse.
  - Synthetic crops-v2-r2 0.0357 → 0.0326.
  - Trained from a dirty tree, so RC6 rebuilds it.

## Branch / working tree
`master` @ `6c25549` plus **uncommitted** session-23 changes. The user commits; do not commit or push.
Large local data (gitignored):
- `datasets/synthetic/strata-synth-crops-v4`;
- `assets/fonts` (5 new fonts; `make fonts` fetches them);
- `artifacts/models/strataocr-recognition-ctc/0.1.0+rec-v5-book-20261203-034210` (experiment, unregistered).

## Next three actions
1. **T-067 RC6**, after the user commits:
   `nohup caffeinate -i .venv/bin/strataocr release build-rc --plan configs/release/rc6.yaml > artifacts/logs/rc6-build.log 2>&1 &`
   - It takes about 1.5–2 h: crops-v4-r6 generation (about 5 min), 25.6k recognizer steps, and the real check.
   - Check `artifacts/rc/rc6-<commit>/report.md`: the real_evaluation verdict and the crops-v2-r2 decision
     (margin 0.01).
   - If activated, refresh the official reports: `evaluate-pages --split validation`, then `--split test` once.
     Then run `release check --run-tests`.
2. **T-062/T-066, continued, on validation only.**
   - ml is still 0.57 on test, and te/ta/en are about 0.46–0.52.
   - Next candidates: the Tamil invalid sequences (a vowel sign after an independent vowel, இி/அு), old Tamil
     ligatures (ணா/லை forms), and en display/poster type.
   - Re-run the error profile on validation (grapheme alignment, as in session 23) with the RC6 recognizer first.
3. Rebuild the bundles from a committed tree after RC6 (`make model-bundle offline-bundle`, `scripts/deploy_smoke.py`),
   so P9 ships the current models.

## Outstanding decisions / inputs for the user
- Commit the session-23 work, then RC6.
- **T-063: quality targets for P10** (`configs/release/quality-targets.yaml`); still blocks readiness on purpose.
- Stable promotion (M7) only after P10 can pass.
- Modern real documents (forms, receipts, invoices, photos) for evaluation.
