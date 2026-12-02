# NEXT_SESSION

## Last completed (session 21, 2026-12-02): first real-data improvements (T-062)
- **Page-level script prior** (on by default): real test page CER 0.544 → **0.535**, paired CI95 [−0.011, −0.007].
- **Book-print synthetic data and a v4 recognizer.**
  - Serif and letterpress-style OFL fonts (`inventory-v2`), plus print effects (`crops-v3`).
  - The recognizer `rec-v4-book` reaches real test CER **0.473** (vs 0.535, CI95 [−0.090, −0.039]): 7 languages
    better, none worse.
  - Synthetic CER improved too.
  - It is an **experiment** artifact (dirty tree, not registered): RC4 rebuilds it cleanly.
- New tools:
  - `evaluate-pages --recognizer/--detector/--label/--out-dir`;
  - `compare-pages` (paired over books);
  - RC plan `real_evaluation`: no activation if significantly worse on the real validation split.

## Branch / working tree
`master` @ `4dcafde` plus **uncommitted** session-21 changes. The user commits; do not commit or push.
Large local data (gitignored):
- `datasets/synthetic/strata-synth-crops-v3`;
- `artifacts/models/strataocr-recognition-ctc/0.1.0+rec-v4-book-20261201-174934` (experiment, unregistered);
- the new fonts in `assets/fonts` (`make fonts` fetches every inventory).

## Next three actions
1. **T-064 RC4**, after the user commits:
   `nohup caffeinate -i .venv/bin/strataocr release build-rc --plan configs/release/rc4.yaml > artifacts/logs/rc4-build.log 2>&1 &`
   - It takes about 1.5–2 h: crops-v3-r4 generation plus 19k steps.
   - Check `artifacts/rc/rc4-<commit>/report.md`: the `real_evaluation` verdict, then the synthetic decisions.
   - If activated, run `evaluate-pages --split test` once to refresh the official reports (used by P8/P10), then
     `release check --run-tests`.
2. **T-062, continued, on validation only.**
   - The remaining errors are ml/ta/te/en.
   - en: posters and display type; ta/ml: old orthography and conjunct forms.
   - Detector-side checks have not been done yet: word recall on dense pages, verse and tables of contents.
3. Rebuild the bundles from a committed tree (`make model-bundle offline-bundle`, `scripts/deploy_smoke.py`), so P9
   ships the current models.

## Outstanding decisions / inputs for the user
- Commit the session-21 work, then RC4.
- **T-063: quality targets for P10** (`configs/release/quality-targets.yaml`); still blocks readiness on purpose.
- Stable promotion (M7) only after P10 can pass.
- Modern real documents (forms, receipts, invoices, photos) for evaluation.
