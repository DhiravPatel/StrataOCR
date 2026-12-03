# NEXT_SESSION

## Last completed (session 22, 2026-12-02): RC4 activated; detector fragmentation fixed in training data (T-062, T-064)
- **RC4** (`artifacts/rc/rc4-b6cbe48c`):
  - Its recognizer is bit-identical to the session-21 experiment.
  - Real validation check: −0.088 (better), so it was **activated**.
  - Official real test page CER **0.535 → 0.473**.
- **Detector-side analysis** (validation only): letterpress Malayalam and Telugu words were split into fragments.
  - A geometric merge (`word_merge_gap`) was **rejected**: it joined real words and made hi/mr/kn worse.
  - Fix: letter-spaced book-print training pages (`pages-v3-book`) → experiment detector `det-v4-book`.
  - Real validation 0.401 → 0.368. **Real test 0.473 → 0.427** (CI95 [−0.078, −0.023]), none worse.
  - Synthetic pages-r2 F 0.974 → 0.990.
  - Trained from a dirty tree, so RC5 rebuilds it.
- New tools:
  - `evaluate-pages --set key=value` (pipeline-option experiments);
  - detection `data.extra_train_manifests`;
  - synthetic `letter_spacing`.

## Branch / working tree
`master` @ `b6cbe48` plus **uncommitted** session-22 changes. The user commits; do not commit or push.
Large local data (gitignored):
- `datasets/synthetic/strata-synth-pages-v3-book`;
- `artifacts/models/strataocr-detection-seg/0.1.0+det-v4-book-20261202-074326` (experiment, unregistered).

## Next three actions
1. **T-065 RC5**, after the user commits:
   `nohup caffeinate -i .venv/bin/strataocr release build-rc --plan configs/release/rc5.yaml > artifacts/logs/rc5-build.log 2>&1 &`
   - It takes about 1 h: pages-v3-book-r5 generation (5 min), 4k detector steps, real check.
   - Check `artifacts/rc/rc5-<commit>/report.md`: the real_evaluation verdict and the pages-r2 decision.
   - If activated, refresh the official reports: `evaluate-pages --split validation`, then `--split test` once. Then
     run `release check --run-tests`.
2. **T-062, continued, on validation only.** Remaining CER above 0.5 on test: ml 0.61, en 0.55, ta 0.53, te 0.52.
   - Recognizer side: letter-spaced crops (`crops` configs accept `letter_spacing`) and old Malayalam orthography.
   - en: posters and display type.
   - Re-check `word_merge_gap` once the RC5 detector is active (`--set`).
3. Rebuild the bundles from a committed tree after RC5 (`make model-bundle offline-bundle`, `scripts/deploy_smoke.py`),
   so P9 ships the current models.

## Outstanding decisions / inputs for the user
- Commit the session-22 work, then RC5.
- **T-063: quality targets for P10** (`configs/release/quality-targets.yaml`); still blocks readiness on purpose.
- Stable promotion (M7) only after P10 can pass.
- Modern real documents (forms, receipts, invoices, photos) for evaluation.
