# NEXT_SESSION

## Last completed (session 24, 2026-12-03): spec v2 conformance, RC6 activated, deskew fixed (T-067…T-079)
- **Spec v2.0 conformance** (`REQUIREMENTS_TRACEABILITY.md` "Spec v2.0 requirement catalogue"):
  - aksara error rate (AER) in all reports;
  - ALTO v4 and hOCR exports;
  - multi-page TIFF;
  - confidence spans (result schema 1.1);
  - CLI exit codes 0–4;
  - evidence-based language status in `/capabilities`;
  - perceptual near-duplicate check in the dataset validator.
- **RC6** (`artifacts/rc/rc6-5ce7853c`):
  - Its recognizer is bit-identical to `rec-v5-book`.
  - Real validation check −0.025 (better), so it was **activated**.
  - Official real test page CER **0.427 → 0.403** (AER 0.481).
- **Rotation robustness** (validation): the old deskew never worked on real pages. Detected word boxes on tilted
  pages are axis-aligned, so the median box angle was 0.
- **ADR-0027 deskew** (word-centre projection profile; deskew before orientation):
  - ±7.5° CER 0.50 → 0.365;
  - ±15° CER 0.85 → 0.375 (unrotated 0.342);
  - unrotated pages, real test and synthetic E2E unchanged.

## Branch / working tree
`master` @ `5ce7853` plus **uncommitted** session-24 changes. The spec file
`docs/StrataOCR_Master_Engineering_Specification.md` holds the owner's own v2.0 rewrite. The user commits; do not
commit or push.

New report files to commit: `benchmarks/reports/real/robustness/` (rotated reports before and after ADR-0027, ~1.3M) and `benchmarks/reports/real/comparisons/{rotation,deskew-v2}-*.json`.

## Next three actions
1. **T-062/T-066, continued, on validation only.**
   - Real test is still ml 0.57, en 0.52, te 0.49, ta 0.46.
   - Re-run the grapheme-aligned error profile on validation with the RC6 recognizer first.
   - Candidates:
     - Tamil invalid sequences (a vowel sign after an independent vowel);
     - old Tamil ligatures (ணா/லை forms);
     - en display/poster type.
2. **T-076 layout classes** footer, footnote, signature and stamp (REQ-LAY-001):
   - a synthetic generator opt-in option with its own RNG stream (ADR-0008 byte-reproducibility; HEAD-vs-new
     identical pages for existing configs);
   - then a layout retrain and an RC.
   - Other T-076 gaps: script ID CNN and n-gram language ID; profiles `fast/balanced/accurate`; LM fusion; per-page
     retry.
3. **Rebuild the bundles** from a committed tree (`make model-bundle offline-bundle`, `scripts/deploy_smoke.py`), so P9
   ships the RC6 recognizer and the ADR-0027 pipeline.
   - Optional: train the detector with rotated words (ADR-0027 alternatives), judged on the rotated validation
     reports.

## Outstanding decisions / inputs for the user
- Commit the session-24 work.
- **T-063: quality targets for P10** (`configs/release/quality-targets.yaml`). These still block readiness on purpose.
- **T-077 spec v2 deviations:**
  - upper-case error codes (§16.2) vs the ADR-0010 lower-case codes;
  - `readonly` export permission (§16.1);
  - AER as the decision metric for Indic (§13.1).
- Stable promotion (M7) only after P10 can pass.
- Modern real documents (forms, receipts, invoices, photos) for evaluation.
