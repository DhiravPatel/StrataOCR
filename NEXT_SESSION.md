# NEXT_SESSION

## Last completed (session 17, 2026-12-01)
- **RC3 build running** (detached) from commit `f0eb82b`: detector done (fresh, 814 s), recognizer next, then layout,
  classifier, table, comparison, pipeline evaluation, gates. Log: `artifacts/logs/rc3-build.log`; resumable
  (`state.json`). With `replacement_rule: prefer_traceable`, the RC3 detector can replace the pre-commit smoke detector
  if non-inferior within 0.02 F.
- **T-057:** hash-locked, digest-pinned, smoke-tested container; gate P6 detects stale evidence.
- **T-056:** MFA Playwright journey; 10/10 journeys pass.
- **T-036 closed:** the Hindi gap was noise from 5 test pages. Reports carry page-clustered CIs now.
- **Script-consistent decoding is now the default:** significant improvement on validation, confirmed on test.
- T-047 rule experiment rejected (documented).

## Branch / working tree
`master` @ `f0eb82b` plus **uncommitted** session-17 changes. The user commits; do not commit or push.

## Next three actions
1. **Read RC3's result** when it finishes: `artifacts/rc/rc3-f0eb82ba/report.md` and the `compare` decisions in
   `state.json`. Check that the detector/layout decisions follow the prefer_traceable rule. Then run
   `strataocr release check`. If the build was interrupted, rerun the same `build-rc` command: it resumes.
2. **Re-evaluate the active recognizer** with the new default decoder (`strataocr evaluate`), so its stored reports
   match production behaviour. RC3's recognizer reports use plain greedy. Note that ADR-0023 comparisons will flag
   the decoder difference.
3. T-047, model-side: more unruled variety, or text-layer span evidence. Choose on validation and confirm on a fresh
   held-out seed. Then exercise compose and the offline install (T-026).

## Outstanding decisions / inputs for the user
- Commit the session-17 work.
- **Licensed real documents** (T-016/T-019/T-040/T-058): the only path to gates M5/P8 and to any language claim.
- Stable promotion (M7) after real-data evaluation.
