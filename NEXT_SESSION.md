# NEXT_SESSION

## Last completed (session 18, 2026-12-01)
- **T-026 done.** Model bundles (relocatable, read-only, verifiable), compose with a read-only bundle and a required
  secret key, and an offline bundle with a hash-checked wheelhouse.
- Both paths are verified in real containers: offline install with no network, and compose serving a real OCR job.
- New release gate **P9**: `release check` is **28/36**.
- RC3 is still building: detector and recognizer done, layout training at session end.

## Branch / working tree
`master` @ `c9c76ec` plus **uncommitted** session-18 changes. The user commits; do not commit or push.

## Next three actions
1. **RC3 result.** When `artifacts/logs/rc3-build.log` shows the report, read `artifacts/rc/rc3-f0eb82ba/report.md`
   and the `compare` decisions. Check that the detector/layout decisions follow prefer_traceable, then run
   `strataocr release check`. If interrupted, rerun the same `build-rc` command: it resumes.
2. **After RC3**, re-evaluate the active recognizer with the default script-consistent decoder. Then rebuild
   `make model-bundle` and `make offline-bundle` from a **committed** tree and rerun `scripts/deploy_smoke.py`, so
   the P9 evidence is not from a dirty tree and ships the RC3 models.
3. T-047, model-side (unruled tables). Otherwise the remaining blockers are owner inputs: real documents (T-016) and
   stable promotion.

## Outstanding decisions / inputs for the user
- Commit the session-18 work.
- **Licensed real documents** (T-016/T-019/T-040/T-058): the only path to gates M5/P8 and to any language claim.
- Stable promotion (M7) after real-data evaluation.
