# NEXT_SESSION

## Last completed (session 16, 2026-11-30)
- **MFA (T-049):** ADR-0024 Accepted. TOTP with sealed seeds, two-step sign-in, recovery codes, workspace policy and
  admin/CLI reset, in the API and in Studio.
- **Replacement rule (T-054):** `prefer_traceable` plus `strataocr release decide`.
- **T-042 closed:** the stem-downsample recognizer is −39% CPU / −29% MPS latency, with CER within noise.
- **T-047 progress:** the v3b table model is much better on varied unruled tables but misses the 0.96 target (0.896).
- **Gate P6 passes:** the container builds and runs via colima. `release check`: 27/35.
- **RC3 plan prepared:** `configs/release/rc3.yaml`.

## Branch / working tree
`master` @ `9dd6b0b` plus **uncommitted** session-16 changes (API, release, synthetic tables, Studio, docs, lockfile).
Do not commit unless the user asks.

## Next three actions
1. **Owner: activate the traceable RC2 detector** (replaces the pre-commit smoke detector; clears M6/M8 for detection):
   `.venv/bin/strataocr release decide --rc-dir artifacts/rc/rc2-0e411aad --rule prefer_traceable --margin detector=0.02 --margin layout=0.02 --apply`
   Roll back with `strataocr models activate 0.1.0+det-smoke-20261125-121651` if needed.
2. **Owner: commit**, then build RC3 detached:
   `nohup .venv/bin/strataocr release build-rc --plan configs/release/rc3.yaml > artifacts/logs/rc3-build.log 2>&1 &`
   Read the decisions in `artifacts/rc/rc3-*/report.md`.
3. T-047 follow-up: reduce spurious column merges in unruled tables. Choose on validation and confirm on a newly
   seeded held-out split. Then T-036 (Hindi crop CER 0.153), T-057 (hash-pinned container install) and T-056 (MFA e2e journey).

## Outstanding decisions / inputs for the user
- Detector activation (above) and the commit.
- **Licensed real documents** for held-out evaluation (T-016, T-019, T-040): the only path to gates M5/P8 and to
  any language-support claim.
- Stable promotion of models (M7) is a human decision after real-data evaluation.
- Set `STRATAOCR_SECRET_KEY` in deployments (`strataocr admin secret-keygen`) and back it up separately from data backups.
