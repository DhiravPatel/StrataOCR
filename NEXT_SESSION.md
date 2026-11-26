# NEXT_SESSION

## Last completed (session 3, 2026-11-26)
Phase 18, performance and release hardening:
- recognizer v3 (now active)
- release gates as code
- benchmark tool and the orientation speedup (2x)
- ONNX export with parity checks
- lockfile, audit, SBOM and CI workflow
- metrics endpoint, maintenance thread, cache cap, worker hot reload
- render workers (T-041) and table structure v0.2 with span/unruled data (T-038 data)
- a page-generator determinism bug fixed

See IMPLEMENTATION_STATUS.md, "Session 3".

## Branch / working tree
- `main` @ `72bbf2b` (user's initial commit) plus **uncommitted** session-3 changes. Do not commit unless the user asks.
- Active models:
  - recognizer `0.1.0+rec-v3-crops-20261126-032117`
  - detector `0.1.0+det-smoke-20261125-121651`
  - layout `0.1.0+layout-smoke-20261125-145502`
  - classifier `0.1.0+doccls-smoke-20261125-151101`

  All are experimental. v3 provenance records `72bbf2b…-dirty`.
- New datasets: `strata-synth-crops-v2` (≈105k crops) and `strata-synth-tables-v2` (both generated before the
  hash-seed fix, so not byte-reproducible from config; see the ADR-0008 amendment).

## Tests executed (exact)
- `.venv/bin/python -m pytest -q -p no:cacheprovider` → `243 passed, 9 warnings in 74.86s` (warnings come from ONNX
  tracing and the starlette httpx deprecation)
- `.venv/bin/strataocr release check --run-tests` → P1 `231 passed`; `production_ready: False (22/32 required gates)`
- `ruff check strataocr tests scripts` → All checks passed
- `pip-audit -r requirements.lock --require-hashes` → No known vulnerabilities found
- Not run: GitHub CI (no remote run), `make docker-build` (Docker daemon off)

## Known issues
- Pre-fix page datasets are not byte-reproducible from config (T-044).
- Field extraction is limited by OCR (key recall 0.68).
- Tables with no rules are the weakest table subset (0.90 exact).

## Next three actions
1. **T-043 / T-016:** the release path. Commit (user's call), retrain release candidates from a **clean commit**,
   and obtain licensed **real** held-out data per language. Only these can move gates M5, M8 and P8.
2. **T-044 + T-042:** regenerate page-derived datasets with generator r2 and retrain; try recognizer architecture
   v0.2 (cheaper stem) with an A/B benchmark at equal accuracy.
3. **T-038 learned table model** (beat ADR-0016 v0.2 on tables-v2 test). Then T-034 (Playwright Studio journey) and a
   verified Docker build (P6) once Docker Desktop is running.

## Outstanding decisions for the user
- Commit the session-3 work (and whether to retrain release candidates from that commit).
- Real evaluation datasets and their license review.
- Start Docker Desktop so `make docker-build` can record build evidence.
