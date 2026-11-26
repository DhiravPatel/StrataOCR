# NEXT_SESSION

## Last completed (session 2, 2026-11-25)
Phase 8 (layout + reading order), Phase 9 (table structure baseline), Phase 11 (document classifier + evidence-only
fields) and T-032 (OCR worker processes). Studio shows block types, tables and fields. See IMPLEMENTATION_STATUS.md,
"Session 2", for the measured numbers and report files.

## Branch / working tree
- `main`, **no commits. The user declined committing; do not commit** (memory: no-git-commits).
  Provenance records `git_commit: unknown`, which blocks `stable` promotion by design.
- Gitignored local state: `.venv/`, `assets/fonts/*.ttf`, `datasets/synthetic/*` (en lines, multiscript lines,
  pages-smoke, crops, **layout-smoke 1640 pages with block regions**) and `artifacts/` (models, experiments,
  registry, tracking, logs).
- Active models, all experimental smoke models:
  - recognizer `0.1.0+rec-smoke-v2-crops-20261125-135619`
  - detector `0.1.0+det-smoke-20261125-121651`
  - layout `0.1.0+layout-smoke-20261125-145502`
  - classifier `0.1.0+doccls-smoke-20261125-151101`

## Tests executed (exact)
- `.venv/bin/python -m pytest -q -p no:cacheprovider` → `223 passed, 1 warning in 68.44s`
- `.venv/bin/python -m ruff check strataocr tests scripts` → `All checks passed!`
- `.venv/bin/python -m mypy strataocr` → `Found 18 errors` (OpenCV/Pillow stubs, settings typing; T-028)
- `cd studio && npm run typecheck && npm test && npm run build` → clean / `35 passed` / built
- `make test-unit` at session start → `110 passed`

## Exact failures / known issues
- Field extraction F 0.587 (synthetic) is limited by OCR word accuracy (~0.77 on layout test pages). Layout barely
  changes it (0.583 without).
- Synthetic tables have no merged cells. Span detection is only unit-tested.
- Page-image and PDF-export endpoints still decode stored uploads in the API process (T-041).
- No memory limit on worker processes without container/cgroup limits (ADR-0011 amendment).
- During this session, machine load from unrelated processes (load avg ~38) slowed training. No impact on results.

## Next three actions
1. **T-036/T-037:** recognition quality is now the bottleneck for E2E, tables and fields. Improve it: longer
   training, Bengali/Marathi, and tiny degraded text.
2. **T-038:** synthetic tables with merged and unruled cells, then a learned table structure model compared against
   the ADR-0016 baseline. Also T-041 (move decoding into workers).
3. **T-016 / T-040 (needs the user):** licensed real evaluation data (per-language text lines, layouts, tables).
   Without it no language or document type can be claimed as supported. Then T-034 (Playwright Studio journey).

## Outstanding decisions for the user
- Which real datasets to pursue for evaluation, and who verifies their licenses.
- Whether to start Docker Desktop so the image build can be verified.
