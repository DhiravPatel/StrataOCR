# ADR-0019: Reproducible release-candidate builds from a clean commit

## Status
Accepted. Implemented in `strataocr/release/candidate.py` (`strataocr release build-rc --plan ...`), plan
`configs/release/rc1.yaml`.

## Context
Release gate M8 requires every model to be trained from a clean, known commit. Training in the working checkout
records `-dirty` as soon as any file is edited, and DataLoader workers re-import code from disk, so editing during
a run can even change the training code mid-run. Datasets must be byte-reproducible (generator r2, ADR-0008
amendment), and replacing an active model needs an evidence-based rule.

## Decision
- Every RC step runs in a **detached `git worktree` of HEAD**, with `python -m strataocr.cli.main` and the
  worktree as the working directory. That checkout's package is imported first (verified), and it is never modified.
  Gitignored font binaries are symlinked in, and data and artifacts are shared by absolute path.
- Base configs are read from the RC commit. RC-specific configs (dataset id/version/output, experiment names,
  overrides) are written to `artifacts/rc/<name>-<commit>/configs/` and embedded in provenance.
- The steps are: datasets → train → held-out evaluation → card → ONNX parity → **candidate**. Each step is recorded
  in `state.json`, and a rerun resumes after the last completed step.
- **Replacement rule:** the currently active model is evaluated on the RC's first held-out split. The RC is activated
  only if it is at least as good on the primary metric (detector F, recognizer CER, layout F, classifier accuracy).
  **Stable promotion is never automatic.**
- The report covers a pipeline evaluation (E2E words and reading order, tables, fields, benchmark), a release-gate
  snapshot, and `report.md`.
- The orchestrator checkout may be dirty; its dirty file list is recorded as orchestrator provenance, because
  nothing from it trains, evaluates or configures models.

## Consequences
- RC models record the clean commit. Gate M8 can pass; M5/P8 (real data) still cannot.
- Each RC costs hours of compute on a laptop. That's acceptable for releases, but not for iteration.

## Risks
- A crash between "training finished" and "step recorded" retrains that model on resume. That wastes time but
  can't corrupt results.
- The old-vs-RC comparison is fair only when the active model never saw the RC test split. It did not here:
  r2 test pages come from the same split seeds as the old test pages.

## Amendment (2026-11-26): no activation over a collapsed class (T-052)
The aggregate rule ("at least as good on the same held-out split") is still required, but it is no longer sufficient.
If the paired comparison (ADR-0023 amendment) reports a breakdown group that is significantly worse and has lost more
than half its score with n ≥ 20, the RC is **not activated**. Decisions record `blocked_by_collapse`.

Why: RC1's layout model found 0 of 27 page numbers while its aggregate F was within noise. A future RC with a better
aggregate and the same defect would have been activated.

This only makes activation stricter. The plan field `block_on_collapse: false` turns it off. The open tolerance policy is
unaffected.
