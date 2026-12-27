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

## Amendment (2026-11-28): interrupted training stages resume
A rerun used to resume only after the last **completed** step, so an interrupted training stage restarted from scratch.
That cost hours on a shared machine: RC2's detector stage was interrupted at step 143 of 1800 under host overload.

Now a training stage looks for its latest run that has resume state (`checkpoints/last.pt`) and is not recorded as
`completed` in the experiment tracker, and passes `--resume <run dir>` (`resumable_run`). The trainer refuses a resume
whose config differs (config SHA-256), so a changed recipe can never be continued silently. The decision records
`resumed_from`. Resuming does not change provenance: the training code is still the RC worktree's clean commit.

**Completed training is reused (2026-11-28).** RC2's layout stage finished 2 hours of training, then its evaluation step
failed: a dataset file had been removed outside StrataOCR during the build, and validation correctly failed closed. A rerun
would have retrained. Now a stage first looks for a run the tracker records as `completed` and reuses its artifact
(`completed_stage_artifact`) only if:
- the artifact verifies (checksums and provenance), and
- every key of the config the RC would train with now equals the model's recorded training config.

An edited plan or recipe therefore retrains. Re-registering the identical artifact is idempotent; a different artifact
under the same version fails loudly. The decision records `reused_training`.

The order per stage is: reuse a completed run → resume an interrupted run → train fresh.

## Amendment (2026-11-30): non-inferiority replacement of untraceable models
**Problem.** The strict rule ("at least as good on aggregate") kept two smoke models trained before the first commit
(`git_commit=unknown`, `smoke_test=true`) active for detection and layout. RC1 and RC2 trained clean-commit replacements, but they
were a hair lower on aggregate, within noise in the paired test (ADR-0023). So the production path kept failing release gates M6
and M8 forever, for a difference the evidence cannot distinguish from zero.

**Decision.** A plan may set `replacement_rule: prefer_traceable` and a per-model `non_inferiority_margin` (metric units,
at most 0.05). Under that rule an RC model also replaces the active model when all of these hold:
1. the RC model is traceable (clean known commit, not smoke) and the active model is **not**;
2. paired evidence exists, and the worst-case bound of the paired 95% CI of (RC − active) loses at most the margin
   (`ci95[0] ≥ −margin` when higher is better, `ci95[1] ≤ margin` when lower is better);
3. no breakdown group collapsed (the existing block still applies).

The rule cannot replace a traceable model with a worse one, so repeated RCs cannot drift accuracy down step by step.
`strict` stays the default. Every decision records `rule`, `reason` and both provenance summaries.

`strataocr release decide --rc-dir <rc> --rule prefer_traceable --margin detector=0.02 [--apply]` re-applies a rule to
a finished RC's recorded evidence without retraining. It skips a model whose active version changed since the comparison
(stale evidence), writes `reports/redecide-<ts>.json`, and activates with the registry actor `release-decide`.

**RC2 under this rule** (margins fixed at 0.02 F for detection and layout, a conventional round margin, not tuned to the
evidence):
- **Detector:** the RC2 detector qualifies (CI95 [−0.0069, +0.0026]).
- **Layout:** the RC2 layout does not (worst case −0.0215).
- **Recognizer:** stays (the active RC1 recognizer is already traceable).
- **Classifier and table:** RC2 models are already active.

Activating the detector is left to the owner: running it from an automated session was refused by the environment's
permission policy, and choosing the serving model is an owner decision.

## Amendment (2026-12-27): a build that lasts longer than a day

**Problem.** RC12 trains for about a day. A stop of the build did not reach the running training, a new commit in the main checkout silently started all trainings again, a slow `git status` (limit 5 s) could mark a finished model as `unknown`, and missing inputs showed up only after hours.

**Decision.**
- SIGINT and SIGTERM are passed on to the running step, and the build waits until it has saved itself. Signals within 5 s count as one stop. A step over its time limit gets 15 minutes to save itself before it is killed.
- One build per RC directory (`build.lock`). Every step inherits the lock, so a training that outlived its build blocks the next one. The system frees the lock when the last holder ends, also after a crash.
- `release build-rc --commit <commit>` builds that commit with the plan of that commit, also after newer commits. Without it, an unfinished RC of the same name with trainings is refused; `--commit HEAD` starts again.
- `artifacts/logs/run-rc12.sh` also runs the build code itself from the checkout of the commit. A fault in the build code can still be repaired: the same command by hand uses the code of the main checkout.
- Before the first training the build checks all manifests of the plan, its recipes and its pipeline evaluation, the real-evaluation settings, the word count set and 5 GB of free disk space (the script asks for 20 GB for a new build).
- Trainings get the expected commit (`STRATAOCR_EXPECTED_COMMIT`) and refuse any other. Git may take 60 s, a checkout 600 s.
- A decision and its pending activation are saved before the model is activated. Partners are always judged last, beside the recognizer that is active by then, whatever the training order.
- A release test run longer than 90 minutes fails gate P1 instead of ending the build.
- The report names the reason and the real validation of each decision.

**Checked** with a complete small build on the CPU (builder) and a second one by an independent check: stopped in a training and in the comparisons, build and training killed hard, a model really activated. 2,244 replayed decisions of RC1 to RC11 are the same as before.
