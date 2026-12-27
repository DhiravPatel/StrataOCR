# ADR-0044: Real validation decides release activations

## Status
**Accepted (2026-12-24), session 42.** Amends ADR-0019 and ADR-0026. Implemented and tested
(`replacement_rule: real_first`, `strataocr release decide --rule real_first`).

## Context
An RC model replaced the active one only when it was at least as good on the first synthetic evaluation set; the real
validation check (ADR-0026) could only veto. Recognizers are now trained largely on real words (ADR-0042), and they read
generated words slightly worse while reading real pages much better. RC11 (round 2) was kept back on synthetic CER
0.0405 → 0.0436 without its real evaluation ever running, although the same recipe was 0.1011 → 0.0959 on real validation
(ADR-0043). The product is judged on real pages; synthetic data do not predict real accuracy.

## Decision
New replacement rule `real_first`. For detector, recognizer and partner models, when the plan has `real_evaluation`:
1. The real check runs for every RC model, before the decision.
2. Significantly **better** on real validation (paired over books, 95 % CI excluding 0): activate, provided the synthetic
   primary metric loses at most the model's `non_inferiority_margin` (paired worst case, else the point change). Without
   a margin this path is closed.
3. Significantly **worse** on real validation: never activate.
4. Within noise: the `prefer_traceable` rule applies unchanged.
A breakdown-group collapse still blocks. `release decide --rule real_first --apply` applies the rule to a finished RC; it
runs the real check in the RC's clean worktree, one model after the other. The test split is never used for a decision.

## Applied to RC11 (2026-12-24)
`release decide --rc-dir artifacts/rc/rc11-1c7a71f2 --rule real_first --apply`:
- Recognizer `0.1.0+rc11-recognizer-20261222-222240`: real validation −0.0051 [−0.0071, −0.0032]; synthetic +0.0062 within
  0.01. **Activated**: real validation page CER 0.1011 → 0.0959.
- Partner `0.1.0+rc11-partner-20261223-094145`: real validation −0.0096 [−0.0118, −0.0076], but synthetic +0.0150
  exceeds 0.01. **Kept back**; the RC9 partner stays. The partner never reads alone in the pipeline, so its standalone
  synthetic score is a weak guard; changing the margin is an owner decision.

## Consequences
- A model can be served that is up to the margin (0.01 CER) worse on generated words. Generated words still guard against
  large regressions, for example on clean modern print that the real set (old books) does not cover.
- Release plans from RC12 on use `real_first`.

## Amendment (2026-12-26): a first partner must prove its gain
A partner model (ADR-0041) whose family has no active model replaces nothing: there is no metric to compare, and every page
takes longer with it. The old rule activated it unless it was significantly worse. Now, under every replacement rule, only a
significantly **better** real validation activates it. "Within noise", "worse" or no real evaluation keeps it off. The build
and `strataocr release decide` follow the same rule, so for a first partner `release decide` runs the real check under every
rule. First models of other families are activated as before.

The real check runs the code of the release candidate's own worktree. Worktrees made before the third reader was added take
one `--partner` and silently use the last of several. After the evaluation, the partner checksums in the report must therefore
be exactly the requested ones; otherwise the decision stops with an error.

## Amendment 2 (2026-12-27): settings of the real evaluation, and the collapse rule per model

`real_evaluation.options` (e.g. `{word_counts: old-books-v2}`) are pipeline settings that both sides are read with; the decision records them. RC12 is judged with the word counts that will be served.
`block_on_collapse` can also be set for one model and must be true or false. Reason: RC11's partner reads real pages better, but Malayalam went from 5 to 11 wrong characters of 1,102 on generated words. Replayed, a margin of 0.02 alone does not activate it, because the collapse rule still blocks. The default stays `true`; changing it is an owner decision.
