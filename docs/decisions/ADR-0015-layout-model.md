# ADR-0015: Layout model (StrataLayoutNet) and layout-aware reading order

## Status
Accepted. Implemented in `strataocr/layout/`, `strataocr/training/layout.py`,
`strataocr/pipeline/reading_order.py::assemble_blocks`.

## Context
The spec (§3.2, prompt §14) requires a custom layout region detector with classes title, heading, paragraph, list,
table, figure, caption, header, footer, page number and form field, plus reading order. Geometric XY-cut alone
cannot assign block types.

## Alternatives
- Object detector with box regression (anchor- or query-based). This adds more machinery, and box-NMS tuning is a known pain.
- Per-pixel semantic segmentation plus connected components. Simple, and it reuses the detector backbone.
- Graph or transformer models over OCR tokens. These need much more data, so they are deferred.

## Decision
Semantic segmentation over the **whole downscaled page** (long side 768), with the same residual and FPN backbone
style as the detector and a transposed-conv head at **stride 2**. Classes: the spec list minus "footer" (not yet
generated synthetically). Training loss is class-weighted cross-entropy plus multi-class dice.

Targets shrink each block by 1 output px; postprocessing expands components back. A no-model round trip on
validation gives F ≥ 0.98 for every class except page_number (0.83); stride 4 could not separate single-line
blocks (form-field F 0.57).

Reading order: lines join the layout region covering ≥ 50% of them. Leftover lines become XY-cut "text" blocks.
All blocks are ordered by XY-cut over block boxes. Text-less figure regions are kept as blocks.

## Rationale
This is fully owned, trainable on a laptop, and makes layout errors easy to inspect. The layout model is optional
in the pipeline: without it, behaviour is unchanged (geometric order, type "text").

## Consequences
- Block `type` is now a layout class.
- Synthetic page datasets gained `level: block` regions with `order`. Word-level consumers filter on `level == "word"`.
- `figure_probability` and `emit_blocks` default off, so earlier datasets stay byte-reproducible.

## Risks
- Synthetic templates are far more regular than real documents.
- No footer class is generated synthetically yet.
- Reading-order ground truth comes from template generation order.
- The model needs real annotated layouts before any claim about real documents.

## Amendment (2026-11-27): rare tiny classes and class weighting (T-052)
**Finding.** The RC1 layout model finds 0 of 27 `page_number` regions on the r2 test split; the previous model finds 26.
Inside the ground-truth boxes, RC1's mean page_number probability is 0.08, against 0.55 for the previous model, and it
predicts the class on only 3 of the 27 pages. So the class was never learned. Ruled out:
- the data: page_number count, size (≈26×12 px) and position are identical in both datasets, and no target vanishes;
- the config: identical apart from data paths;
- the loss code: identical;
- early checkpoint selection: best step 2500 of 2805.

**Root cause (evidenced, not yet confirmed by retraining).** page_number is **0.02%** of foreground target pixels, about
3,000× fewer than paragraph. Uniform cross-entropy weights give it almost no gradient, so whether it is learned
depends on the training trajectory.

**Change.** `data.class_weighting: inverse_sqrt_frequency` (opt-in; the default `none` keeps existing configs
byte-reproducible). Class c gets weight sqrt(median_freq / freq_c), clipped to [1, `class_weight_cap`] (default 10), computed
deterministically from the training targets and recorded in the artifact provenance (`training_summary.class_weights`).
On r2 this gives page_number 10 (capped), header 3.6, caption 1.7, heading 1.6, and ≈1 for the rest.

**Status.** The controlled experiment `configs/layout/weighted-r2.yaml` is identical to the RC1 run except for the
weighting. It was paused at step 550 of 2805 because the host was under severe memory pressure from unrelated workloads
(about 30 GB swap, load average 173), which stalled the MPS backend. Resume it when the machine is quiet with
`strataocr train --config configs/layout/weighted-r2.yaml --resume artifacts/experiments/layout-weighted-r2/layout-weighted-r2-20261126-165906`.
Acceptance: page_number F on the r2 test split is restored, and the overall F is not worse in the paired comparison (ADR-0023).
Until then, the weighting is not used by any release plan.

### Update (2026-11-27): the class-weighting hypothesis is refuted
The controlled retraining completed: `0.1.0+layout-weighted-r2-20261126-165906`, page_number weight 10, otherwise the RC1
recipe. It still finds **0 of 27** page numbers. Its overall F is 0.950 against RC1's 0.948 (paired CI
[−0.0046, +0.0093], within noise), and it predicts page_number on **no** page at all.

Further checks:
- Training targets are correctly aligned with the ink (13% ink inside page_number targets; about 3×8 output px).
- Train and test ink are the same in both datasets.
- Overfitting 16 pages that contain page numbers for 400 steps learns paragraph (F 0.89–0.91), but page_number gives zero
  predictions on both datasets, **with or without weight 10**.

So the signal is aligned and strongly weighted, yet never learned by the current training code. The only model that
learned the class was trained on 2026-11-25, before the first commit, so its exact code cannot be recovered. Its provenance
records the same config and classes.

**Open.** Next steps: a longer overfit with per-step page_number logits and argmax counts, then the loss's interaction with
3×8-pixel blobs (Dice over the batch, background weight 0.4) and the postprocessing thresholds (`min_area_px=2`,
`min_score=0.4`).

**Disposition.**
- The weighting option stays (tested, opt-in), but it is documented as **not effective** for this defect and is not used by any plan.
- The weighted model stays registered as *experimental*. It is not activated. The RC collapse block would refuse it
  against the active model, as `strataocr models compare` shows.

### Update (2026-11-27, later): root cause found in overfit diagnostics; full confirmation run pending
`scripts/layout_overfit_trace.py` overfits 16 r2 training pages that contain page numbers. Every 100 steps it traces
page_number's probability on its own target pixels and the share of those pixels it wins the argmax on:

| variant (from scratch unless noted) | p(page_number) on target | pixels won |
|---|---|---|
| current loss: pixel-mean CE + batch Dice | 0.06–0.07, flat for 1,200 steps | 0% |
| CE only (no Dice) | ≈0.06 at 700 steps | 0% |
| page_number weight 10 (pixel-mean) | — | 0% at 400 steps |
| input_long_side 1024 | ≈0.06 at 800 steps | 0% |
| **class-mean CE + Dice** (`loss_reduction: class_mean`) | **0.92–0.99 from step 100** | **93–100%** |
| fine-tune *from the working pre-git model* with the current loss | stays 0.90–0.98 | about 92–99% |

Conclusions:
- The targets are correct: fine-tuning keeps the class.
- Dice, resolution and weighting are not the cause.
- **Cause:** with pixel-mean CE, a ≈24-pixel class carries ≈0.004% of the gradient, so a model trained from scratch never leaves the
  "background" solution for it. Averaging CE per present class (each class contributes equally) learns it within 100 steps.

The class-mean and 1024 traces are in `artifacts/diagnostics/t052/`. The first four rows came from an earlier run of the
same diagnostic whose files were lost when the machine restarted (they were in `/tmp`). The numbers are as observed, and
each row can be reproduced with `--mode full|ce_only|weighted` and `--init <artifact>`.

**Fix (opt-in):** `data.loss_reduction: class_mean`; the default stays `pixel_mean`, so existing configs reproduce.

**Confirmation:** the full controlled run `configs/layout/classmean-r2.yaml` is the RC1 recipe with only this change. Acceptance:
page_number restored on the r2 test split, and the overall F not worse than RC1 in the paired comparison.

### Update: full runs
- **`class_mean`** (`0.1.0+layout-classmean-r2-20261127-161721`, RC1 recipe + this change). On the r2 test split, page_number goes
  **0.00 → 0.78**, which confirms the root cause on a full run. But overall F is **0.823 vs RC1 0.948** (paired CI [−0.154, −0.094],
  p = 0.0005): paragraph 0.92 → 0.65, form_field 0.97 → 0.79. The large classes get too little gradient at this budget.
  Rejected; it stays experimental and is never activated.
- **`pixel_plus_class_mean`** (the average of both reductions, `configs/layout/pixclass-r2.yaml`) is the next controlled run.
  Same acceptance criteria. Validation F so far: 0.694 at step 500, 0.859 at 1000, 0.852 at 1500. That compares with 0.477
  at step 1000 for `class_mean` and 0.872 at 1000 for the default loss, so the large classes keep most of their accuracy.
  **Result after resuming and completing** (`0.1.0+layout-pixclass-r2-20261127-180305`): on the r2 test split, page_number is
  **0.889** (RC1 0.00), macro F 0.954 (RC1 0.878), but overall F is **0.930**. That is significantly worse than RC1
  (Δ −0.018, paired CI [−0.035, −0.002], p = 0.031) and than the active model (Δ −0.025, p = 0.0005); paragraph is 0.86 vs
  0.92. **Rejected**: it stays experimental and is not activated. Validation (per class, from provenance) shows the same
  pattern, so the mix can be **tuned on validation**. Having now seen the test split for these runs, it must not be used to choose
  the mix. `data.class_mean_mix` (default 0.5) makes the share configurable. Next run: mix 0.2
  (`configs/layout/pixclass20-r2.yaml`), judged first on validation per-class F, and only then once on test.
  Training now logs per-class validation F (`f_<class>` in metrics.jsonl), so a collapsing class is visible during training.
- **`pixel_plus_class_mean` with `class_mean_mix: 0.2`** (`0.1.0+layout-pixclass20-r2-20261128-053758`).
  - Chosen on validation: val F 0.939, macro 0.960, page_number 0.889 (= the active model's validation value).
  - Then tested once on the held-out split: page_number **0.963** (RC1 0.000; active model 0.963), macro F 0.960 (RC1 0.878),
    overall F **0.946**. That is **not worse** in the paired comparison vs RC1 (Δ −0.002, CI [−0.018, +0.012], p = 0.83) or vs the
    active model (Δ −0.009, CI [−0.022, +0.004], p = 0.16), with no collapse warnings.
  - **This meets the T-052 acceptance criteria. The defect is resolved by a recipe change.**
  - It becomes the RC2 layout recipe (`configs/release/rc2.yaml` overrides), so the production model is trained from a clean commit and judged by the RC machinery. It is **not** activated by hand: under the strict rule it is "not at least as good" as the active model (−0.009, within noise), which is exactly the open replacement-policy question.
  (History: the run was paused at step 1685 of 2805. The host became too loaded to train (about 3 steps per hour after step 1600; even
  `memory_pressure` hung), so the run was stopped with SIGINT. Resume state was saved and no artifact exported. It was resumed
  with `--resume <run dir>` in a quiet window and completed.)

## Amendment (2026-12-05): 14 layout classes (spec v2 REQ-LAY-001, T-085)

**Data.** `strata-synth-layout-v2` (ADR-0008 amendment 2026-12-04) adds footer, footnote, signature and stamp. Its
`signature` blocks cover the scribble and the typed name; layout-r2 labels the same words `paragraph`. The training
config is `configs/layout/v2.yaml`: 14 classes, the T-052 pixel + class-mean loss (mix 0.2) and 15 epochs.

**Model `layout-v2-20261204-113028`** (unregistered experiment). Synthetic test results, class-aware F at IoU 0.5:

| Test set | layout-v2 | Active smoke model |
|---|---|---|
| layout-v2 (14 classes) | **0.889** | 0.802 |
| layout-r2 (10 classes) | 0.922 | **0.955** |

- **New classes:** footer 0.884, footnote 0.865, signature 0.982, stamp 1.0.
- **On layout-r2:** paragraph 0.850 vs 0.917, page_number 0.815 vs 0.963, table 0.832 vs 0.913.
  - The model predicts `signature` where layout-r2 says `paragraph`, so part of this is the label change, not a loss
    of skill.
- **Served pipeline on real validation books** (reading order, paired over books): page CER +0.005 [+0.000, +0.011].
  Word recall is unchanged, so only the reading order differs.

**Decision.**
- **Not activated.** The 10-class held-out set drops by more than the 0.02 margin the RC process applies, and real
  reading order is not better. The served model keeps its 10 classes.
- **Outputs are ready for the new classes:** HTML tags, Studio styles and the annotation category `footnote`.
- **Test-split use:** these test numbers were read once to compare the models. The next run must be tuned on the
  validation splits.
- **Next step:** train on layout-r2 and layout-v2 together, with the `signature` label of layout-r2 remapped, so the
  10-class skill is kept. Then build a layout RC with `real_evaluation` (page CER as the reading-order check).

**Second run, `layout-v2-mix-20261205-105919`** (`configs/layout/v2-mix.yaml`: layout-v2 + layout-r2 training data,
signature relabelling, 10 epochs). Judged on **validation** this time. layout-r2 validation was not used by this model,
so it is held out. layout-v2 validation selected the checkpoint, and the evaluator correctly refuses to score it.

| layout-r2 validation | mix | first 14-class run | active (10 classes) |
|---|---|---|---|
| F-score | 0.930 | 0.940 | **0.954** |
| `list` class | **0.378** | 0.50 | 0.933 |

- **10-class regression:** the mix is still below the active model by more than the 0.02 margin, and the `list` class
  collapses.
- **Real reading order:** page CER +0.0037 [+0.000, +0.0085] on validation, borderline worse.
- **Decision: not activated.** The served model keeps its 10 classes.
- **Next layout step:** find out why `list` collapses before adding classes again. It is a small class, so try class
  weighting (the T-052 options) or a longer schedule, then use the layout-r2 and layout-v2 *test* splits once.

## Amendment (2026-12-06): minimum region area 2 → 8 output pixels (T-091)

**Finding (validation only).** The 14-class mix model's low `list` F on layout-r2 was not a recall problem: all 7 list
blocks were found. It came from 21 *speckle* regions, 1–3 px components with scores 0.55–0.69 along a receipt's price
column (`regions_from_probs` kept any component of 2 output pixels or more). The active model produces a few as well.

**Sweep** (`min_area_px`, both validation splits, F; `pnR` = page_number recall):

| min area | mix layout-r2 | mix layout-v2 | active layout-r2 | active layout-v2 | pnR (mix r2 / active r2) |
|---|---|---|---|---|---|
| 2 (old) | 0.930 | 0.909 | 0.954 | 0.819 | 0.889 / 0.889 |
| **8** | **0.950** | **0.920** | **0.960** | **0.848** | 0.889 / 0.889 |
| 16 | 0.956 | 0.921 | 0.961 | 0.851 | 0.889 / 0.833 |
| 32 | 0.949 | 0.911 | 0.949 | 0.845 | 0.222 / 0.222 |

**Decision:**
- `layout.inference.MIN_AREA_PX = 8` (`PipelineConfig.layout_min_area`). It is the largest value that loses no page
  numbers.
- Training evaluation and RC comparisons use the same default.
- **Served pipeline on real validation books:** page CER identical (Δ 0.0000), so book reading order is unchanged.

**Mix model at min area 8:**
- layout-r2 validation 0.950 vs active 0.960, within the 0.02 margin; layout-v2 0.920 vs 0.848.
- Real reading order is still +0.0037, CI [+0.000, +0.0085], p = 0.05.
- So it stays **not activated**. Book pages are where this pipeline is measured on real data, and there it is not at
  least as good.

## Amendment (2026-12-07): the 14-class model is active (ADR-0030, ADR-0031)
- The served layout model is now `0.1.0+layout-v3-mix-20261206-170514`: 14 classes, trained on newspaper and journal
  pages (layout-v3) plus the layout-v2 and layout-r2 train splits.
- **What changed since 2026-12-06.** The real reading-order loss of the 14-class models came from post-processing,
  not from the model:
  - boxes of differently labelled regions overlapped over the same lines;
  - centred lines were split into a left and a right region.

  ADR-0031 merges such text regions before lines join regions.
- **Result.** With merging in both pipelines, the new model is within noise of the old one on real validation
  (+0.0012 [−0.0020, +0.0047]), and no language is worse. Its layout F is:
  - layout-r2 validation 0.953 (old 0.960; inside the 0.02 margin);
  - layout-v2 validation 0.911 (old 0.848);
  - layout-v3 test 0.290 → 0.616.
- **Status:** experimental (stable promotion is an owner decision).
- **Undo:** `strataocr models activate 0.1.0+layout-smoke-20261125-145502` (audited). `models rollback` does not
  apply, because it restores archived *stable* versions.
