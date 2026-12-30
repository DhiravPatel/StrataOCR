# ADR-0028: Pipeline profiles, real-data crop padding, partial jobs and retry

## Status
**Accepted (2026-12-04).**
- Implemented in `strataocr/pipeline/profiles.py`, `PipelineConfig.rec_tta_pads`, `OCRPipeline.with_config`, the API
  job store (migration 5), the worker, the CLI, the SDK and the Studio.
- Every setting was chosen on the real **validation** split (ADR-0026). The test split was used once, to confirm.

## Context
Spec v2 §14.2 defines three pipeline profiles:
- `fast`: small models, greedy decoding, layout off;
- `balanced` (default): base models, beam 5, layout on;
- `accurate`: test-time augmentation (TTA), large or hybrid models, LM fusion.

REQ-BAT-001 asks for batch jobs with retry and per-page failure isolation, and the spec's job states include
`partial`.

Before this ADR:
- the pipeline had one configuration;
- a failed job could only be resubmitted as a new job;
- a job whose pages partly failed reported `succeeded`.

StrataOCR trains **one** detector and **one** recognizer size, and has no language model. Spec §0.2 rules out
external language resources unless they are owned and licensed. So the spec's model columns cannot be implemented
literally.

## Decision
1. **Profiles are presets over the same active models.**
   - `OCRPipeline.with_config` gives each profile its own settings without a second copy of any model.
   - Worker children cache one pipeline per profile and drop the cache on model hot-reload.
   - The profile is chosen per job (`POST /ocr/jobs` `profile`), per preview (`?profile=`) and per CLI command
     (`--profile`).
   - It is recorded on the job, in the result (`profile`, result schema 1.2) and in evaluation reports.
   - `/capabilities` lists the profiles with their settings.
2. **`balanced` crop padding changes from 0.25 to 0.15** of the word height.
   - The 0.25 value was tuned on the *synthetic* validation split (session 1).
   - On real books it is clearly worse, probably because tighter letterpress lines put the neighbouring lines'
     ascenders and descenders inside a 0.25 pad.
   - The synthetic crop generator keeps 0.25, so existing datasets stay byte-reproducible and the recognizer is not
     retrained.
3. **`fast`** = no layout model (geometric reading order, rule-based tables) and the axis-vote orientation check.
4. **`accurate`** = `balanced` plus recognition TTA.
   - Every word is also read at crop paddings 0.10 and 0.20.
   - The reading with the highest raw recognizer score is kept. Ties keep the default crop.
   - The page script prior then re-reads the crop that was kept.
5. **Not implemented: spec items with no owned basis.**
   - Smaller or larger models.
   - Beam search for `balanced`: our beam decoder is not script-consistent, and greedy script-consistent decoding was
     validated as better.
   - Multi-scale detection TTA.
   - LM fusion.
   - These are recorded as deviations in `REQUIREMENTS_TRACEABILITY.md`.
6. **Partial jobs and retry (REQ-BAT-001).**
   - A job whose result has some failed pages is `partial`. The result is stored and served, and failed pages carry
     `error`. Exports use it.
   - A job whose pages **all** failed is `failed`, with the first page's error code, and no result is kept.
   - `POST /ocr/jobs/{id}/retry` (operator) re-queues a `failed`, `cancelled` or `partial` job: same document, same
     profile, whole document.
   - Retries are limited to `STRATAOCR_MAX_JOB_ATTEMPTS` runs in total (default 3) and audited as `job.retry`.
   - If the queue is full, the job is restored exactly.
   - A previous partial result is not served while the retry runs.

## Evidence (RC5 detector + RC6 recognizer, real validation split, 220 pages, 120 books, paired over books)
| Setting | Page CER | Paired Δ vs current default (CI95) | Wall time for 220 pages* |
|---|---|---|---|
| default (crop padding 0.25, layout on) | 0.3423 | – | 290 s |
| padding 0.10 | 0.3219 | −0.020 [−0.031, −0.011] | 317 s |
| **padding 0.15 (new `balanced`)** | **0.3190** | **−0.023 [−0.031, −0.017]** | 315 s |
| padding 0.20 | 0.3293 | −0.013 [−0.016, −0.010] | 390 s |
| `fast` candidate A: layout off, axis orientation, rule tables (padding 0.25) | 0.3400 | −0.002 [−0.006, −0.0003] | 244 s |
| `fast` candidate B: A + detector max side 1024 | 0.3443 | +0.002 [−0.005, +0.009]; ta +0.027 worse | 196 s (rejected) |
| TTA 0.15 + 0.35 (padding 0.25) | 0.3214 | −0.021 [−0.025, −0.018]; all 10 languages better | 800 s |
| TTA 0.35 only (padding 0.25) | 0.3473 | +0.005 [+0.004, +0.006] (worse) | 520 s |
| TTA 0.15 only (padding 0.25) | 0.3199 | −0.022 [−0.026, −0.019] | 474 s |
| **padding 0.15 + TTA 0.10 + 0.20 (new `accurate`)** | **0.3138** | −0.029 [−0.037, −0.022]; vs padding 0.15: −0.005 [−0.006, −0.004] | 929 s |

\*One process at a time on a shared host (1-minute load 5–9); indicative only. Use
`strataocr models latency-ab` on a quiet host for latency claims.

**Synthetic non-inferiority** (validation splits, where 0.25 was originally tuned; same models):

| Dataset | E2E CER at 0.25 → 0.15 | Word accuracy at 0.25 → 0.15 |
|---|---|---|
| layout-r2 | 0.0588 → 0.0626 (+0.0038) | 0.869 → 0.859 |
| pages-r2 | 0.0441 → 0.0457 (+0.0015) | 0.903 → 0.894 |

Both are within the 0.01 non-inferiority margin the RC process uses for synthetic sets (ADR-0023). Synthetic
modern documents (forms, receipts, invoices) are the only proxy for modern documents, so this cost is recorded,
not ignored.

**Orientation** (crop padding also feeds the 0/90/180/270 check, whose 0.80 accept threshold was set at 0.25):
- 44 real validation pages, each turned 0/90/180/270 degrees: **172/176 correct at 0.25, 173/176 at 0.15**.
- This is the first real-page orientation measurement; the earlier 84/84 was synthetic.
- The remaining failures are sideways pages read the wrong way round (90 instead of 270) or left unturned. Two pages
  account for most of them.

**Test confirmation** (used once per change, 215 pages):
- `balanced` (padding 0.15) vs the previous default: 0.4032 → **0.3830**, −0.020 [−0.026, −0.015].
  - Better in 7 languages: bn, hi, kn, ml, mr, ta, te.
  - Within noise in en, gu and pa; none worse.
- `accurate` vs `balanced`: 0.3830 → **0.3774**, −0.006 [−0.007, −0.004]. It took 771 s against 312 s.
- `fast` vs `balanced`: 0.3827, within noise (−0.0003 [−0.013, +0.017]). It took 295 s against 312 s: on these book
  pages the saving is mostly the layout model.
- Reports: `benchmarks/reports/real/strata-real-wikisource-0.2.0-test.json` (official),
  `benchmarks/reports/real/profiles/`, `comparisons/crop-pad-15-test.json`, `comparisons/profile-{accurate,fast}-test.json`.

## Consequences
- `balanced` reads real books better at no extra cost. Every published real number from this ADR on uses
  padding 0.15.
- `accurate` costs about 3× the recognition time for another −0.005 CER. It is offered for quality-critical runs,
  not as the default.
- `fast` saves the layout model and some orientation work. On these book pages it costs no accuracy, but it gives
  no layout block types and no learned tables.
- The recognizer's raw score picks well among *tighter* crops but badly among *looser* ones (TTA at 0.35 alone is
  worse). TTA candidates were therefore kept at or below 0.20.
- Retried jobs reuse the job id: clients polling the id see `queued` → `running` again, and `attempts` counts runs.

## Amendment (2026-12-27): settings for the time after RC12
**Status: proposed. Built, not switched on.** What is served does not change until the owner changes one line,
`PROFILES = BEFORE_RC12` to `PROFILES = AFTER_RC12`, in `strataocr/pipeline/profiles.py`.

| Profile | Before | After |
|---|---|---|
| `fast` | one recognizer, no layout model | the same |
| `balanced` | recognizer and every active partner | recognizer and one partner (`max_partners: 1`), `strip_words: 6`, `join_line_ends: 6.0` |
| `accurate` | balanced and two more crop paddings | every active partner, the same two settings, and the second look (0.3, below 0.9); no more crop paddings |

Since 2026-12-29 `balanced` and `accurate` after the switch also have the page rules of ADR-0045: `stray_mark_score: 0.7`, `word_spaces: 5.0`,
`drawn_rule_height: 2.0`. On top of the best setup they give 0.0423 -> 0.0404, -0.0019 [-0.0033, -0.0010], nine languages better, none worse
(`rules.log`). Since 2026-12-30 also `loose_marks: 3.0`: -0.0007 [-0.0009, -0.0005] with `rec-v22-strips`, none worse (`marks.log`).
`balanced` as it will be served, with `rec-v22-strips` and the RC11 partner (`default.log`): 0.0394, word recall 0.860; `accurate` with a third reader 0.0391, 0.859: within noise, +0.0004 [-0.0004, +0.0013].

Evidence: 220 real validation pages (120 books), references 0.3.0, `rec-v20-wide` with the RC11 partner and `old-books-v2`;
the third reader is `rec-v19-wide`. Page CER, differences paired over books:

| Setup | Page CER | Word recall | Against the row named |
|---|---|---|---|
| 1. two readers | 0.0470 | 0.837 | |
| 2. and strips | 0.0442 | 0.844 | 1: -0.0028 [-0.0037, -0.0021] |
| 3. three readers, second look, strips | 0.0439 | 0.846 | 2: -0.0003 [-0.0010, +0.0004], within noise |
| 4. and joined line ends | 0.0423 | 0.851 | 3: -0.0016 [-0.0021, -0.0011] |

- **`balanced` gets the strips, not the third reader.** Strips bring most of the gain for one more pass of the main recognizer.
  The third reader and the second look add nothing proven in CER, and +0.0018 [+0.0007, +0.0030] in word recall, for
  a third model on every word and more passes for uncertain words.
- **`accurate` is exactly setup 4.** The extra crop paddings are dropped: nobody measured them together with it.
- **`fast`** does the same work per page. Active word counts do change its text, as they do in every profile.
- **The new `balanced`** (setup 2 with joined line ends) was not read, but worked out: the join was applied to the stored
  reading of setup 2. Page CER 0.0429, word recall 0.849; against setup 1 -0.0041 [-0.0050, -0.0032], and setup 4 is
  -0.0006 [-0.0014, +0.0002] better than it, within noise. The same calculation on setup 3 gives 0.0426 instead of the
  measured 0.0423 (217 of 220 page texts are equal; ignored regions are scored without the join), so it is a little too strict.
- **Not measured:** `accurate` with only two readers, any of it with RC12's own models, and the time per page.

**When a part is missing** nothing fails:
- No word counts: line ends are not joined, and the language model uses its word lists only.
- No partner: fewer readers have a say. Strips and the second look still work.
- **There is no third reader to serve yet.** It needs an active model of the family `strataocr-recognition-partner-2`; the
  family is part of a model's provenance, no such model has been trained, and RC12 trains none. Until then `accurate` reads
  with two readers.
- The result names the readers and word counts it used. When a profile lacks something it was measured with, the result has the
  warning `profile_incomplete`.

`max_partners` is not in the calibration fingerprint: the checksums of the partners in use are compared instead (ADR-0029).
Only `balanced` has a calibration, so `fast` and `accurate` give `calibrated_confidence: null`, as before.

**Speed.** On one page with strips on the CPU about 85 % of the time went into the networks and 10 % into the language model,
so there is little to save around them. Dropped: the empty rows that fill a batch to 8, 16, 32 or 64 (ADR-0046). Only MPS needs them;
other devices now read the words alone. On one Hindi page
(332 words) the recognizers got 11 % less input with `fast`, and 8 % less with two readers or with three and strips; the
result was the same to the last digit each time. In seven single batches the log-probabilities moved by at most 0.00012, so a last
digit can differ on other pages. The gain in time is not proven: one run per setup, from 18 % less CPU time to 4 % more. On MPS nothing changes.

**The switch.** After RC12's models are active: change the line, commit, then run `scripts/after_rc.py` (`--look` only looks).
It activates the word counts, fits the calibration on validation, times recognizer and profiles on a quiet host, and stops before
the test split, which is read once and only when the owner says so. To go back, change the line back, deactivate or change the
word counts, and fit the calibration again. Restart the API server after each change of the line.
