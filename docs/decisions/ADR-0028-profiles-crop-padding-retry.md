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
