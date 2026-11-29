# ADR-0023: Comparing model versions on identical held-out data

## Status
Accepted. Implemented in:
- `strataocr/evaluation/compare.py`
- `GET /api/v1/models/{family}/versions/{version}/evaluations`
- `GET /api/v1/models/{family}/compare?a=&b=`
- `strataocr models compare <A> <B>`
- the Studio Evaluation page

Tests are in `tests/unit/test_compare.py` and `tests/integration/test_compare_api.py`. The first evidence is in `benchmarks/reports/compare/`.

## Context
The specification asks to "compare two versions on the same split" (T-021) and for a Studio Evaluation screen with model comparisons (§10). Comparisons were previously done by hand or inside the RC orchestrator. Nothing stopped someone from comparing numbers from different splits or methodologies, and nothing said whether a difference was larger than sampling noise.

## Decision
1. **Inputs.** The comparison uses only the evaluation reports that `strataocr evaluate` writes into each artifact. Nothing is recomputed or estimated. An unreadable report is skipped, never guessed.
2. **Pairing.** Two reports are paired only when they were computed on **byte-identical split annotations** (same dataset id, version, split and `split_annotations_sha256`). Splits evaluated on only one side are listed, not compared.
3. **Comparability.** A pair is not comparable, and gets no verdict, when its task, sample count or evaluation methodology differs (decoder, matching rule, preprocessing, structure version…; batch size and timing notes are ignored). Warnings cover:
   - synthetic data;
   - different manifest files over the same annotations;
   - different evaluator code versions.
4. **Metrics per task** follow the evaluators' own fields, with direction (higher or lower is better). The **primary metric** equals the RC replacement rule's metric (ADR-0019). The verdict "B at least as good as A" uses that same strict rule, with no tolerance.
5. **Noise.** Reports hold aggregate counts, not per-sample results, so no paired test is possible. For proportion-type metrics, a change with `|Δ| ≤ 1.96·sqrt(pa(1−pa)/na + pb(1−pb)/nb)` is labelled `within_noise`. This is an unpaired normal approximation: conservative for paired data, and only approximate for F-scores and error rates. It is labelled as such everywhere.
6. **Privacy.** The API returns summaries only. Error samples, which can contain document text, are never returned. Reading needs `models:read`.

## Consequences
- The first application, RC1 against the previously active models, shows every replacement decision was **within noise**, including the classifier "regression" of −5 points on 80 pages. With current split sizes the strict rule decides on noise near equality.
- This informs the open policy question: an explicit equivalence tolerance, or larger held-out splits. It does not change the rule; that is a human decision.
- Adding a task means adding its metric spec here; tasks without a spec are reported as not comparable.

## Amendment (2026-11-26): per-sample results and paired statistics (report_version 2)
- **Per-sample sidecar.** Every evaluator now writes `evaluations/<report>.samples.jsonl.gz` with one row per sample: a line, page or table.
  - Rows hold **counts only**, never text or image content.
  - The gzip is deterministic, and its SHA-256 is recorded in the report (`per_sample`) and verified before use.
  - The counts come from the same code as the report totals (`pair_counts`, the accumulators' return values), so the rows sum exactly to the report.
- **Paired verdicts.** When both reports have rows for exactly the same sample ids, better or worse is decided by a **paired percentile bootstrap**: 2,000 resamples, fixed seed, and the 95% CI of the difference must exclude 0. The p-value is reported too. Otherwise the unpaired band is used, labelled as such.
- **No test, no claim.** A difference with no uncertainty estimate at all (for example macro F) is labelled `untested`, never better or worse.
- **Collapse warning.** A breakdown group that is significantly worse under the paired test, loses more than half its score and has n ≥ 20 raises an explicit warning, because an aggregate "within noise" can hide it.
- **RC builds** record this evidence next to each replacement decision, in `state.json` and `report.md`. The rule itself is unchanged.
- **Re-evaluation of RC1 and the previous models** reproduced all 40 headline metrics exactly, and showed:
  - the classifier regression is real (CI [−0.100, −0.0125], p = 0.031); the unpaired band had called it noise;
  - RC1's layout model lost the `page_number` class (0 of 27 found).
  
  See `benchmarks/reports/compare/README.md`.

## Amendment (2026-11-28): latency is compared with an interleaved paired benchmark, never from reports
Evaluation reports record latency once, under whatever load the host had then. On the development machine the
1-minute load average ranged from 2 to above 300 during this work, so latencies from two reports cannot be compared.
`strataocr models latency-ab A B --manifest M` (`strataocr/evaluation/latency_ab.py`) works like this:
- both versions run on the **same** line batches, alternating which goes first each round, after two excluded warm-up calls each,
  with the accelerator synchronized around every call;
- per batch it takes the median over rounds, then reports the median ratio B/A over batches with a seeded bootstrap 95% CI.
  `faster`/`slower` is stated only when the CI excludes 1;
- the result is marked `unreliable` (`valid: false`) when the 1-minute load average exceeds the CPU count at the start or the
  end, so a measurement taken during unrelated heavy work cannot pass for a speed result.

The FLOPs figures used for architecture decisions (for example recognizer `stem_downsample`, −47%) are deterministic and are
reported separately from measured latency.
