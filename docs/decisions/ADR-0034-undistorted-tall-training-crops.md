# ADR-0034: Cut tall words undistorted in recognizer training data

## Status
**Accepted (2026-12-07), session 33. Served since 2026-12-08** as `0.1.0+rc7-recognizer-20261208-063357`, built from
clean commit `e0310a8` (`configs/release/rc7.yaml`).

## Context
ADR-0032 said that `crop_word` turned word boxes taller than wide by 90 degrees. **That was wrong.** The crop's corners
are re-ordered from the top-left corner, so nothing is turned. The word is **stretched sideways** into an image as wide
as the box is tall, with its top still on top.

Training crops up to RC6 were cut this way. Since ADR-0032 the pipeline serves these words undistorted, so RC6 reads
shapes it was not trained on.

## Decision
1. Re-cut the four RC6 crop datasets with `upright_tall_words: true` (`configs/synthetic/crops-v{1,2,3,4}-upright.yaml`)
   and train the unchanged RC6 recipe on them (`configs/recognition/v10-upright.yaml`: same model, schedule, seed and
   vocabulary).
2. New recognizer training data always sets `upright_tall_words: true`.
3. `crop_word`'s default stays as it was, so earlier datasets stay byte-identical and RC6 stays reproducible. Its
   docstring now describes the real behaviour, and
   `test_default_crop_stretches_tall_words_and_does_not_turn_them` pins it.

The re-cut data has the same 379,043 ids and labels. 2–3 % of the crops changed (Hindi 8–9 %, Punjabi 6 %, Gujarati
5–6 %, English and Malayalam about 0 %), and none of them is a wide word.

### Related fix: dataset reuse in RC builds
`upright_tall_words` (session 31) entered the recorded generator config even when off. The config hash of every earlier
crop dataset then no longer matched, and an RC build would have regenerated them all. `config_dict` now leaves the
option out while it is off (`tests/unit/test_dataset_config_hash.py`).

## Evidence
Real Wikisource **validation**, 220 pages, 120 books, served pipeline with only the recognizer changed; paired
bootstrap over books:

| Recognizer | Page CER | AER | Word recall | Word precision |
|---|---|---|---|---|
| RC6 (served) | 0.316019 | 0.373951 | 0.300387 | 0.281106 |
| **v10-upright** | **0.301868** | **0.352724** | **0.331898** | **0.310316** |
| Change [95 %] | −0.0141 [−0.0172, −0.0107] | −0.0212 [−0.0250, −0.0175] | +0.0315 [+0.0245, +0.0386] | +0.0292 |

| Language | CER before | CER after | Change [95 %] | Verdict |
|---|---|---|---|---|
| hi | 0.3047 | 0.2765 | −0.0281 [−0.0349, −0.0214] | better |
| mr | 0.2231 | 0.2003 | −0.0228 [−0.0279, −0.0176] | better |
| pa | 0.3425 | 0.3226 | −0.0199 [−0.0257, −0.0148] | better |
| te | 0.4878 | 0.4706 | −0.0172 [−0.0273, −0.0063] | better |
| ta | 0.2633 | 0.2503 | −0.0130 [−0.0178, −0.0075] | better |
| bn | 0.3327 | 0.3202 | −0.0125 [−0.0210, +0.0014] | within noise |
| gu | 0.3243 | 0.3139 | −0.0104 [−0.0173, −0.0045] | better |
| kn | 0.2968 | 0.2896 | −0.0072 [−0.0127, −0.0027] | better |
| en | 0.1764 | 0.1709 | −0.0055 [−0.0066, −0.0038] | better |
| ml | 0.5027 | 0.4987 | −0.0040 [−0.0224, +0.0258] | within noise |

Reports: `benchmarks/reports/real/candidates/strata-real-wikisource-0.2.0-validation-v10-upright.json`,
`benchmarks/reports/real/comparisons/v10-upright-validation.json`.

The **test split was not read**. It is kept for the final number of the model that is actually served (RC7).

**What this does not show.** There is one training run per recipe, and the intervals cover the choice of books, not the
training run. Hindi and Marathi gain most, as expected from the changed crops. Telugu, Tamil and English also improve
although few of their crops changed, so part of the gain may be run-to-run variation. The RC7 build is **not** an
independent second run: RC5 and RC6 came out bit-identical to their experiments (NFR-REP-001), and RC7 should too. Its
check against RC6 guards the build, not the estimate. The test split, read once on RC7, is the independent evidence.

### Served result (RC7, 2026-12-08)
RC7's weights are byte-identical to the experiment's (SHA-256 `0dfa1067…`). Real **test** split, default profile,
215 pages, 120 books, paired against RC6:

| | RC6 | RC7 | Change [95 %] |
|---|---|---|---|
| Page CER | 0.369482 | **0.356035** | −0.0134 [−0.0169, −0.0101] |
| Word recall | 0.257290 | **0.290177** | +0.0329 [+0.0230, +0.0444] |

Better: pa −0.0285, hi −0.0242, mr −0.0158, kn −0.0152, ta −0.0140, gu −0.0117. Within noise: bn, en, ml, te. None
worse. Report: `benchmarks/reports/real/comparisons/rc7-recognizer-test.json`. English differs a lot between the splits
(CER 0.171 on validation, 0.485 [0.212, 0.638] on test), so neither number alone describes it.

## Consequences
- The calibration was refit (ADR-0029 amendment 2026-12-08) and the profiles re-measured (`docs/api/README.md`).
- To undo: `strataocr models activate 0.1.0+rc6-recognizer-20261203-094620`. RC6 keeps its own calibration file.
