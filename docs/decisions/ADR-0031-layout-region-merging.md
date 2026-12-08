# ADR-0031: Merge overlapping and line-sharing text regions before reading order

## Status
**Accepted (2026-12-07), session 30.** On by default.
With it, the 14-class layout model `0.1.0+layout-v3-mix-20261206-170514` (ADR-0030, T-092) met every activation
condition and is now the **active layout model** (status experimental; stable promotion stays an owner decision).

## Context
The 14-class layout model `0.1.0+layout-v3-mix-20261206-170514` (ADR-0030, T-092) is much better on newspaper and
journal pages, but it read real books worse in three languages (en, pa, te). Word recall was identical, so only the
reading order differed. Analysis on the real **validation** split found two failure modes. Both also occur with the
active 10-class model.

1. **Overlapping boxes of different labels.** Regions are connected components of the per-pixel class map, so their
   masks never overlap, but their boxes do. Over a block the model is unsure about, it alternates labels on
   neighbouring text bands. On a Marathi imprint page, for example, a `paragraph` box spans y 755–1033 and a `list`
   box spans y 767–1127 over the same lines. Each line joins one region, and the reader takes every line of one
   region before the other's, interleaving the text.

   Boxes overlapping by ≥ 30 % of the smaller box occur on 198 of 220 validation pages with the active model, and
   on 189 with the new one.
2. **Lines split down the middle.** On centred lines, the new model labelled the left half `list` (x 246–413) and the
   right half `paragraph` (x 381–628). The boxes hardly overlap, but every line falls into both. Each line joins
   whichever region holds more of it, and the two regions then read as side-by-side columns: all left-leaning lines
   first.

## Decision
In `strataocr/pipeline/reading_order.py`, applied by the pipeline before lines are assigned to regions:

1. **`merge_overlapping_regions`** (`region_merge_overlap`, default **0.5**). Text regions whose boxes overlap by
   ≥ 0.5 of the smaller box are merged. Merging repeats until no pair qualifies, because a union box can reach new
   regions.
2. **`merge_regions_sharing_lines`** (`region_merge_line_share`, default **0.25**). Text regions that one line falls
   into by ≥ 25 % of the line's area in each are merged. This runs **after** the gutter split (ADR-0030), so real
   columns, whose lines have been split at the gutter, share no line and stay apart.
3. **Types** (`region_merge_types`, default **`text`**): paragraph, list, form field, heading, title, caption and
   footnote. (`body` is the first three only.) Figures and tables are never merged: their lines are handled
   differently (figure text, the table reader).
4. **A merged region** gets the union box, the label of its largest member box (ties: the earlier region) and the
   area-weighted mean score. It takes the place of its first member, so the result is deterministic.

Every setting can be switched off per run (`--set region_merge_overlap=null`). `pipeline_config_with` now accepts
`null` for every optional (`... | None`) setting, not only those whose default is None. The settings only regroup
the same words with the same scores, so they are excluded from the calibration fingerprint (ADR-0029).

## Evidence (real Wikisource **validation**, 220 pages, 120 books; paired bootstrap over books)
Active layout model (`0.1.0+layout-smoke-20261125-145502`), against session 29's served configuration (`cols-on2`,
page CER 0.318123):

| Setting | Page CER | Δ vs cols-on2 | Verdict |
|---|---|---|---|
| overlap 0.5, body | 0.316691 | −0.0014 [−0.0029, −0.0003] | better, no language worse |
| overlap 0.5, text | 0.316662 | −0.0015 [−0.0029, −0.0003] | better, no language worse |
| overlap 0.3, body | 0.316903 | −0.0012 [−0.0028, +0.0000] | within noise |
| **overlap 0.5, text, line share 0.25 (chosen)** | **0.316239** | **−0.0019 [−0.0037, −0.0005]** | **better, no language worse** |
| overlap 0.5, text, line share 0.4 | 0.316293 | −0.0018 [−0.0036, −0.0005] | better |

The line-sharing step alone, against overlap 0.5 text, is −0.0004 [−0.0014, +0.0004]: within noise. It is kept
because it fixes the split-line failure, which the overlap rule cannot reach, and no language is worse with it.

New layout model (`layout-v3-mix`), each run against the active model with the **same** settings:

| Setting | Page CER | Δ vs active | Languages worse |
|---|---|---|---|
| Session 29 configuration (no merging) | 0.321311 | +0.0032 [−0.0007, +0.0080] | en, pa, te |
| overlap 0.5, text | 0.318156 | +0.0015 [−0.0018, +0.0051] | en, te |
| **overlap 0.5, text, line share 0.25** | **0.317438** | **+0.0012 [−0.0020, +0.0047]** | **none** |

The remaining English loss comes mostly from one wartime poster that the new model reads as text inside figures.
The recogniser's output on it is poor with either layout model.

Synthetic multi-column pages (layout-v3 **validation**, `scripts/columns_order_eval.py --settings on --set
region_merge_overlap=0.5 --set region_merge_types=text --set region_merge_line_share=0.25`). The v3 validation split
selected the new model's checkpoint, so its numbers are optimistic. The comparison is between models; the merge
rules were not tuned on it.

| Reading order | Active, no merge | Active, merge | New, no merge | **New, merge** |
|---|---|---|---|---|
| Journal (24 pages) | 0.752 | 0.752 | 0.759 | **0.750** |
| Newspaper, within articles (47) | 0.890 | 0.881 | 0.846 | **0.889** |
| Newspaper, all pairs | 0.873 | 0.859 | 0.830 | **0.856** |

On synthetic newspapers, merging costs the active model a little (it joins article bodies the old model kept apart). It
lifts the new model from 0.846 to 0.889 within articles, the order that is well defined.

### Activation of `layout-v3-mix` (rule: at least as good on the same held-out splits)
| Held-out check | Active (10 classes) | New (14 classes) | Result |
|---|---|---|---|
| layout-r2 validation F | 0.960 | 0.953 | inside the 0.02 margin |
| layout-v2 validation F | 0.848 | 0.911 | better |
| layout-v3 test F (read once, session 29) | 0.290 | 0.616 | better |
| Real validation page CER, paired, merge on in both | 0.316239 | 0.317438 | +0.0012 [−0.0020, +0.0047], within noise, no language worse |
| Synthetic journal / newspaper-within-article order | 0.752 / 0.881 | 0.750 / 0.889 | equal |

Activated with `strataocr models activate 0.1.0+layout-v3-mix-20261206-170514` (audited). To undo, run
`strataocr models activate 0.1.0+layout-smoke-20261125-145502`; `models rollback` restores only archived stable versions.

### Served pipeline after the change (columns ADR-0030 + merging + new layout model)
| Real Wikisource split | Before (served 2026-12-04) | After (served 2026-12-07) | Paired Δ |
|---|---|---|---|
| validation (220 pages) | 0.318737 | 0.317438 | −0.0013 [−0.0044, +0.0020], within noise, no language worse |
| **test** (215 pages, read once for this change) | 0.382704 | **0.370736** | **−0.0120 [−0.0225, −0.0036]**: en and te better, no language worse |

Word recall is unchanged (validation 0.296246, test 0.253222): the gain is reading order only.
Reports: `benchmarks/reports/real/strata-real-wikisource-0.2.0-{validation,test}.json`,
`benchmarks/reports/real/comparisons/served-s30-vs-20261204-{validation,test}.json`.

Reports: `benchmarks/reports/real/candidates/strata-real-wikisource-0.2.0-validation-{merge*,v3mix-merge*}.json`,
`benchmarks/reports/real/comparisons/region-merge-validation.json`,
`benchmarks/reports/real/comparisons/layout-v3-mix-merge-validation.json`, `benchmarks/reports/columns/*-merge*.json`.
The test split was not used.

## Consequences
- Fewer, larger text blocks on real pages. Text the model labelled inconsistently is read in one piece.
- A heading that overlaps a paragraph box by half or more becomes part of the paragraph. This is the price of
  `text` over `body`, which measured within noise of each other.
- The layout model is judged together with this post-processing from now on: the served pipeline uses both.
