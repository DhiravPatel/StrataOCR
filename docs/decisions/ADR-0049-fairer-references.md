# ADR-0049: Fairer references for the real evaluation set

## Status
**Accepted (2026-12-26).** Tools tested, all 220 validation and 215 test pages reviewed, version 0.3.0 built and validated. No reader has been
scored on it with regions yet: that needs one normal reading of the pages (`artifacts/logs/run-judge.sh`, after v20).

## Context
The real evaluation set (ADR-0026, version 0.2.0) compares what we read with Wikisource transcriptions. An analysis of the validation pages estimated that about 1.2 of 6.2 points of page error are faults of the references, not of the reader:
- The importer dropped printed footnotes. It looked for the class name `reference` anywhere in a class name, so it also matched `references`, the list of footnotes.
- Some reference lines are not printed on the page.
- Some print is on the scan but not in the reference, for example library stamps.
- Drawn lines are typed as `________` in some references.

**This change makes the number fairer. It does not make the reader better.** A lower error on 0.3.0 than on 0.2.0 is not progress.

## Decision
1. **Importer.** Classes are compared as whole names. Footnotes stay; the marks in the text and the back links still go.
2. **Version 0.3.0 is made from 0.2.0, offline.** `strataocr dataset repair-references --version 0.3.0` makes the text of every page again from the import cache and writes a new folder. Pages, images, splits and order stay the same. Version 0.2.0 is only read and stays usable.
3. **Reviewers compare the references with the scans.** They are AI agents that look at the page images, not people. `configs/datasets/wikisource-reference-review.yaml` holds, by page, regions to ignore and reference lines to remove.
   - The reviewer looks at no reading and no score. Text that is hard to read or was read wrongly is never a reason.
   - Each entry has the SHA-256 of the text that was reviewed. If the text has changed, the build stops.
   - A review cannot correct letters in a line. Typing errors in the transcription stay and count against us.
4. **Scoring.** A recognised word whose centre lies in an ignore region is not scored. For a split with regions the report gives both numbers: `metrics` (with regions, the main score) and `metrics_without_ignore_regions` (every word scored).
5. **Drawn rules.** Words made only of three or more rule characters (`_`, `-`, `=`, en dash, em dash, box drawing) are left out on both sides, only when the manifest says `scoring: {drop_drawn_rules: true}`. Version 0.2.0 does not. Rows of dots still count.
6. **Readings are kept.** `evaluate-pages` stores the text and lines of every page in `artifacts/page-texts/<report name>.jsonl.gz` (not in git). `strataocr rescore-pages FILE --manifest M` scores them against another version without a model. The report is marked `rescored` and never goes into a model's evaluations.
7. **Both versions are reported.** When 0.3.0 is first used, the same reading is scored on 0.2.0 and on 0.3.0, and both numbers are published together. Reports of different versions are never compared; `compare-pages` refuses that.
8. **An easier version cannot open a release gate.** When a language has test reports on several versions, P10 and the `supported` status
   use the version with the highest upper bound.

## The reviews (2026-12-26)
- **Method, the same for both splits:** six AI reviewers looked at all scans of a split beside their references. They were told not to open any
  reading, report or error analysis. A seventh one tried to refute every mark and looked at 24 pages that were called complete.
- **The validation pages were reviewed twice.** The first reviewers had looser instructions than those of the test pages, and the check found something
  small on 2 of 24 complete pages. So new reviewers did all 220 pages again, blind, with the instructions used for the test pages. They found 95 of the
  98 earlier marks again and 25 new ones (most often a skipped word, footnote numbers, printed ornaments). This time the check found nothing
  on its 24 pages. The marks are the union of both reviews.

| | validation | test |
|---|---|---|
| pages reviewed | 220 | 215 |
| ignore regions | 123 on 52 pages | 168 on 85 pages |
| reference lines removed (not printed there) | 5 | 9 |
| footnote lines added by the importer repair | 9 on 6 pages | 28 on 10 pages |
| marks refused by the check | 1 region in each review | 8 of 176 marks |
| complete pages looked at again, with something missed | 0 of 24 | 0 of 24 |

- **What the review cannot fix:** watermarks behind text have no clean box, and faults inside a line stay (a placeholder such as "[illegible words]", wiki
  markup on some test pages, typing errors). They count against the reader, as before.
- The test pages carry more regions per page than the validation pages, mostly library footers, page numbers and running heads the transcribers left out.
  The test split was reviewed by reviewers only: no reading of a test page was made or opened for it.

## Evidence (2026-12-26)
- The old importer code reproduced all 435 pages of 0.2.0 exactly.
- With the repair, 6 of 220 validation pages gain 9 lines and none loses one. All 9 are printed footnotes, checked on the scans. In the test split 10 of 215 pages gain 28 lines (counted only, not looked at).
- Drawn rules in the references: 13 words (395 characters) on 6 validation pages, 15 words (301 characters) on 10 test pages.
- For a dataset without regions, the old and the new evaluator gave the same report on 40 real pages with a made-up reading, apart from times.
- Rescoring against the same version gives the same numbers (tested).

## Alternatives
| option | why not |
|---|---|
| Correct 0.2.0 in place | every earlier report would lose its meaning |
| Leave out pages with bad references | hides hard pages and changes the set |
| Correct the letters of the transcriptions | we would be writing our own answers; that belongs on Wikisource |
| Drop rows of dots too | they are printed, and the reader should read them or be charged for them |

## Risks
- Ignore regions can be misused to hide mistakes. Against that: fixed criteria, a reason for each region, counts in the manifest and in each report, and the score without regions beside the main one.
- Regions work word by word, by the centre of a word, because a transcriber can skip a sentence in the middle of a line.
