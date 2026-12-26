# ADR-0030: Narrow-gutter columns in reading order, and newspaper/journal synthetic pages

## Status
**Accepted (2026-12-06), session 29.**
- Pipeline part: implemented, tested, measured, on by default.
- Data part: generator and dataset done.
- Layout model `layout-v3-mix` (T-092): trained and registered experimental. In session 29 it was **not activated**,
  because it was worse on real books in three languages ("Layout model" below). **Amended 2026-12-07 (session 30):**
  with the region merging of ADR-0031 it is within noise on real books with no language worse, and it is now the
  active layout model. See ADR-0031.

## Context
The owner compared StrataOCR with a hosted OCR product on two scanned pages: a two-column chemistry journal page and a
Malayalam broadsheet. On the journal page the served pipeline read **straight across both columns**, alternating left
and right lines. Two independent causes:
1. `group_lines` joins words whose gap is below 2.5 × the median word height. Letterpress and journal gutters are
   about 1–1.5 × (18.5 px against a 14 px word height on that page), so one "line" spanned both columns.
2. Inside a layout region, lines were ordered top-to-bottom only. The layout model returned one `paragraph` region
   covering both columns, so even correctly split lines would have alternated.

Ordering the blocks had a third weakness. When no whitespace cut separates a set of blocks, XY-cut falls back to
top-to-bottom. A full-width heading between two column sections, or a stray small region, blocks every cut. A
right column that starts a few pixels higher is then read first.

The real evaluation set (Wikisource books, ADR-0026) has almost no multi-column prose. So it can show that a change is
**not worse** on books, but not that it helps on journals or newspapers.

## Decision
### Pipeline (`strataocr/pipeline/reading_order.py`, `PipelineConfig`)
1. **Gutter split** (`gutter_split`, default on; `split_at_gutters`). A gap inside a line is a gutter when all hold:
   - it is at least 0.6 × the median word height **and** at least 2 × the median of the line's other spaces;
   - a narrow probe (0.1 × height, tried at the gap's middle and 0.3 × height left of the next word) stays free of
     words over a vertical run with **at least 5** line pieces on each side;
   - the median width of those pieces is at least 6 × height on both sides.

   Only lines that lie in a `paragraph` region, or in no region, may be split. Lists, tables and forms keep whole
   rows.
2. **Column order inside paragraph regions** (`region_column_order`, default on). The lines of a `paragraph` region
   are ordered by XY-cut inside the region. When they form side-by-side columns, the region becomes one block per
   column. Other region types keep top-to-bottom order. Blocks are ordered by the box of their lines, not the layout
   box, which can reach across a gutter.
3. **Column gap** (`column_gap`, default 0.5 × height; was a fixed 1.5). Line boxes jitter by a few pixels, so the
   chemistry page's gutter is 11.1 px between line boxes.
4. **Topological fallback** (`topological_order`, default on; `topological_order()`, after Breuel 2003). For sets no
   cut splits, A precedes B when:
   - they overlap horizontally (≥ 20 % of the narrower) and A is higher; or
   - A lies left of B and no box between them vertically overlaps both.

   Ties resolve top-to-bottom.

Until ADR-0045 these settings only regrouped and reordered the same words with the same scores. They now also decide which
lines are dropped, so since 2026-12-26 they are part of the calibration fingerprint again.

### Synthetic data (`strataocr/synthetic/pages.py`, ADR-0008 rules)
5. **Two new layouts, `newspaper` and `journal`**, outside `LAYOUTS`, so the default mix and every earlier dataset are
   byte-identical. A test re-renders layout-v2 and layout-r2 pages and compares the bytes.
   - **Newspaper:** a masthead (title) with optional boxed ears and a ruled dateline (header). Then 4–7 justified
     columns with 0.7–1.6 × body gutters, packed with articles that span 1–4 columns. Each article has a headline
     and deck (heading), an optional photo (smooth tone field, sometimes halftone) with a caption, rules between
     articles, and boxed advertisements (figure, with their words).
   - **Journal:** running header and folio, section masthead, author line, centred title. Then bands, each with an
     optional heading centred across the columns and 2–3 justified columns (0.8–1.8 × gutters). The last column may
     hold labelled line-art structures (hexagon rings and bonds) or charts with captions.
   - Words inside advertisements and diagrams belong to their figure block (categories `ad`, `diagram_label`).
6. **Dataset `strata-synth-layout-v3`** (`configs/synthetic/layout-v3.yaml`): seed 97531, 14 classes, newspapers and
   journals at weight 3 each, plus a smaller share of every earlier layout. Train 2000 / validation 120 / test 160
   pages. Validation passed.

### Calibration fingerprint (bug fix)
7. `layout_min_area` (session 28) was not excluded from `config_fingerprint`. That changed the fingerprint of the
   default configuration, so **the served pipeline silently stopped filling `calibrated_confidence`** from session 28
   on. Layout and reading-order settings were then excluded (included again since ADR-0045); the stored calibration matches again (verified on a page).
   A new test makes every `PipelineConfig` field choose a side, either fingerprinted or ignored, so this cannot recur.

## Evidence
### Real books (Wikisource **validation**, 220 pages, 120 books; paired bootstrap over books)
| Run | Page CER | Δ vs off |
|---|---|---|
| Columns off (`--set gutter_split=false --set region_column_order=false --set column_gap=1.5`) | 0.318742 | – |
| First version (3-row gutters, lists split too) | 0.325856 | **+0.0071 [+0.0033, +0.0124], worse** |
| **Final** | **0.318123** | −0.0006 [−0.0016, +0.0003], within noise; no language worse |
| Final without topological order | 0.318962 | final vs this: −0.0008 [−0.0017, +0.0001] |

Word recall is identical in every run (0.296246), so only the reading order differs. The off run reproduces session
28's 0.318742 exactly.

**Analysis of the first version (validation only)** found three failure modes, each fixed by a rule above:
- **Tables of contents and book lists** in `list` regions were split and read column-wise. The reference reads them
  row by row, even a two-column index. Fix: paragraph regions only.
- **Rivers in single-column letterpress.** On a Gujarati page with wide word spacing, aligned spaces over 3 rows
  passed as a gutter. Fix: 5 rows, and 2 × the line's own spaces.
- **Line numbers in the margin of a legal text.** These remain a known topological-order trade-off; the paired test
  still favours topological order overall.

Reports: `benchmarks/reports/real/candidates/strata-real-wikisource-0.2.0-validation-cols-{off,on,on2,on2-notopo}.json`
and `benchmarks/reports/real/comparisons/columns-validation.json`. The test split was not used.

### Multi-column pages (synthetic, layout-v3 **validation**)
`scripts/columns_order_eval.py` runs the served pipeline (active models, including the active 10-class layout model)
on one layout of the validation split, once with the column settings off and once on. It reports reading-order
accuracy: the share of matched word pairs in ground-truth order.

| Pages (validation) | Off | On |
|---|---|---|
| Journal, 24 pages | 0.677 | **0.752** |
| Newspaper, 47 pages, all word pairs | **0.909** | 0.873 |
| Newspaper, pairs within one article (`--within-article`) | 0.836 | **0.890** |

Word accuracy and E2E CER are identical between off and on, because only the order changes.

**Why the newspaper rows disagree.** The ground-truth order *between* newspaper articles is the generator's packing
order: it always fills the shortest column next, so it runs roughly top-to-bottom across the page. Reading
top-to-bottom matches that by construction. Reading column by column is penalised for crossing articles, although
no reader shares a single order between articles. Within an article (headline, deck, photo, caption, then its
columns) the order is unambiguous, and there the column handling is clearly better.

Reports: `benchmarks/reports/columns/{journal,newspaper}-validation-{off,on}-fast*.json`.

**Evaluator speed-up.** `e2e_eval` now scores only predictions whose boxes overlap each reference word's box.
Polygons with disjoint boxes have IoU 0, and the scan order and tie rule are unchanged. Re-running the journal "off"
setting gave identical metrics (`journal-validation-off.json` vs `-off-fast.json`) in a fraction of the time.

### Owner's pages (qualitative, not a metric)
The chemistry journal page now reads in this order:
1. left column, then right column;
2. the "Fluoroaromatics" heading;
3. the lower left column;
4. the lower right column with its structure names and drawings.

Before the change, every line alternated between the columns.

## Layout model `0.1.0+layout-v3-mix-20261206-170514` (T-092)
Training: `strataocr train --config configs/layout/v3-mix.yaml` (14 classes, random init, layout-v3 + layout-v2 +
layout-r2 train splits, 5250 steps on MPS). The active model is `0.1.0+layout-smoke-20261125-145502` (10 classes).

| Held-out set | Active F | New F | Note |
|---|---|---|---|
| layout-r2 validation (60 pages) | 0.960 | 0.953 | −0.007, inside the 0.02 margin; page_number F 0.889 → 0.833 |
| layout-v2 validation (120 pages) | 0.848 | **0.911** | list precision 0.33 → 0.83, table 0.76 → 0.85, figure 0.71 → 0.89 |
| layout-v3 validation | 0.226 | – | refused by `strataocr evaluate`: the split selected the checkpoint |
| **layout-v3 test** (160 newspaper/journal-heavy pages, read once) | 0.290 | **0.616** | paragraph 0.14 → 0.40, heading 0.38 → 0.78, table 0.08 → 0.86, figure 0.31 → 0.82 |

Real books (Wikisource **validation**, paired over books, columns on in both):
page CER 0.318123 → 0.321311, **+0.0032 [−0.0007, +0.0080]**, within noise overall, but **worse for en
(+0.0025), pa (+0.0297) and te (+0.0077)**; better for gu and ml. Word recall is identical, so only the reading order
changes. Diagnosis (validation only): the new model cuts real book pages into many more small `paragraph`/`table`
regions (a Marathi page: 3 → 11 paragraphs; a Kannada page: 1 → 13). On a Punjabi publisher's book list it adds
paragraph regions, whose lines may then be split at gutters. The synthetic training pages never look like these
pages.

Synthetic reading order with the new model (layout-v3 validation, columns on; this split selected the checkpoint, so
these are optimistic): journal 0.752 → 0.759; newspaper all pairs 0.873 → 0.830.
Within one article (`--within-article`): **0.890 with the active model → 0.846 with the new one** (columns off: 0.836 →
0.781). Its better region boxes do not yet give a better order. More and smaller regions give the block ordering more
chances to jump between articles.

**Decision.** Not activated: the rule is "at least as good on the same held-out split", and three languages are worse
on real books. The model is registered as `experimental` and can be chosen per run:
`strataocr ocr image page.png --layout 0.1.0+layout-v3-mix-20261206-170514` (also `ocr pdf`, `batch`,
`evaluate-pages`). Results record the layout model used. On the owner's Malayalam broadsheet it finds 12 article
headings (active model: 1), tight photo boxes and no false tables or form fields. It still misses many body-text
areas and puts the lead headline inside a figure box: better, not yet good. Measuring real newspapers needs annotated
pages (T-040). The next lever is real layout annotations or synthetic pages that look like real books, not more
synthetic newspapers.

Reports: `benchmarks/reports/layout-v3-mix/{new,old}-strata-synth-layout-{r2,v2,v3}-{validation,test}.json`,
`benchmarks/reports/real/comparisons/layout-v3-mix-validation.json`,
`benchmarks/reports/columns/*-layout-v3*.json`.

## Consequences
- Multi-column prose reads column by column. Lists, tables of contents, tables and forms are unchanged.
- The four settings can be switched off per evaluation (`--set`), and are recorded in reports.
- Layout quality on newspapers is still limited by the layout model. The newspaper/journal data and the T-092 model
  target that, but real annotated newspapers are still needed to *measure* it (T-040).

## Amendment 2 (2026-12-26): headings over the gutter (T-119)
On a Telugu page with poems in two columns, the first column was read before the heading above it, and the second column of one poem after
the first column of the next. The headings are short and centred: they lie in the gutter and share less than 20 % of their width with
either column, so `topological_order` saw no relation. Two cases now count as horizontal overlap:

1. **A heading over the gutter gets the width of the columns** (`_headings_as_wide_as_columns`) when it stands alone in its row (no text or
   picture beside it), starts and ends inside the columns, and covers the middle of the gap in at least two rows and in most rows on one side
   of it (within 20 x the text height). Not when something with text or pictures on both sides stands in its place: that is a middle column.
2. **A box wholly above another that touches its width at all**, unless it continues a column at its left (something at least 0.3 x as wide,
   level with it or within half a height).

**Evidence** (replay of saved readings of the whole pages with the assembly code of today, before against after):
- 220 real validation pages: 75 fewer errors (-0.03 points of page CER); 5 pages better, 1 worse by 3 characters.
- 200 other held-out pages: 59 fewer errors; 4 better, none worse. The page the task came from is one of them (-39).
- 102 freshly drawn synthetic pages (seeds not used while the rule was made; true regions and words; share of word pairs in the right order):
  journal 0.9547 -> 0.9547, newspaper 0.7443 -> 0.7444, simple columns and books unchanged; no page loses more than 0.0003. Without regions one
  journal page loses 0.003 and three pages gain. So the rule does nothing for newspapers; it only had to be harmless there.
- The rules were chosen on these real pages, so the gain is optimistic. The official validation run has not been done with them.

**Rejected on the way.** One row as evidence for a heading (334 more errors on an English page). The first versions
mixed up pages with three columns, pictures beside text or short lines (up to 0.25 of the word pairs of a page); each case is a test now. They
also gained on newspapers (0.746 -> 0.774 on 69 pages), and the safe conditions gave that gain up.

The setting `topological_order: false` switches this off together with the rest of the function. Word texts and scores do not change.
