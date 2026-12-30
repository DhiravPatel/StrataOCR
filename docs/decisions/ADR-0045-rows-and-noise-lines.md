# ADR-0045: Read lists row by row, drop noise lines, and finish column splits

## Status
**Accepted (2026-12-25), session 43.** Amends ADR-0030, ADR-0031, ADR-0037 and ADR-0043. Implemented and tested
(`row_merge_width`, `min_line_score`, `edge_mark_score`: `tests/unit/test_row_merge.py`; `orientation_min_letters`:
`tests/unit/test_orientation.py`; `danda_strokes`: `tests/unit/test_danda_strokes.py`;
`det_split_tall`: `test_split_lines.py`; `orientation_words`: `test_orientation_words.py`; `skip_outside_page`:
`test_page_edges.py`; warnings, turned and skewed pages: `test_dropped_marks.py`). Reviewed by agents and corrected on
2026-12-26 (see "Review fixes" under Evidence).

## Context
With RC11, 37 of the 220 real validation pages held 45 % of all character errors. On many of them the words were read
correctly but came out in the wrong order, or text was added:
- The layout model often labels each column of a book list or index ("title - author - price") as its own region. The
  regions are then read one after the other, so the page reads column by column.
- Inside tables, lines were sorted by their vertical centre, so cells of one row that differ by a pixel changed places.
- Drawings, borders and the edge of the neighbouring page were detected as text and read with low scores.

## Decision
1. `row_merge_width: 14.0`: side-by-side units become one unit, read row by row, when at least one is a table, form or
   list and none is a caption, the narrower one's median line is under 14 x the median word height, and at least 60 % of
   the lines of the unit with fewer lines sit level with a line of the other. Unless both are tables, forms or lists, the
   wider one's median line must be under that limit too, or it must have fewer lines than the narrower one, which must not
   be a list: running text beside a word, a short column or a side list (the skills of a CV) stays apart. Tables, forms and lists are always read in rows (`row_order`).
2. `min_line_score: 0.5`: lines whose mean word score is lower are dropped, with the page warning
   `noise_lines_dropped`. A page that would lose more than three quarters of its words keeps everything.
Both can be switched off (`null`). `min_line_score` changes which words are output, so it is part of the calibration
fingerprint: calibrated confidence is `null` until the calibration is refitted. So are
`row_merge_width` and all other layout, column and region settings: they decide what a line and a table is, and with it which
noise lines and edge marks are dropped and which words get a danda.

3. `split_at_known_gutters` (part of `gutter_split`): a line still running across a column gutter is split where at least
   three rows nearby already have two lines side by side with their gap at the same place. `split_at_gutters` misses
   justified lines, whose word spaces are as wide as the gutter; one such line then reads as a full-width heading and
   breaks the column order around it.
4. Two tables, forms or lists whose boxes overlap (a long heading row reaches over the next column) also join under
   rule 1 when no line of one lies on a line of the other.
5. `edge_mark_score: 0.7`: words without a letter or digit at either end of a line are dropped when they score lower;
   a line made only of them goes. The page warning `edge_marks_dropped` gives their number; a page on which nothing is left
   also gets `no_text_detected`. Part of the calibration fingerprint, like `min_line_score`.
6. `orientation_min_letters` (**off by default**, `0`): when set to 20, a page is turned only when the turned sample (24 largest words) holds at least this
   many letters in words scored `low_confidence` (0.6) or better, and no less such text (letters x score) than the
   upright sample. Without that the page stays as scanned. Part of the calibration fingerprint. It is off because it
   gave no measured gain (see Evidence) and leaves pages with little text, scanned sideways, unturned.
7. `danda_strokes: true` (`pipeline/danda_strokes.py`): in Devanagari, Bengali and Gurmukhi lines, a lone vertical stroke
   that stands just right of a word ending in a letter, outside every word box, is added to that word as "।" (two level
   strokes: "॥"). It must be about as tall as the text, thin and solid, end inside the line, stand clear of the word and
   have nothing else between it and the next word. Strokes that run past the line or go on just above or below it (table
   rules, margins, page borders, "!") do not count, and tables are left out. The recognizer did not read the danda, so
   the word keeps its score and the danda takes the word's lowest character score. Part of the calibration fingerprint.
8. `det_split_tall: 2.0` (`detection/split_lines.py`): touching strokes or dirt can join words of neighbouring lines into
   one detector component; the box then covers several lines and reads as garbage or nothing. Components whose short
   side is over 2 x the page's word height are cut again, at higher probabilities and through thin necks. The cut is
   kept only when it puts parts one above the other, so large headings stay whole. Part of the calibration fingerprint.
9. The page direction is judged on the largest boxes of ordinary text size (`orientation_words`): boxes thicker than
   twice the page's median text only fill up the sample. Before, it was judged on the 24 largest boxes, which on a page
   with a drawing are pieces of the drawing. No setting: it replaces the old sampling.
10. `skip_outside_page: true` (`pipeline/page_edges.py`): boxes that are not on the page are left out before reading, with
   the page warning `outside_page_ignored`. These are boxes lying mostly on a dark area joined to the image edges (scanner
   bed, table), and the strip of a facing page: a column of at most 18 % of the page width with at least five lines cut off
   by the side of the scan, over at least 30 % of its height, and an empty margin of 2 x the text height next to the page's
   own text. A page that is dark itself is left alone. Boxes are always judged on the page as scanned, also after deskewing
   and turning, and the warning counts the marks left out of the detection that was read. A column at the side whose words
   are level with the page's rows (centres within 0.25 x the text height for at least 80 % of them, measured on the
   straightened page) is a table column and stays. Part of the calibration fingerprint.
11. `gutter_short_side: 0.5` (part of `split_at_known_gutters`): one side of a gutter may be as short as half a word height,
   the last line of a paragraph, when at least six rows nearby show the gutter and the gap covers 60 % of theirs. Before,
   such a line stayed glued to the next column and broke the order of the page. Part of the calibration fingerprint.
12. `join_cut_words: 5.0`: two neighbouring words of a Tamil, Telugu, Kannada or Malayalam line less than 0.2 word heights
   apart become one when the word counts (ADR-0047) find that at least e^5 times likelier. Not in tables, not over line
   ends or hyphens, no effect without active word counts. Part of the calibration fingerprint.

## Evidence
Real validation, full pipeline, RC11 recognizer + RC9 partner, paired over 120 books
(`comparisons/rows-noise-vs-rc11-validation.json`): page CER 0.0959 → 0.0861, **−0.0098 [−0.0168, −0.0049]**; word recall
−0.0006 [−0.0010, −0.0003]. Nine languages better, English within noise, none worse.

Replay on the same pages: rows alone 0.0915, noise lines alone 0.0915. Thresholds 0.40 to 0.60 all gave 0.0861 to 0.0869.

Check on 200 pages the rules were not tuned on (validation split of the round-3 training pages, 20 per language):
0.1753 → 0.1710, 122 pages better, 8 worse, no language worse. **The gain there is less than half as large**, almost all
of it from dropping noise lines, because few of those pages are lists. Expect the smaller gain on ordinary book pages.

Rule 3 was found and tuned on those 200 pages (six are from one two-column Telugu journal), so its gain there is not
an independent measurement: 0.1710 → 0.1321, 8 pages better, none worse (replay). The 220 real validation pages have no
such page: 0.0861 unchanged, no page changes.

Rules 4 and 5 (replay, on top of the others): real validation 0.0861 → 0.0832 (rule 4) → 0.0813 (rule 5; 73 pages better,
13 worse); the 200 other pages 0.1320 → 0.1303. Most of rule 4's gain comes from one page, so treat it as a repair of a
visible fault rather than a measured average gain. The full pipeline run of rules 1 to 5
gave 0.0814 against 0.0959 for RC11 as served: −0.0146 [−0.0235, −0.0079]
(`comparisons/rules-1-5-vs-rc11-validation.json`).

Rule 6. Two upright English posters were turned 270 degrees. The detector finds only 12 to 16 marks in the drawing in
any direction, they read as dashes, dandas and single letters, and the direction was chosen by their mean score alone
(0.481 upright, 0.575 turned), which a well-read dash raises as much as a word. Letters read confidently, 30 real
validation pages at 0/90/180/270 (2 posters, 20 ordinary pages, the 4 with the least text, 4 low-scoring ones):
- posters: at most 8 in any direction; the other pages the right way up: at least 58, except two samples below.
- The 28 other pages stay upright, and of their 84 turned copies 82 come back upright, exactly as with the old rule.
  Every limit from 10 to 50 gives the same counts; 60 loses three. The two failures (one Gujarati, one Tamil page
  turned 90 degrees) are older than this rule: the skew estimate of the sideways page is wrong (17 and 13 degrees), so
  no direction reads well.
- The rule can only refuse turns, and three of the 420 replayed pages were turned: the two posters and, among the 200
  other pages, a Punjabi page with a drawing of a bird, on which the rule was not tuned. All three now stay upright.
- **It does not lower the error count**: full pipeline 180 → 185, 153 → 159 and 667 → 674 errors. The posters are light
  letters on a dark ground, which the detector misses in every direction. With the image inverted (one try), they fall
  from 185 to 95 and from 159 to 102 errors. Reading dark pages inverted is not part of this decision.

Rule 7 (replay, on top of rules 1 to 5): real validation 19,594 → 19,437 errors (−157, −0.0007 [−0.0011, −0.0003] over
books), 40 pages better, none worse: Punjabi −55, Bengali −52, Hindi −50, Marathi 0. The 200 other pages 33,366 →
33,176 (−190, [−0.0013, −0.0003]), 44 better, 3 worse by one error each: Bengali −66, Punjabi −47, Hindi −44, Marathi
−33. All additions that did not lower the error count were looked at: they were printed dandas the reference lacks or
places differently, and "!" read as "।". Two parts were added after looking at pages: "॥" (seen on the 200 other pages,
13 more errors removed there) and the test for "!" whose dot touches the stem (set on validation). No table rule,
margin or border was taken for a danda on either set. The full pipeline gives the replayed counts on the two pages
compared.

Rules 6 and 7 together: real validation 19,594 → 19,448 errors (page CER 0.0813 → 0.0807), the 200 other pages 33,366 →
33,183 (0.1303 → 0.1296).

**Full pipeline run** of rules 1 to 5 and 7 (`comparisons/rules-1-7-vs-rules-1-5-validation.json`; rule 6 off, rule 8 off,
with the fixed batch shapes and the new LSTM path of ADR-0046): page CER 0.0814 → 0.0807, **−0.0007 [−0.0011,
−0.0004]**, word recall 0.7737 → 0.7778 (+0.0041 [+0.0022, +0.0065]). Bengali, Hindi and Punjabi better, the others
within noise. This matches the replay, so ADR-0046 did not change accuracy.

Rule 8, full pipeline without rule 9 (`comparisons/rules-1-8-vs-rules-1-7-validation.json`): page CER 0.0807 → 0.0779, −0.0028
[−0.0073, +0.0010], **within noise**: 18 pages better (942 → 540, 532 → 366, 153 → 96 errors) and 18 worse, most by under
10 errors. One page lost all its words (122 → 350 errors): the pieces cut from its drawing became the 24 largest boxes and
the page was turned upside down. That led to rule 9. Known cost: letters of very large poster headings can be cut in two.

Rule 9, page direction with rule 8 on, all 220 validation pages at 0/90/180/270 degrees: the old sampling gets three pages
wrong in every direction, the new one two, the light-on-dark posters of rule 6. No page became worse. The page that showed
the fault is one of the 220, so this is a check for harm, not an independent measurement.

**Full pipeline run of all rules** (`comparisons/rules-1-9-vs-rules-1-7-validation.json`): rules 8 and 9 together 0.0807 →
0.0767, **−0.0040 [−0.0082, −0.0010]**, word recall +0.0014, no language worse; 19 pages better, 17 worse (the worst by 25
errors). 402 of the 962 errors removed are on one page. Against RC11 as served (`rules-1-9-vs-rc11-validation.json`):
**0.0959 → 0.0767, −0.0192 [−0.0288, −0.0111]**, word recall 0.7747 → 0.7791, nine languages better, English within noise.

Rules 8 to 10 on 200 further pages (20 per language, 58 books of the round-3 validation split; full pipeline). None of these
pages was used before, but **50 of the 58 books were** (183 of the 200 pages): the first 200-page check, on which rule 3 was
tuned, came from them. One Telugu book (3 pages) is also in the training data of RC11. Rule 8 0.1484 → 0.1465, −0.0019 [−0.0048, +0.0005], within noise, 17 pages better, 13
worse. The pages that got worse show dark scanner background, which rule 8 cuts into more boxes; that led to rule 10. Six of
the 200 pages carry the wrong text (three pages of a Dutch book with a Hindi translation, three pages of a Punjabi reader
with another page's text) and make 21 % of the errors.

Rule 10 (replay, on top of rules 1 to 5 and 7): the 200 pages of the earlier check 33,176 → 32,422 errors (0.1296 →
0.1266), 20 pages better, none worse, nearly all of it from facing-page strips; real validation 19,437 → 19,429, because its
scans rarely show background. The width of the margin (0.4 to 3 x the text height) and the distance from the side (0.002 to
0.02 of the width) hardly change the gain, so the strict ends were taken to protect the first column of tables.

**All ten rules on the 200 further pages** (full pipeline): 0.1522 with rules 1, 2, 5, 7, 8 and 10 off → 0.1465 without rule
10 → **0.1418** with all, −0.0104 [−0.0201, −0.0003], word recall +0.0036. Without the six pages that carry the wrong text:
0.1238 → 0.1131. Rule 10 alone −0.0047 [−0.0119, +0.0000], mostly one Malayalam book. Rule 10 was made
because of faults seen on these pages, so the part that nothing was fitted to is 0.1522 → 0.1465, −0.0058 [−0.0124, +0.0016],
within noise. On the 17 pages from the 8 books that were never used: 0.1358 → 0.1233, −0.0125 [−0.0399, −0.0034] (rules 1 to
9: −0.0067). Without the Telugu training book: −0.0102 [−0.0195, +0.0001]. **The direction holds on new books, the size is not
settled; the test split decides at the next release.** (Corrected 2026-12-25 after a review: this section first called the
pages untuned and their books unused.)

**Review fixes** (replay of rules 1 to 5, 7 and 10; the 3 turned pages are unchanged in the full pipeline): real validation
19,087 → 19,090 errors, one page better and one worse; the 200 other pages 31,135 → 31,140. Before them, one word labelled as a
form field in one column could pull running text of the other column into its row, a tightly cropped table lost its last
column (12 of 60 boxes with the real detector, now 0), and facing-page strips came back on deskewed pages. Keeping side
lists apart from shorter text costs a further 16 errors on one page of real validation; it was taken for modern documents.

Rules 11 and 12 (replay of stored model output with the RC11 partner and `old-books-v1`, rebuilt and confirmed by an
independent check):
- Rule 11: 2 of 200 pages change (-957 and -516 errors) and one in an older dump (-181); none gets worse. On 515 training
  pages, 124 of them with a gutter, it cuts 11, all at the true gutter by eye. Every page it changed belongs to one
  Telugu journal: a repair of a visible fault, not an average gain.
- Rule 12: 100 validation pages -0.072 points [-0.109, -0.041], 25 pages better, 1 worse. 320 pages not used for tuning:
  -0.080 [-0.123, -0.042] on validation pages and -0.071 [-0.126, -0.017] on the other set, largest loss 3 errors. The gain
  is the same with `old-books-v2`, which leaves out training pages that share text with evaluation pages.
- Full pipeline run on all 220 validation pages (2026-12-26, RC11 recognizer and partner, with `old-books-v2` and the review
  fixes in the same step, `comparisons/strata-real-wikisource-0.2.0-validation-twelve-words2-q-vs-ten-words-q.json`):
  page CER 0.0629 → **0.0622**, −0.0007 [−0.0011, −0.0004]; word recall +0.0027 [+0.0014, +0.0043]. Kannada, Malayalam, Tamil and
  Telugu better, none worse; 59 pages better, 7 worse. The one page losing more than 2 errors (English, 16) is the cost of keeping
  side lists apart (rule 1).

## Consequences
- Word recall falls slightly: a few real words sit in dropped lines. Users who need every mark can set
  `min_line_score: null`.
- A narrow first or last column of a table at the side of the image is still taken for a facing page when its words are not
  level with the rows beside it, for example numbers centred beside text wrapped over two lines (rule 10). A facing page
  whose lines happen to be level with this page's lines is read as text, and so are strips on scans skewed by about 6 degrees
  or more.
- A dark header bar or sidebar that belongs to the page is treated like scanner background, and its words are left out
  (rule 10). Little is lost today, because light text on dark is hardly read.
- Known limits of rule 1: a table with more lines than the running text beside it is still read row by row with that text; a
  one-line heading beside a narrow list is joined to it and loses its type (preventing that costs 97 errors on real
  validation); a single word labelled as a form field beside a wide list in the other column still joins.
- The threshold is on raw recognizer scores, so re-check it on real validation when the recognizer changes.
- The test split has not been read for this decision; it is read once at the next release.

## Amendment (2026-12-27): words cut at line ends (T-127)

13. `join_line_ends` (off; amendment 2026-12-27, T-127): the running text (`Page.text`, TXT, Markdown and HTML) has a word that is printed over a line end in one piece, in the line it begins in. Lines, words, polygons and scores stay as printed, and so do the JSON lines, CSV, ALTO, hOCR and PDF. `Line.whole_word` (result schema 1.7) names the word, in NFC.
   - A printed hyphen joins its two parts. The hyphen goes only when the word counts find the word likelier without it, so "well-known" keeps it. It also stays in a word said twice ("ghar-ghar") and before a capital ("Anglo-Saxon").
   - Without a hyphen, words are joined only in Tamil, Telugu, Kannada and Malayalam, when the counts find one word at least e^`join_line_ends` times likelier than two. The same holds in every script for a mark that may be a misread hyphen (. : ; ? and dashes). Initials and a capital after the mark are left alone.
   - Only inside one text or paragraph block, only when the line reaches the right margin of its block to within one line height (verse and last lines mostly do not), and only into a line below it, not into one that lies wholly to its left (columns read row by row). Not in headings, lists, tables or captions, not over blocks, columns or pages, not with digits or two scripts.
   - No effect without word counts. It does not count for the calibration fingerprint, because words and scores do not change.

### Evidence

Rule 13, replay without a model on pages of the round-3 validation split, without books that gave training words. Read with `rec-v19-wide`, the RC11 partner and `old-books-v2`. Threshold 4.0, chosen on one half of the books of the first 60 pages:
- First 60 pages (48 books): 7,879 -> 7,741 errors, -0.18 points [-0.31, -0.05], 29 pages better, 5 worse. Half used for the choice -0.26 [-0.43, -0.10], other half -0.10 [-0.27, +0.06].
- Independent check on 31 further pages (28 books, 5 of them new; not looked at while the rule was made): 4,243 -> 4,211, **-0.09 [-0.23, +0.07]**, 11 better, 4 worse. This alone is within noise.
- What decides is how the transcription is written. Over all 91 pages (-0.15 [-0.27, -0.02]): the 59 whose transcription is running text give **-0.23 [-0.33, -0.13]**, 36 better, 2 worse. The 32 that keep the printed line ends count a correct joining as an error: +0.03 [-0.29, +0.25], 4 better, 7 worse. Malayalam transcriptions are nearly all of this kind: +52 errors on 9 pages.
- Words on the 31 pages: recall 77.16 -> 77.00 %, precision 74.81 -> 75.74 %. On the 20 running-text pages recall 77.68 -> 78.22 %, precision 75.24 -> 76.84 %.
- Joined places: 175 of 1,505 line ends on the first pages, 3 clearly wrong and 3 unclear; 83 of 738 on the further pages, none clearly wrong, 6 in badly read verse that cannot be judged well. Read by agents, not by native speakers. On the first pages 47 further places have one word in the reference and stay two, mostly compounds.
- Threshold 6.0 on all 91 pages: -0.14 [-0.25, -0.03], no real difference. Wrongly joined neighbours in the transcriptions at 4.0 and 6.0: Tamil 2.6 and 1.0 %, Telugu 5.4 and 2.5 %, Kannada 2.5 and 1.3 %, Malayalam 4.7 and 1.8 %.
- The real pipeline on 4 of the further pages: with the option off the same output as before the change, with it on the same words and lines and the joined words of the replay. About 1 ms per line end.

### Consequences

- **Official run (2026-12-27, real validation, on top of three readers with strips):** 6.0 gives -0.0016 [-0.0021, -0.0010], 4.0 the same; English, Gujarati, Hindi,
  Malayalam and Tamil better, no language significantly worse. 6.0 is the setting to switch on, together with the strips. Judge Malayalam, and every page whose transcription keeps line ends, by looking at the joined places and not by the error count alone.
- Known limits of rule 13: a word cut at the end of a column, block or page stays cut; a word over three lines is joined only in part; a suspended hyphen ("two- and three-fold") and a dash printed close to a word are joined to the next word with their hyphen; a full stop at a line end is lost when both sides also make one word ("here. | after"); when one region covers two columns, only lines at the outer margin are joined.
- `WordLanguageModel.join_gain` (rules 12 and 13) no longer fails on an unknown word of about 70 letters or more. Other values are unchanged.

## Amendment (2026-12-28): spaces that ink and word counts agree on

14. `word_spaces` (off; chosen value 5.0, `pipeline/word_spaces.py`): `evidence` = `WordLanguageModel.join_gain` (log ratio of one word to two) less 20 for every
    word height of white between the inked columns, at most half a word height.
    - Lines not in Tamil, Telugu, Kannada or Malayalam: a word is split at white of at least 0.12 word heights when the evidence is below -`word_spaces`. The place in the text is the
      likeliest cut within 1.3 letters (12 % of a long word) of where the white is, never before a sign or after a virama, and never beside a mark or digit.
    - Tamil, Telugu, Kannada and Malayalam lines: two words are joined when the evidence is above 1. This comes after rule 12, which looks at the gap between the boxes only.
    - Parts of a split word get their own box, per-character scores and word score (the mean of the characters). Not in tables or sideways lines; no effect without word counts.
      Part of the calibration fingerprint when it is on.

### Evidence

Space errors in the best stored reading of real validation (`kn-q-v20-three-strips-ends6`, references 0.3.0, 220 pages, 120 books): 2,521 of 10,194 errors, 1.05 of 4.23 points.

- Settings chosen by replay on 200 held-out training pages (validation split of round 3, 53 books, an older reading): -0.073 points [-0.112, -0.044], 84 pages better, 17 worse.
  Flat around the choice.
- Real validation, replay with the chosen setting: page CER 0.0423 -> 0.0418, **-0.049 points [-0.068, -0.032]**, 69 pages better, 16 worse, 189 places. Splits -0.022 [-0.035, -0.010]
  (Punjabi, Hindi, English, Gujarati), joins -0.028 [-0.044, -0.014] (Telugu, Malayalam, Kannada, Tamil). Marathi one error worse, Bengali unchanged.
  Word recall 85.12 -> 85.47 % (+0.35 [+0.20, +0.51]), precision 85.05 -> 85.44 % (+0.39 [+0.22, +0.56]).
- Tried and left out: cutting unseen words into known ones by the counts alone (worse at every setting, +0.01 to +1.56 points); joining at any distance by the counts alone (worse); a space
  after a mark inside a word (-0.009 [-0.018, +0.001]) and joining lone marks to the word before
  ("॥" gave -0.023 points on the held-out pages and +0.031 on validation, the others nothing sure: books and transcribers differ).

- `_process_page` on 50 held-out page images with stored words in place of the models: with the option off the same output as before the change; with it on 26 pages change, in spaces only;
  median time per page without the models 56 -> 84 ms. **A run with the real models has not been made yet**; do one before switching it on.

### Consequences

- About a twentieth of the space errors go. Much of the rest is lone marks, words the transcriber wrote apart or together differently from the print, and garbled words.
- A reading is judged against the transcription: a split that follows the print can count as an error.

## Amendment (2026-12-29): rows that hold when the word boxes change

The detector trained on real pages (`det-v6-real`) finds more words, but a few pages lost their reading order. Its boxes are higher (median height 1.10 x the served detector's on 105
held-out training pages), every limit in the reading order is a multiple of that height, and a row still broke when one box reached into the next row or some words were not found.

15. `row_tall_words` (off; chosen 1.9): a box more than this x the median height does not decide what is a row. It joins the row whose centre is nearest, the words after it are compared
    with the last word of ordinary height, and it bridges the gap in the other rows it covers. For columns and blocks it is cut to the height of its row; the output keeps the word's own box.
16. `row_hole_white` (off; chosen 1.0): two pieces of a row in running text, at least 2 x the median height apart, are joined when the gap holds print and no white stretch in it is wider
    than this x the median height. Such words were not detected (pen strokes, stains). A gutter is white, also with a drawn rule in it.
17. `row_box_height` (off; 0.9 for `det-v6-real`, not for the served detector): rows, columns and blocks are found with boxes this x as high. It is the inverse of the height ratio above,
    not a value fitted to errors.

`orientation_min_letters: 1` now means only "a turn needs some confident text, and no less than the upright sample". The upright sample is looked up only when a turn would win, so pages
that are clearly upright are still read once. The default stays 0. Rules 15 to 17 count for the calibration fingerprint when they are on.

### Evidence

All numbers are replays: stored words, boxes and layout regions through the reading-order code, without running the recognizers again. Points of page CER, bootstrap over books.

- Rules 15 and 16 chosen on 200 held-out training pages (53 books, served detector, an older reading): -0.295 [-0.769, -0.030], 19 pages better, 3 worse. Flat for 1.7 to 2.6 and 0.8 to 1.3.
- New detector on 27 held-out training pages (22 books; its boxes, words taken from the older reading): rules 15 and 16 -0.356 [-0.644, -0.084]; with rule 17 -0.485 [-0.780, -0.171].
- Real validation, 217 of 220 pages (without the three pages that a detector's run turned): served detector, rules 15 and 16: -0.089 [-0.166, -0.026], 11 better, 0 worse. New detector: rules 15 and 16
  -0.225 [-0.613, +0.008]; with rule 17 -0.313 [-0.723, -0.021], 13 better, 4 worse.
- **The gain with the new detector on real validation comes from pages that were looked at while the rules were made.** Without these: +0.003 [-0.023, +0.034], with rule 17 -0.010 [-0.038, +0.024].
  Served detector without them: -0.061 [-0.132, -0.013].
- Rule 17 with the served detector: +0.042 [-0.096, +0.263] on real validation, one page 221 errors worse. Do not switch it on there.

### Consequences

- Switched off, 47 of 47 replayed pages give exactly the result of the code before. Switched on they cost 1 to 2 ms per page.
- An index printed in two columns whose transcription runs across both (`ws-ml-22fc47c197468d36`) is read column by column with the new detector and counts 229 errors; no rule was made for it.
- Before switching on: an official `evaluate-pages` run with both detectors, and a new calibration.

## Amendment (2026-12-30): marks printed beside a word

871 marks of the references were missing in the best stored reading of real validation (`r1-all`, references 0.3.0) although the letters around them were read: 274 quotes, 259 of `.,;:`,
120 dandas, 107 dashes, 111 others. For 56 % there is ink as small as a mark beside the word and in none of the boxes kept.

18. `loose_marks` (off by default, on in the settings after RC12; chosen 3.0, `pipeline/loose_marks.py`): such ink within 1.3 word heights of a word is taken into the word's crop, and all recognizers read that crop. They only say
    which marks were added before or after the word: marks are added one at a time, up to four, as long as each makes the reading likelier by 3 (log of the ratio, mean over the
    recognizers). The letters stay as they were read, so dirt has to look like a mark to all of them together. Boxes that rule 2, `stray_mark_score` or `drawn_rule_height` left out count
    as free ink, so a real mark next to a word can come back. The mark joins its word without a space, takes the word's lowest character score and leaves the word score alone.
    An opening quote that old books print again before every line of a long quotation is added once per block (`repeats_quote`). The crops are read before words are joined and cut
    (rules 12 and 14), the marks are put in after that, so a mark does not change what is one word. Ink between two lines counts once, for the nearer word (`only_once`). Not in tables or sideways lines. Part of the calibration fingerprint when it is on.

### Evidence

Why the 871 marks were missed:

| Cause | Share |
|---|---|
| Ink beside the word that no detector box covers | about 36 % |
| Ink beside the word with a detector box over it: read as nothing, or dropped by the rules for marks | about 20 % |
| No such ink, none of the three recognizers sees the mark in the word's own crop | 35 % |
| No such ink, at least one of them sees it, but the joint reading lacks it | 9 % (two or more: 5 %) |

The first two are split by the detector's boxes on the 429 of 484 cases on pages that are not skewed. In 120 random cases looked at by eye (without "others"), 15 of the 55 without ink beside
the word are not in the print or are only written in another way, 9 are ditto marks and dashes far off in another column, and 31 are in the crop.

- The gain was chosen by replay on 200 held-out training pages (validation split of round 3, 53 books, an older reading): 3.0 gives page CER -0.098 points [-0.155, -0.057], marks in 463
  places, 89 pages better, 19 worse, none by more than 3 errors. Flat from 2 to 4.
- Real validation, replay with 3.0 on `r1-all` (220 pages, 120 books): page CER 0.0404 -> 0.0398, **-0.062 points [-0.085, -0.042]**, 87 pages better, 18 worse, none by more than 3
  errors. Better in Bengali, Gujarati, Kannada, Malayalam, Marathi and Punjabi; English +0.009 [-0.020, +0.039], the others not sure. Word recall +0.10 [-0.02, +0.23].
  Missed marks 1,062 -> 779, wrongly added ones 213 -> 257, marks read as another one 693 -> 761 (mostly quotes that the reference writes in another form).
  The first version, without the rule for repeated quotes, gave -0.064; that rule came from a held-out page, where the full pipeline had lost 22 errors.
- **Full pipeline with the real models on the CPU**, off against on: 40 random pages of real validation (36 books) 0.0369 -> 0.0362, -0.074 points [-0.117, -0.039], 21 pages better,
  1 worse; 21 held-out training pages 2,092 -> 2,084 errors, 7 better, 5 worse (nothing sure). Letters and their order are the same on all of them. Switched off, 25 of 25 pages gave
  exactly the earlier result (4 of these were read with the code before this change). Median cost 0.9 s a page (22 s without), at most 11 s.
- **Second check, with the best setup so far** (new detector and row rules, `r2-det6-rows17`), same replay: 9,549 -> 9,508 errors, page CER 0.03965 -> 0.03948, **-0.017 points
  [-0.030, -0.005]**, 43 pages better, 21 worse, word recall -0.05 [-0.13, +0.04]; missed marks 793 -> 658, wrongly added ones 230 -> 259. The new detector finds most of these marks itself,
  so about a quarter of the gain is left. On `r1-all` the check gave the numbers above again. A page with much dirt has over 100 crops to read and took about 40 % longer on the CPU.
- 46 additions that raised the error count on real validation were looked at: about 17 are dirt, three are closing quotes given to the next word, the others are in the print.
- Tried and left out: the found mark as a word of its own when it stands apart (-192 errors instead of -253 on the held-out pages), and adding a mark that the recognizers see in the word's own crop but the
  joint reading lacks (13 held-out pages, 9 cases: 1 to 5 errors more at every setting).

### Consequences

- Ditto marks and dashes in a column of their own stay missed, and so do marks inside the box that no recognizer reads: that needs training, not a rule.
- **Official run (2026-12-30, 220 pages, references 0.2.0 / 0.3.0, served detector, three readers):** with `rec-v22-strips` 0.0521 -> 0.0515 / 0.0398 -> 0.0391, -0.0007 [-0.0009, -0.0005], seven
  languages better, none worse; with `rec-v20-wide` -0.0006 [-0.0008, -0.0004]. Word recall +0.0010 [-0.0002, +0.0020]; Kannada -0.0040 [-0.0069, -0.0012]. It is in `profiles.AFTER_RC12`; a new calibration is still needed.
