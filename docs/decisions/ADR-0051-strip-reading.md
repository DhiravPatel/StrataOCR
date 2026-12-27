# ADR-0051: Read strips of neighbouring words as one more vote

## Status
**Proposed (2026-12-27).** Built, tested and checked by a second reviewer, off by default. The numbers below are CPU readings of held-out training pages.
**Official run (2026-12-27, real validation, `rec-v20-wide`):** with two readers 0.0595 -> 0.0566, difference -0.0029 [-0.0037, -0.0022], all ten
languages better; with three readers and the second look 0.0577 -> **0.0563**, -0.0014 [-0.0018, -0.0010], eight better, none worse. The same on
references 0.3.0 (best 0.0439). Before it is switched on: timing on a quiet host and a new calibration.

## Context
Every recognizer reads one word at a time. A word box can cut off a letter, and its crop shows nothing of the words beside it. Another
look at the same word helps: a third reader and a wider crop both did (ADR-0041 amendment). A strip of several words is such a look, and
the main recognizer can read it without any training.

A prototype with `rec-v19-wide` gave -0.28 points of page character error [-0.40, -0.18] on top of two readers (149 pages) and -0.13
[-0.21, -0.05] on top of three readers and the second look (108 pages).

## Decision
1. **One setting.** `strip_words` is the largest number of words in a strip, 2 to 12. `None` (default) is off, and the setting then does
   not count in the calibration fingerprint. It was measured with 6. It needs the language model (`lm_weight`), like the second look.
2. **Plan** (`strataocr/pipeline/strips.py`). A strip holds neighbouring words of one line. It ends before a gap wider than 2 word
   heights and at 1024 pixels of width. The next strip starts 2 words back. A word that stands alone is read as before.
3. **Cut.** The recognizer's letter probabilities over time are cut at the gaps between the words: at the space the recognizer saw near
   the gap if it is more likely than not, else in the middle of the gap. A word takes its piece from the strip that shows a neighbour on
   both of its sides.
4. **Spaces.** Before the first and after the last letter of a piece the space counts as "nothing". Between letters it stays, for a box
   that holds two words.
5. **Vote.** The piece counts like the reading of one more recognizer. A sure word on which the strip disagrees is opened again. A piece
   with too few time steps for the main reading has no say: it would rule the word out however well the others read it.
6. **Read once.** The same pieces are used when words are read again with other margins or in the page's script. Strips are cut from the
   same straightened image as the words and use the fixed batch shapes (ADR-0046), at most 8 at a time.
7. **Scores stay the main recognizer's.** The page direction is decided from them, so strips cannot turn a page.
8. **Sideways words are in no strip** when `vertical_min_aspect` is set.

## Results (CPU, 2026-12-27)
`rec-v19-wide` with the RC11 partner and word counts `old-books-v2`, on the validation split of `strata-train-wikisource-r3` without the
6 books that also occur in training words. Two sets of pages: 45 by the builder and 40 others by the reviewer, 49 books in all.
Intervals are resampled over books.

| Page character error | Pages | Off | On | Change in points | Pages better/worse |
|---|---|---|---|---|---|
| Builder's pages | 45 | 7.75 % | 7.45 % | -0.31 [-0.46, -0.17] | 29/9 |
| Reviewer's pages | 40 | 12.81 % | 12.57 % | -0.24 [-0.39, -0.10] | 28/10 |
| Together | 85 | 10.25 % | 9.97 % | -0.27 [-0.39, -0.16] | 57/19 |
| Together, spaces ignored | 85 | 8.20 % | 8.00 % | -0.21 [-0.32, -0.11] | 54/21 |

CPU time per page rose from 32.6 to 40.2 seconds, +23 % [+19, +28] (builder's pages).

| Language | Pages | Errors off | Errors on | Change in points | Pages better/worse |
|---|---|---|---|---|---|
| Bengali | 5 | 239 | 236 | -0.09 | 3/1 |
| English | 10 | 847 | 793 | -0.26 | 8/1 |
| Gujarati | 8 | 743 | 721 | -0.23 | 3/5 |
| Hindi | 12 | 2,935 | 2,913 | -0.12 | 10/1 |
| Kannada | 6 | 535 | 504 | -0.52 | 4/1 |
| Malayalam | 4 | 1,056 | 1,023 | -0.77 | 3/1 |
| Marathi | 12 | 742 | 685 | -0.42 | 8/2 |
| Punjabi | 13 | 2,333 | 2,326 | -0.06 | 8/3 |
| Tamil | 7 | 271 | 261 | -0.15 | 3/3 |
| Telugu | 8 | 1,165 | 1,115 | -0.43 | 7/1 |

- No language gets worse in sum, but 2 to 7 books each are too few to judge one language alone.
- The cuts are right: of 3,058 gaps between words on 16 pages, 2 gave a letter to the wrong neighbour.
- With the setting off, results were identical to those of the code before it (15 comparisons).
- No page was turned differently. Some word scores differ between off and on: a strip can change a word into or out of a foreign script,
  and only words in a foreign script are read again in the page's script.
- The number of pages was lowered twice because the machine was overloaded, and results were looked at on the way.

**Tried and rejected.** When the strip reads another script than the main reader, it can only support marks and digits, and the word can
lose its letters before it is read again in the page's script. Leaving such strips out was slightly worse: +0.05 points [0.00, 0.13] on
43 pages. The cases looked at were mostly specks and stains, which the vote helps to remove.

## Consequences
- No new model and no training. A main reader trained later also reads the strips; the gain must then be measured again.
- Every page with neighbouring words needs one more pass of the main recognizer. On three pages the strips had about half as many pixels
  as the word crops (27 % to 70 %). GPU time is not measured.
- The pieces are kept until the page is done, about 75 MB for 1,000 words (calculated).
- The gain is smaller beside a third reader and the second look. That combination was measured with the prototype only.
- A strip can also spoil a word: 19 of 85 pages got worse, by at most 5 errors except for one unreadable engraved caption (+11). Weak
  spots are very long words printed without spaces and very small, blurred print.
- The main reader never trained on strips and often leaves out commas and full stops inside them. The other readers mostly outvote this.
- The confidence calibration must be fitted again before the setting is switched on.

## Before it is switched on
`evaluate-pages` on real validation with and without `--set strip_words=6` on the same code and readers: better, paired interval excluding
0, no language clearly worse. Then the time per page on a quiet host, a new calibration, and `strip_words: None` in the `fast` profile.
