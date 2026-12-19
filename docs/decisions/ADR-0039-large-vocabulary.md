# ADR-0039: Large real vocabulary and a recognizer that keeps vertical position

## Status
**Model rejected as a replacement for RC8 (2026-12-20), session 40; kept as the second reader of a planned pair.** The
`text: v4` and `height_features` options stay available, off by default. RC8 stays served. The test split was not read.

## Context
RC8 reads real validation pages with a CER of 0.1765. Its errors are spread over most pages, so a better recognizer is
needed, not a fix for a few pages. Three limits were found:

1. **Few real words.** The word lists hold about 1,500 to 2,200 words per language. They cover 12 % (Telugu) to 59 %
   (English) of the words on the real validation pages. Varied words were the largest gain so far (ADR-0037).
2. **The network is underfitted.** At the end of RC8's training the training loss (about 0.2) was no lower than the
   validation loss (0.144), with 2.3 million parameters and 86 % of synthetic validation words read exactly.
3. **Vertical position is averaged away.** The last feature map has three rows, and the network takes their mean. Whether
   a mark stands above or below the letter is what tells many Indic vowel signs apart.

## Decision
### 1. `text: v4`
`strataocr/synthetic/lexicon/words/` holds 25,000 single word forms per language, most frequent first, built by
`scripts/build_word_lexicon.py` from CC0-1.0 text: Common Voice sentences at a pinned commit, and Wikidata names,
descriptions and lexeme forms. Sources and licence evidence are in its README. Sentences are not kept. Text copied from
Wikisource is excluded, because the real evaluation pages come from there.

Real words are 62 % of the draws (v3: 40 %), 85 % of them from the new lists with a chance that falls with the square root
of the rank. The word chain learns its spelling patterns from the same lists. Marks, numbers and unused letters follow v3.
`v2` and `v3` draws are unchanged (compared with the committed code).

| Language | Words on real validation pages covered before | after |
|---|---|---|
| bn | 35 % | 77 % |
| en | 59 % | 90 % |
| gu | 39 % | 55 % |
| hi | 55 % | 87 % |
| kn | 21 % | 33 % |
| ml | 17 % | 36 % |
| mr | 31 % | 70 % |
| pa | 39 % | 82 % |
| ta | 18 % | 45 % |
| te | 12 % | 29 % |

Coverage was measured on validation only, to judge the sources. No word was taken from evaluation pages.

### 2. `height_features: concat` (architecture 0.3.0)
The three rows are passed on side by side instead of averaged. `mean` stays the default and is the earlier network exactly.

### 3. Experiment `rec-v15-vocab`
The RC8 recipe (same schedule, seed and amount of data) with `text: v4`, `height_features: concat` and a sequence model
twice as wide (`hidden_size: 512`): 5.2 million parameters. Measured with random input: about the same training time per
step, and 1.6 times RC8's CPU recognition time. The changes are tested together, so the result does not show what each one adds.

Accept only if real validation page CER is better than the served pipeline with a paired 95 % CI that excludes 0 and no
language is significantly worse. Then build RC9 from a clean commit and read the test split once.

## Risks
- Gujarati, Kannada and Telugu words come mostly from Wikidata, so names and place words are over-represented.
- A wider model could learn the words rather than the letters. Almost a third of the draws are still invented words or
  syllables, and the gate is real pages.

## Result (real validation, 2026-12-20)
| Comparison | Page CER | Delta |
|---|---|---|
| `rec-v15-vocab` against RC8 | 0.1765 → 0.1783 | +0.0019 [−0.0082, +0.0186] |
| the same, both with the language model (ADR-0040) | 0.1554 → 0.1600 | +0.0046 [−0.0059, +0.0223] |

- Better: Telugu (−0.0300), Malayalam (−0.0171), Tamil (−0.0113), Marathi (−0.0077), Kannada (−0.0060).
- Worse: Gujarati (+0.0108), Hindi (+0.0063), English (+0.0790).
- English is worse because of one 1689 page that was turned upside down (CER 0.32 → 0.78, with the language model).
  Without that page the overall CER with the language model is 0.1524 → 0.1492, but Gujarati and Hindi stay worse, so the
  gate fails either way.
- The rejected T-103 model was also worse on Gujarati by 0.01. RC8 may be a lucky run for Gujarati; not tested.

### Both recognizers together (experiment, not an official evaluation)
Candidate readings of both models were scored by both and re-ranked with the language model, on saved readings of the
same validation pages. With equal weights: page CER **0.1395**, against 0.1756 for RC8 in the same setup. All ten
languages are better than RC8 alone, and better than RC8 with the language model. Shares of 0.35 to 0.65 gave 0.1395 to
0.1422. Next step: T-106.
