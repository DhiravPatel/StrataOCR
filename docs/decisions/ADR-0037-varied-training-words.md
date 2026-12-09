# ADR-0037: Varied words for recognizer training, and word clean-up from context

## Status
**Accepted (2026-12-09), session 36.** The word clean-up is on by default. The recognizer was rebuilt as **RC8** from
clean commit `c9aff73` and is **served** since 2026-12-09 (amendment below).

## Context
Up to RC7, about 65 % of all training words came from lists of about 50 words per language (106 for English). These
words cover only 5–31 % of the words on real validation pages (kn 5 %, hi 25 %, en 31 %). The recognizer hardly saw the
normal letter sequences of the languages.

The earlier conclusion that synthetic data had reached its plateau (ADR-0008, T-084, T-089) was therefore wrong: those
experiments changed fonts, padding and resolution, but not the words.

## Decision
### 1. Varied words (`text: v2` and `v3` in page and crop configs, `strataocr/synthetic/words.py`)

| Source | v2 | v3 |
|---|---|---|
| Real words (65 % own lists, 35 % Unicode CLDR names) | 37 % | 40 % |
| New words from a chain over the units of those words (aksaras; letters for English) | 40 % | 45 % |
| Evenly spread syllables or letters | 15 % | 7 % |
| Numbers, dates, prices | 8 % | 8 % |

`v3` fixes mistakes that the v2 model made on real validation pages:
- dandas (`।`, `॥`), verse numbers and dashes, also as separate marks. `।` was misread about 80 % of the time, `॥` and
  `—` always;
- no letters that the language does not write (Hindi `े` was read as `ॆ`);
- fewer evenly spread syllables, which made rare letters look common.

The option is off by default, and it is left out of the recorded config while off. Earlier datasets stay byte-identical.

### 2. Word sources and licences
- `lexicon/v2`: 447–916 words per language, written for StrataOCR (CC0-1.0).
- `lexicon/cldr`: about 1,070–1,240 single words per language from CLDR 47 names. **Unicode-3.0**: permissive, notice
  required. The licence text was copied from the local ICU installation. Datasets list it as a component and set
  `attribution_required`.
- Rejected: the macOS word list `web2`. Its copyright status is only hearsay.
- Wikisource evaluation text is never a source (ADR-0026). Validation pages were used to find error types, not words.

### 3. Word clean-up from context (`strataocr/pipeline/cleanup.py`, on by default)
The recognizer reads one word at a time, so some shapes are ambiguous without the rest of the line or page.
- `mark_cleanup`: in Devanagari, Bengali and Gurmukhi lines, a stroke read as `l`, `I` or `|` becomes `।`, and a double
  one becomes `॥` (`II` is left alone: Roman numeral). A lone `।` in a Latin line becomes `I`. Split vowel signs are
  joined (Gujarati `ેા` → `ો`).
- `noise_script_score` 0.6: words scored below this are dropped if their script holds less than 5 % of the page's
  confidently read letters. Page borders were read as nonsense words in another script. A real second language has
  confident words of its own, so it is kept. The page gets a `noise_words_dropped` warning with the count.
- `attach_dandas` (added 2026-12-09, session 37, amendment below): in Devanagari and Bengali lines, a word that is only
  `।` or `॥` joins the word before it (`थी ।` → `थी।`), if that word ends in a letter or sign.

Known cost: a lone Roman numeral `I` in a Hindi, Bengali or Punjabi line becomes `।`.

### 4. RC builds
A training step may now run for 24 hours (was 4): this recipe takes about 4 hours.

## Evidence
Real Wikisource **validation**, 220 pages, 120 books, served detector and layout; paired bootstrap over books. The
network, vocabulary and learning rate are the same as RC7.

| Recognizer | Page CER | AER | Word recall |
|---|---|---|---|
| RC7 (served) | 0.3019 | 0.3527 | 0.332 |
| v11-text: v2 words, RC7 schedule (2 epochs) | 0.2222 | 0.2773 | 0.471 |
| v12-text2: v2 words, two draws, 3 epochs | 0.1891 | 0.2339 | 0.536 |
| v12-text2 with clean-up | 0.1805 | 0.2273 | 0.541 |
| **v13-text3: v3 words, two draws, 3 epochs, with clean-up** | **0.1774** | **0.2240** | **0.546** |

- Varied words: −0.0797 [−0.0962, −0.0592].
- More data and training: −0.0331 [−0.0516, −0.0197].
- Clean-up: −0.0086 [−0.0184, −0.0026], no language significantly worse.
- v3 words: −0.0031 [−0.0056, −0.0007]. bn, hi and mr better; **te slightly worse** (+0.0060 [+0.0001, +0.0141]).

| Language | RC7 | v13-text3 |
|---|---|---|
| mr | 0.200 | 0.102 |
| en | 0.171 | 0.128 |
| bn | 0.320 | 0.140 |
| kn | 0.290 | 0.140 |
| ta | 0.250 | 0.152 |
| pa | 0.323 | 0.172 |
| hi | 0.276 | 0.199 |
| gu | 0.314 | 0.203 |
| ml | 0.499 | 0.267 |
| te | 0.471 | 0.305 |

All ten are significantly better than RC7 (RC7 without clean-up; the RC8 build compares both with it).

Reports: `benchmarks/reports/real/candidates/*-{v11-text,v12-text2,v12-text2-cleanup,v13-text3}.json` and
`benchmarks/reports/real/comparisons/{v11-text,v12-text2,cleanup-v12,v13-text3,v13-vs-v12}-validation.json`.

The **test split was not read** for any of these models. It is kept for RC8.

**What this does not show.** There is one training run per recipe, and the intervals cover the choice of books, not the
training seed. The error types fixed by v3 and the clean-up were found on these same validation pages, so their gain may
be smaller on new pages. Nothing here makes a language "supported".

## Consequences
- New recognizer training data uses `text: v3` and `upright_tall_words: true`.
- The clean-up changes recognised words, so the calibration had to be refit (ADR-0029), and again after RC8.
- Many evaluation pages are only 960 pixels wide. How much better sharper scans read is not measured.
- A retry of the aksara tokenizer (ADR-0033) is now reasonable: its failure may have had the same cause.

## Amendment (2026-12-09): RC8 served, test split read once
- `configs/release/rc8.yaml` rebuilt the data and the recognizer in a clean worktree of `c9aff73`. The result,
  `0.1.0+rc8-recognizer-20261209-043314`, has the same weights as the experiment (`model.safetensors` SHA-256
  `4bd1c92b947b…`), and real validation page CER is identical (0.177408). The build activated it: real validation
  CER −0.1213 [−0.1331, −0.1106] against RC7.
- Calibration refit (ADR-0029), report `7d5c3b35090efceb`.
- **Real test split, read once** (215 pages, 120 books, paired over books):

| Comparison | Page CER | Word recall | Paired CER change |
|---|---|---|---|
| Served before (RC7, no clean-up) → RC8 with clean-up | 0.3560 → **0.2369** | 0.290 → **0.502** | −0.1191 [−0.1368, −0.1008] |
| RC7 with clean-up → RC8 with clean-up (the model's own gain) | 0.3527 → 0.2369 | 0.290 → 0.502 | −0.1157 [−0.1338, −0.0977] |

  All ten languages are significantly better in both comparisons. Test CER per language: kn 0.109, mr 0.113, bn 0.159,
  pa 0.160, gu 0.197, hi 0.215, te 0.250, ml 0.293, ta 0.347, en 0.458. The en and ta values come from a few very bad
  pages (CI95 [0.160, 0.635] and [0.090, 0.623]).
- On test, the clean-up alone moves RC7 from 0.3560 to 0.3527, which is smaller than on validation. That is expected,
  because its rules were found on validation pages.
- Test CER (0.237) is well above validation CER (0.177). The splits have different books, so this gap is what new pages
  of the same kind can expect.

Reports: `benchmarks/reports/real/strata-real-wikisource-0.2.0-{validation,test}.json`,
`benchmarks/reports/real/candidates/strata-real-wikisource-0.2.0-test-rc7-cleanup.json`,
`benchmarks/reports/real/comparisons/{rc8-served-validation,rc8-served-test,rc8-recognizer-test}.json`,
`artifacts/rc/rc8-c9aff733/report.md`.

## Amendment (2026-12-09): RC8 error analysis, dandas joined to their word
An error count of RC8 on real **validation** pages (code-point alignment of each reference word with its closest
reading) found:
- **Dandas printed after a space.** Hindi and Bengali books print `थी ।`; the transcriptions, like standard spelling,
  write `थी।`. The reading kept the danda as its own word (hi 125, bn 95 on validation), which costs a character and
  usually the word. `attach_dandas` joins it (merged text, scores, polygon and box; word confidence recomputed).
  Real validation: page CER −0.0009 [−0.0015, −0.0005], word recall +0.0032; hi −0.0048, bn −0.0067, others unchanged.
  With Gurmukhi included, Punjabi word recall fell (−0.031 [−0.084, +0.003]): its books here mostly print the danda
  attached, so Gurmukhi is left out. **Test, read once:** page CER 0.2369 → **0.2365**, −0.0005 [−0.0008, −0.0002];
  hi −0.0031, bn −0.0036, others unchanged in CER (mr word recall −0.0024 [−0.0040, −0.0009]). Calibration refit
  (ADR-0029). Reports: `comparisons/attach-dandas2-validation.json`, `comparisons/attach-dandas-served-{validation,test}.json`.
- **Old spellings never seen in training.** Telugu `ఁ` (187 on validation) and Malayalam dot reph `ൎ` (64) never occur
  in the RC8 training crops, so they are never read; English long `ſ` is read as `f`. These need training text (a
  next data version), not a rule.
- **Faint marks in old Gujarati type.** `ે` and `ો` are read in only 63 % and 60 % of cases, and the losses come from a
  few books whose type draws them as a thin stroke a few pixels high. Fonts and degradations of the training crops do
  not cover this yet.
- Split or joined words are rare (under 5 % of misread words). Detector input sizes 1024–1536 and crop paddings 0.20
  and 0.25 were also tried with RC8: all worse than the served 1280 and 0.15.

