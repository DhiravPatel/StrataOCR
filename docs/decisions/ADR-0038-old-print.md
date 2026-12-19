# ADR-0038: Old print in recognizer training data

## Status
**Model rejected (2026-12-19), session 39.** The `old_print` option is implemented and tested and stays available, off by
default. The recognizer trained with it (`rec-v14-text4`) did not pass its real validation gate, so there is no RC9 and
RC8 stays served. The test split was not read.

## Context
Many books in the real evaluation set were printed before about 1960. An error analysis of the served RC8 on the real
**validation** pages (counts of reference characters that the reading has on the same page) found old print
conventions that the training crops never show:

| Language | What is printed | RC8 reads it | Books affected (of 12) |
|---|---|---|---|
| Telugu | half nasal `ఁ` (arasunna): 187 times, 0.9 % of Telugu characters | never; mostly as `ం` | 10 (0 of 187 read) |
| Malayalam | dot reph `ൎ` for `ർ` before a consonant: 64 times | never | 10 |
| Malayalam | words ending in `ു` (265) or `ു്` (73), where modern spelling ends in `്` (56) | `ു` dropped 186 times | most |
| Hindi | the old `अ`, shaped like `ग्र`; `आ`, `ओ`, `औ` printed as that `अ` with a vowel sign (`ग्रौर` for `और`) | `औ`→`क` 41 times, `अ`→`ऋ`, `झ`; only 38 % of `अ`, `आ`, `औ` right | 6 |
| Gujarati | `ો` set as two pieces: `ે` over the consonant, then the `ા` bar (`હતેા`) | `ો`→`ા` 232 times; 59 % right | 7–8 |
| English | the long s `ſ` (one 1689 book): 118 times | not in vocabulary v1 | 1 |

`ఁ` and `ൎ` are in vocabulary v1 but were never drawn. No font in any inventory has the old Hindi `अ`
(checked: no GSUB alternate in Noto Sans/Serif Devanagari or Tiro Devanagari Hindi/Marathi).

Real `ग्र` is rare in Hindi validation text (12 times, against 435 for the `अ` family), and RC8 already outputs `ग्र` 85
times, mostly for the old `अ`.

## Decision
### 1. `old_print` (pages and crops configs, `strataocr/synthetic/oldprint.py`)
The option is the per-page probability that a Hindi, Gujarati, Telugu or Malayalam page is set in old print. It uses
its own RNG stream (`[seed, split, page, 31]`), so pages that are not set in old print are byte-identical to the same
config without it. Unset, it is left out of the recorded config, so earlier datasets keep their hashes. Pages set in old
print record `old_print: true` in their metadata.

On such a page:
- **Old spellings change the word and its label.**
  - Telugu: 30 % of the words get one `ఁ`, after a syllable ending in a vowel and before a consonant or at the end of
    the word (40 % at the end, as in the real books).
  - Malayalam: every `ർ` before a consonant becomes `ൎ`. A final consonant + `്` becomes `ു` (75 %) or `ു്` (25 %);
    punctuation after the word stays after it.
- **Old letter forms change only the drawing; the label keeps the standard spelling.**
  - Hindi: `अ`, `आ`, `ओ`, `औ` are drawn as `ग्र`, `ग्रा`, `ग्रो`, `ग्रौ`. Marathi pages are not changed: the Marathi
    validation books use the modern `अ`.
  - Gujarati: `ો` and `ૌ` are drawn as `ેા` and `ૈા`. Both Gujarati fonts shape these without a dotted circle.

Mixed-in words of another language (`mix_language`) are not changed. Labels are the text as it is printed and read,
never text taken from evaluation pages: only error types came from the validation pages (ADR-0026).

### 2. Long s
`long_s` (T-089) is set on 4 % of English pages, with vocabulary v2 (v1 plus `ſ` at the end).

### 3. Experiment `rec-v14-text4`
The RC8 recipe (`v13-text3`) with the eight crop datasets regenerated as `text4` (`old_print: 0.3`, `long_s: 0.04`,
same seeds) and vocabulary v2. Judged on the real validation split against the served pipeline. Accept only if page
CER is better with a paired 95 % CI that excludes 0 and no language is significantly worse. Then build RC9 from a clean
commit and read the test split once.

## Risks
- Real `ग्र` may be read as the `अ` family. This is rare (12 in Hindi validation), and the gate measures it.
- Synthetic old print is an approximation: the real old `अ` is close to, but not the same as, `ग्र`.

## Evidence
`tests/unit/test_oldprint.py`: the transforms, opt-in, byte-identity of other pages, reproducibility, labels.
Checked before training (2026-12-19), `crops-v1-text4` train split, 59,637 crops: `ఁ` in 349 of 4,272 Telugu crops, `ൎ` in 64 and
`ു്` in 46 of 3,776 Malayalam crops, `ſ` in 96 of 21,390 English crops; no character outside vocabulary v2. A contact sheet
confirmed that the drawings match their labels, including old Hindi `अ`/`ओ` drawn as `ग्र`/`ग्रो`.

### Result on real validation (2026-12-19, 220 pages, 120 books, paired over books, against the served RC8)
Overall page CER 0.1765 → 0.1772, **+0.0007 [−0.0022, +0.0036]**, p = 0.62: within noise. Word recall −0.0019
[−0.0077, +0.0038].

| Language | CER change | Old print added for it | Verdict |
|---|---|---|---|
| Telugu | −0.0149 [−0.0273, −0.0053], word recall +0.028 | `ఁ` in the label | **better** |
| Gujarati | +0.0102 [+0.0044, +0.0156], word recall −0.018 | two-piece `ો` in the drawing | **worse** |
| Bengali | +0.0090 [+0.0019, +0.0185] | none | **worse** |
| Hindi | −0.0081 [−0.0240, +0.0062], but AER +0.0108 [+0.0027, +0.0191] | old `अ` in the drawing | within noise |
| Malayalam | +0.0013 [−0.0073, +0.0152] | `ൎ`, old endings in the label | within noise |
| English | −0.0021 [−0.0102, +0.0031] | long s | within noise |
| mr, kn, pa, ta | within ±0.0045 | none | within noise |

Both acceptance conditions fail (no overall gain; two languages worse).
- Only Telugu gained. The Gujarati drawing did not help; why has not been analysed.
- Bengali got no old print and still got worse. One training run per recipe cannot separate the recipe from run-to-run
  variation, so per-language changes of about ±0.01 should be read with that in mind, including the Gujarati one.
- Do not repeat this recipe. A Telugu-only version is possible, but its expected gain is about 0.0015 overall (one
  language of ten), so it should be combined with a larger change, not trained for alone.

Reports: `benchmarks/reports/real/candidates/strata-real-wikisource-0.2.0-validation-v14-text4.json`,
`benchmarks/reports/real/comparisons/v14-text4-validation.json`. Best synthetic validation CER was 0.0346. The text4
datasets were deleted after the run; their configs regenerate them.
