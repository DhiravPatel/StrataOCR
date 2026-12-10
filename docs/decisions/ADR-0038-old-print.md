# ADR-0038: Old print in recognizer training data

## Status
**Proposed (2026-12-09), session 38.** The `old_print` option is implemented and tested. The recognizer trained with it
(`rec-v14-text4`) has not been trained yet (the disk filled during data generation); its real validation result decides whether it becomes RC9.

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
The result of the real validation run will be added here.
