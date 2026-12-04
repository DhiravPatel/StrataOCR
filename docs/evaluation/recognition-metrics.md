# Recognition metrics

Source of truth: `strataocr/evaluation/metrics.py`. Used by the trainer's validation and by `evaluate_recognizer`.

## Definitions
All rates are corpus-level (micro): the sum of edit distances divided by the sum of reference lengths over all samples. They are not per-sample averages.

- **Edit distance**: Levenshtein distance (insertions, deletions, substitutions, each cost 1).
- **CER**: edit distance over Unicode code points, after NFC normalization of reference and hypothesis.
- **GER (grapheme error rate)**: edit distance over extended grapheme clusters (UAX #29, `regex` `\X`). Preferred for Indic scripts, where one perceived character may be several code points.
- **AER (aksara error rate)**: edit distance over aksaras (orthographic syllables, `strataocr.core.aksara`, tables generated from the pinned UCD 15.1 `IndicSyllabicCategory.txt`; ADR-0004 amendment 2026-12-03). It is the headline Indic unit (spec v2 §13.1) and is independent of the installed `regex` version. For non-Indic text AER = GER.
- **WER**: edit distance over whitespace-separated tokens (`str.split()`).
- **Exact line accuracy**: fraction of samples where the normalized hypothesis equals the normalized reference.
- Rates are `None` when the reference length is zero. A non-empty hypothesis against an empty reference adds insertions to the numerator while contributing zero to the denominator, so rates can exceed 1.

## Strict vs normalized
- `strict`: NFC only. Whitespace differences count as errors. Case is preserved.
- `normalized`: NFC plus collapsing whitespace runs and stripping edges (`" ".join(text.split())`). Case is still preserved.
`evaluate_pairs` returns both.

## Breakdowns
- `by_language`: grouped by the sample's declared language.
- `by_script`: grouped by the dominant script of the reference (most frequent non-Common, non-Inherited script); `Common` if none.
The report also includes raw counts (`char_errors`, `chars`, `grapheme_errors`, `graphemes`, `aksara_errors`, `aksaras`, `word_errors`, `words`, `samples`).

## Not implemented
Per-font, per-resolution and per-document-type breakdowns, confidence calibration, and detection, layout, table and end-to-end metrics (specification section 6) are Planned.

## Reporting rules
A reported number must come from an evaluation report written by `strataocr evaluate` (see ADR-0014), which records dataset, checksums, decoder, hardware and limitations. Scores in outputs are raw model posteriors, not calibrated probabilities. Results on synthetic data do not describe real documents.

## Per-sample results (report_version 2)
Next to each report, `<report>.samples.jsonl.gz` holds one row per line, with the strict `char_err`, `chars`, `graph_err`,
`graphs`, `aks_err`, `aks` (reports written from 2026-12-03), `word_err`, `words`, `exact`, the normalized `n_char_err`, `n_chars`, and the language. These are counts only,
never the reference or hypothesis text. The rows sum exactly to the report totals (same counting code). They let
`strataocr models compare` run a paired bootstrap between two versions evaluated on the same lines (ADR-0023 amendment).
Detection (per page), layout (per page and class), classification (per page) and table (per table) reports carry
equivalent count rows.

## Per-group uncertainty (`metrics.uncertainty`, 2026-12-01)
Per-language and per-script rates come with a **page-clustered** percentile bootstrap 95% interval (2000 resamples,
seeded), for strict CER and GER. Crops cut from one page share its font, layout and degradations, so they are not
independent samples. The bootstrap therefore resamples whole pages (`meta.page`), or single samples when a dataset has
no page ids.

Each group records `clusters` (independent pages) and `comparable`, which is false below 10 pages. Groups that are not
comparable are listed in the report's `limitations`. Do not rank languages, or open work on one, from a rate that is
not comparable.

Example that motivated this (RC1 recognizer, crops-v2-r2 test split):

| Language | CER | Pages | 95% CI | Note |
|---|---|---|---|---|
| Hindi | 0.153 | 5 | [0.042, 0.302] | 84% of its errors on 2 pages |
| Marathi | 0.054 | 10 | [0.041, 0.067] | |

On validation the order flipped: Hindi 0.061, Marathi 0.102. The gap was a sampling artifact, not a Hindi weakness.
