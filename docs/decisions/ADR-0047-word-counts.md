# ADR-0047: Word counts from old books in the language model

## Status
**Accepted (2026-12-25), session 43.** Amends ADR-0040. Implemented and tested (`tests/unit/test_word_counts.py`,
`tests/integration/test_model_bundle.py`). No set is active yet: activation comes with the next release candidate.

## Context
Misread letters are the largest group of errors that is left (36 %). The language model of ADR-0040 knows letter sequences
from 25,000 CC0 words per language. These are modern words: they cover 28 % of the words on the validation pages in Kannada
and Telugu, 34 % in Malayalam, 49 % in Gujarati.

Ceiling, measured on the first 20 validation pages (page CER 0.0652): the right word is among the recognizer's five best
readings for 24 % of the wrong uncertain words, among the 20 best for 33 %. Always choosing the best of five would give
0.0521.

## Decision
1. **Word counts.** `scripts/build_word_counts.py` counts the words of the public-domain training pages (round 2 and 3,
   17,922 pages): plain text files with SHA-256 checksums under `artifacts/word-counts/<name>/`, single words only.
   Manifests that may not be used for training are refused. Pages of evaluation books are left out by title,
   and pages that share more than 5 % of their four-word sequences with the evaluation set are left out whatever their title
   (`pages_with_evaluation_text` in `counts.json`). `old-books-v1`, which the numbers below belong to, was built before that
   second rule: at least 7 of its 17,922 pages are over the limit. `old-books-v2` (round 3 only) replaces it.
2. **Word choice.** A reading scores by how common the word is in these books; unseen words fall back to the letter model.
   The same score guides the search, so likely words are not dropped early. Weights 0.7 and 2.0.
3. **Activation like a model.** `word-counts/active.json` names the set in use and holds a checksum. `PipelineConfig.
   word_counts: "active"` uses it when there is one; a changed or broken set is refused. `strataocr models word-counts
   [--activate NAME | --deactivate]` manages it. `models bundle` ships the active set and `verify-bundle` checks it. The name
   is part of the calibration fingerprint, and evaluation reports record it. A running server notices a change of the
   active set before its next job, and each word list is checked again when it is read.

Word pairs were tried and left out: about 0.0003 on 20 pages.

## Evidence
Full pipeline, real validation, against the same settings without counts
(`comparisons/word-counts-vs-rules-1-9-validation.json`): page CER 0.0767 → **0.0693**, **−0.0074 [−0.0095, −0.0056]**, word
recall 0.779 → 0.812; 173 pages better, 28 worse; eight languages better, Marathi and Punjabi within noise. The weights were
tuned on 120 of these pages; the other 100 gain the same: 0.0825 → 0.0751, −0.0074 [−0.0103, −0.0050].

With all ten page rules of ADR-0045, full pipeline, real validation: 0.0766 → **0.0691**, −0.0075 [−0.0095, −0.0057]; against
the live RC11 pipeline 0.0959 → 0.0691, −0.0269 [−0.0367, −0.0185]. With the wide recognizer `rec-v19-wide` as well: **0.0674**,
word recall 0.815, −0.0017 [−0.0029, −0.0002] against the same setup with the RC11 recognizer.

**The second reader matters now.** With word counts on, the served RC9 partner pulled words to wrong readings. With the RC11
partner instead (full pipeline, real validation, RC11 recognizer, all ten rules): 0.0691 → **0.0629**, −0.0062 [−0.0077,
−0.0047], word recall 0.812 → 0.828; nine languages better, Marathi within noise
(`comparisons/ten-words-q-vs-ten-words-validation.json`). With `rec-v19-wide` as the first reader it does the same: 0.0674 →
**0.0618**, −0.0057 [−0.0073, −0.0043], word recall 0.830. Between the two first readers the difference is then within noise
(−0.0011 [−0.0024, +0.0003]; Gujarati, Marathi and Punjabi better with v19, none worse).

On 200 other pages (replay, counts without the books of those pages): 0.1325 → 0.1271, −0.0054 [−0.0077, −0.0030], 151 better,
31 worse; Malayalam and Punjabi within noise.

Leak check: no run of eight words from the validation pages occurs in the counted text, except 0.04 % in Punjabi.

## Consequences
- Every worker process keeps its own count models: memory rose from 128 MB to 499 MB after 4 of 9 scripts (one CPU
  measurement by a reviewer); all scripts are still to be measured on a quiet host.
- Words that are rare in old books can be pulled towards common ones. Modern documents have not been measured: there is no
  real modern evaluation set yet.
- 18 MB more in a deployment, and 2 to 4 s once per script when its first page is read.
- The counted transcriptions are CC BY-SA 4.0. `counts.json` carries the attribution. Whether shipping the word lists needs
  more is the owner's decision before a release.
- The test split has not been read for this decision.

## Amendment 1 (2026-12-26): Kneser-Ney letter model for words the counts do not know
`PipelineConfig.lm_letters: "kneser-ney"` (default) replaces the five-letter Witten-Bell model behind the word counts by an interpolated Kneser-Ney six-gram model over the distinct words. Every distinct word counts once, and a short sequence counts by how many different letters come before it (discount 0.75, weight 0.6, letter bonus 2.0 as before). `""` is the old model. It has no effect without word counts, needs no new data file, and is part of the calibration fingerprint only when counts are used.

Evidence (replays and CPU runs with the RC11 recognizer and RC11 partner, not an official evaluation; points = 100 x CER, 95 % intervals over books). Chosen on half of the books of 100 validation pages and 100 other pages. The held-back half of the validation pages could not decide: 49 pages, -0.004 [-0.076, +0.090]. 281 fresh pages from 182 books, listed before any result, decide: 0.1143 -> 0.1134, **-0.083 [-0.167, -0.018]**, 113 pages better, 72 worse. The gain comes from Telugu, Malayalam, Kannada and Bengali; Tamil leans better; English, Gujarati, Hindi, Marathi and Punjabi are within noise, and Hindi leans worse (+0.066 [-0.033, +0.124], mostly one dictionary). With `old-books-v2` the gain is the same as with `old-books-v1` (60 pages in Telugu, Malayalam and Hindi).

Cost: about 0.1 s CPU more per page and about 80 to 100 MB more per worker process with all nine scripts loaded (loaded host). Known side effect: more words with a loose vowel sign (16 -> 51 on 281 pages). Leaving such readings out did not lower the CER.

Tried without gain: neighbouring words over a line, stem and suffix back-off, reader weights per script, learned combinations.
