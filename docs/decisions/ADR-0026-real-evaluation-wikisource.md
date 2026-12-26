# ADR-0026: Real held-out evaluation data from Wikisource validated pages

## Status
Accepted (2026-12-01), with the owner's approval to add the dataset (CLAUDE.md requires approval for new datasets).

## Context
Every model was trained and evaluated on synthetic data only, so no language could be called supported, and release
gates M5 (real held-out evaluation per model) and P8 (real evidence for every language) could not pass. The spec lists
candidate datasets, but most have research-only or unclear terms. Wikisource offers book scans paired with
human-proofread transcriptions for all ten priority languages. Quality level 4 ("validated") means two different
people proofread the page. The transcriptions are under CC BY-SA, and many scans are public domain.

## Decision
- **Import** (`strataocr dataset import-wikisource`, `strataocr/data/wikisource.py`): validated (level 4) `Page:`
  entries only, written as a new annotation format, `strata-pagetext-jsonl`: page image plus transcription lines,
  **no geometry**. Detection and recognition loaders refuse this format, so page text can never be mistaken for boxes.
- **Fail closed, per page:**
  - **Licence:** the scan's licence is read from the file's `extmetadata`. Only public domain (`License=pd` and
    `Copyrighted=False`), CC0, CC BY 4.0 and CC BY-SA 4.0 are accepted. Everything else is skipped and counted. A
    2023 Indian court judgement tagged `EdictGov-India` (`Copyrighted=True`) is the motivating example.
  - **Content:** pages whose text uses a script other than the language's own or Latin, pages with too little text,
    and pages whose image does not decode (the server's hardened decoder) are skipped.
  - **Language is per page:** the language's own script must dominate the page's letters. The validator applies the
    same rule to `strata-pagetext-jsonl`, because real pages carry Latin-only lines (roman page numbers such as
    `vii`, publisher lines, English title words). Label hygiene is still checked line by line.
  - **Editorial boxes are not transcription:** a table that links to a User or Project page (canonical or local
    namespace names) is dropped whole. Found in the first import: Malayalam 2014 digitisation-contest banners (13
    pages) naming the typist, with a score table. Transcribed text never links there. An audit of all cached pages
    found no other change, and no other line repeats across three or more books.
  - **Legibility floor:** pages with fewer than 200 image pixels per transcribed character are skipped
    (`text_too_dense_for_resolution`). This removed a 391 px wide scan of about 3000 characters; the median is 1429.
  - **Human review** (`configs/datasets/wikisource-review.yaml`, whose SHA-256 is recorded in the manifest notes):
    whole scan files are excluded for `handwriting` (that is the separate track, T-019) or `not_transcription`
    (the page text is not what the image shows, e.g. an English translation of a Ukrainian leaflet).
    - **Method:** every page of both splits was looked at on numbered contact sheets without model scores. The
      review was prompted by failed English validation pages, so it was applied to all pages so as not to select
      on model error.
    - **v0.2.0:** 441 pages reviewed, 4 scan files excluded (3 handwritten, 1 translation).
    - **Kept as hard cases:** posters and typewritten pages.
    - **Rebuilds:** books drawn in to replace excluded ones must be reviewed before an import is used. v0.1.0
      (with the banners and these pages) was withdrawn, and its reports deleted.
- **Evaluation only:**
  - The manifest's purpose is evaluation, and `model_weights_redistribution` is left `unknown`, so the licence policy
    rejects any training use.
  - Each record keeps its page URL, its history URL (the authors, for CC BY-SA attribution), the revision id and the
    scan's licence, file and author.
- **Splits:** validation and test are book-disjoint (`meta.cluster` = scan file), with at most two pages per book,
  so intervals resample whole books.
- **Images:** Wikimedia thumbnails at a standard width (960/1280/1920 px), the largest not above the scan's native
  width. Other widths return HTTP 400 or a small fallback rendition.
- **Network:** used only by the import command. It sends a generic User-Agent with no personal data, is rate limited,
  honours `maxlag` and retries with backoff. Every response is cached, so `--offline` reproduces an import without the
  network.
- **Evaluation** (`strataocr evaluate-pages`, `strataocr/evaluation/pagetext_eval.py`):
  - The served pipeline reads each page.
  - Metrics: strict page CER/GER/WER (reading order counts) plus order-free word recall and precision, per language
    with book-clustered 95% intervals.
  - Reports go to `benchmarks/reports/real/` and to `evaluations/e2e/` of the detector and recognizer used.
- **Gates:**
  - M5 counts these reports for the detector and recognizer.
  - **P8 is stricter:** every language the active recognizer is evaluated for must have real test evidence from at
    least 10 books. It used to pass on any real report. Languages with real e2e results count as evaluated.
  - **New required gate P10:** evidence is not quality. For every evaluated language, the upper 95% bound of the
    real test page CER, measured with the active detector and recognizer together, must be at or below the owner's
    `max_page_cer` in `configs/release/quality-targets.yaml` (per language, or `default`). Without that file the
    gate fails, so readiness never follows from evidence alone. The thresholds are a product decision and are not
    set here.

## First results (v0.2.0, 2026-12-01)
Active detector `rc3` and recognizer `rc1`. 120 books per split, 0 failed pages, about 0.8 s/page.

**Test split:**
- Page CER 0.544, word recall 0.164.
- Per language (CER, 95% book-clustered CI):

  | language | CER | 95% CI |
  |---|---|---|
  | mr | 0.347 | [0.28, 0.42] |
  | gu | 0.394 | [0.33, 0.47] |
  | hi | 0.417 | [0.35, 0.51] |
  | bn | 0.455 | [0.40, 0.54] |
  | pa | 0.477 | [0.32, 0.62] |
  | en | 0.601 | [0.37, 0.71] |
  | te | 0.640 | [0.54, 0.78] |
  | kn | 0.645 | [0.56, 0.74] |
  | ta | 0.671 | [0.45, 0.80] |
  | ml | 0.805 | [0.72, 0.89] |

**Validation split:** page CER 0.498. English varies most: posters fail, clean book pages reach CER 0.08–0.18.

Synthetic test CER for the same recognizer is about 0.05. The gap is the measured reality, not a defect of the
data: older typefaces and orthography (Malayalam old script, Kannada/Telugu conjunct forms), degraded and
low-contrast scans, and layouts the synthetic data lacks (posters, verse, tables of contents).

## Alternatives
| option | why not (now) |
|---|---|
| IIIT-ILST and similar academic sets | research-only or unclear redistribution terms |
| The user's own documents via the annotation workflow | still the best long-term source (forms, receipts, modern print); this ADR does not replace it |
| Line-level alignment of Wikisource text to the scans | needs a trusted aligner; page-level metrics are honest without one |

## Consequences
- The first real numbers will be much worse than the synthetic ones: old typefaces, archaic letter forms and
  low-resolution scans. That is the point: they measure the gap.
- A language counts as "supported" only when this evidence exists for it. A quality threshold for support is a
  separate product decision.

## Risks
- Transcriptions may omit running headers and page numbers, or normalise spelling and hyphenation, which inflates
  strict CER. Word recall is reported to separate those effects.
- Coverage is older books: no forms, receipts, invoices or handwriting.
- Licence metadata on Commons can be wrong. It is recorded per page, so a page can be removed later and the result
  re-evaluated.

## Amendment (2026-12-02): candidates, paired comparison and the RC real-data check
- **Candidates:** `strataocr evaluate-pages --recognizer|--detector <version or artifact dir> --label <name>
  --out-dir <dir>` evaluates a candidate inside the served pipeline. Reports for unregistered models never go into
  any artifact's `evaluations/`.
- **Paired comparison:** `strataocr compare-pages A.json B.json` sums each book's pages, then runs a percentile
  bootstrap over books. It reports B − A for page CER and word recall, overall and per language, with a verdict
  (`better`, `worse` or `within_noise`). It refuses reports on different datasets, splits or page sets.
- **Release candidates:** a plan's optional `real_evaluation: {manifest, split}` makes the builder evaluate the
  served pipeline with the RC detector or recognizer swapped in against the active pipeline on that real split.
  - An RC that is significantly **worse** (CER CI95 entirely above 0) is not activated, whatever the synthetic rule
    says.
  - The split must not be `test`, because it drives a decision; plan validation refuses it.
  - The evidence is in the decision record (`real_evaluation`) and in `reports/real/compare-<model>.json`.

## Amendment (2026-12-02): pipeline-option experiments
- **Command:** `evaluate-pages --set key=value` (repeatable) evaluates the served pipeline with `PipelineConfig`
  fields overridden.
- **Values:** YAML scalars, checked against each field's type. Unknown names and `limits` are refused before any
  work starts.
- **Reports:** the options are recorded in the report (`pipeline_options`, `{}` = the served default). Like candidate
  reports, these reports never go into a model's evaluations, because they do not measure the served configuration.
- **First use:** the word-merge sweep in ADR-0006 amendment 2 (rejected).

## Amendment (2026-12-03): rotation robustness and aksara error rate
- **Rotation robustness** (spec v2 REQ-OCR-008, §23.4 "robustness report").
  - `strataocr evaluate-pages --rotate-deg DEG` rotates every held-out page by DEG degrees counter-clockwise
    (expanded white canvas, bicubic) before the served pipeline reads it.
  - Each page records the pipeline's `skew_estimate`. A rotated run also records `skew_error = |estimate + DEG|`;
    the pipeline estimates −DEG for a counter-clockwise rotation, as verified on a synthetic page with zero residual.
  - The report's `skew` block summarises the error: p50, p95, max, and the share within 1° and 2°.
  - Real scans have their own small skew. The unrotated report's `abs_estimate_p50/p95` shows how much, so a
    rotated run's error includes it.
  - Rotated reports are named `...-rot<DEG>.json`, written only to the report directory and never to model
    evaluations. `compare-pages unrotated.json rotated.json` gives the paired, book-clustered degradation.
  - **First use (session 24):** the old skew estimator (median word-box angle) never deskewed real pages. At
    ±7.5 degrees, the error p50 was 7.5 degrees and 0 % of pages were within 1 degree. The fix is ADR-0027.
- **Aksara error rate.** Page reports carry `aer` with `aer_ci95` per language (ADR-0004 amendment 2026-12-03), and
  `compare-pages` adds a paired AER delta when both reports have aksara counts. The verdict is still decided by page
  CER.

## Amendment (2026-12-26): a second check set from held-out pages
`scripts/build_check_set.py` makes `strata-check-wikisource` offline from held-out pages of the training imports (round-3
validation books): their text is rebuilt by the rules above, pages with doubtful markup, footnotes or pictures are left out,
and every page was compared with its scan (`configs/datasets/wikisource-check-review.yaml`). 199 pages, 41 books, evaluation
only. Each record says whether its book was used for tuning, shares a title with a training book, or lacks its printed header.
**191 pages come from books used for tuning, so it is a regression check, not proof on new books.** Compare systems only on
this same set; its fairer references alone lower the page CER by about 0.008 against the old 200-page check.

## Amendment (2026-12-26): repaired references
The importer dropped printed footnotes. ADR-0049 repairs this, adds a review of the references against the scans, and builds version 0.3.0 beside 0.2.0. Numbers of the two versions are not comparable.
