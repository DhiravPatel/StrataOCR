# ADR-0042: Real training words from public-domain books

## Status
**Accepted (2026-12-21), session 41.** The gate passed on real validation (below). The model is not served yet: it must
come from a clean release build (`configs/release/rc10.yaml`). The test split has not been read.

## Context
Every model so far was trained on generated pages only. On real validation the best setup has 13.8 % character errors, and
63 % of them are misread letters, mostly old print (ADR-0041). Generated old print helped little (ADR-0038). Real labelled
words are the missing input (T-090). Wikisource has page scans with human transcriptions, but no word positions.

## Owner decision (2026-12-20)
Training on Wikisource pages is allowed for **public-domain books only**:
- only scans marked public domain (`License=pd`, `Copyrighted=False`); CC0, CC BY and CC BY-SA scans stay out;
- the transcriptions are CC BY-SA 4.0, so credit is recorded for every page;
- model weights trained on them may be used commercially and redistributed (the owner's approval, not legal advice);
- the evaluation set `strata-real-wikisource` (ADR-0026) is never used for training.

Widening this needs a new owner decision.

## Decision
1. **Pages** (`strataocr dataset import-wikisource --training`, `data/wikisource_training.py`): pages proofread once or
   twice, up to 100 books per language and 6 pages per book; about one title in 20 is held out to watch the training (since
   2026-12-26 chosen by a hash of the title, so a new book does not move another one; later rounds pass `--keep-splits-from`
   for every earlier set, and "train" wins when rounds disagree; a title whose new volumes are more than a tenth of a
   language's books stays in training). The recognizer trainer leaves out of validation every book it trains on. The site
   allows about ten API requests a minute, so texts and scan details are asked for 50 at a time and cached. A word touched
   by wiki markup whose printed form is uncertain becomes `*` and is never a label.
2. **Words** (`strataocr dataset align-pages`, `data/page_alignment.py`): our own pipeline places the words; the
   transcription labels them. Words read exactly right are anchors. Between two anchors a word is paired with the
   transcribed word it resembles most. The label is always the transcribed word, so the crops teach the words our reader got
   wrong. Left out: text without anchors on both sides, split or joined words, words whose punctuation at the edges differs
   (it may be cut off the crop), words that differ too much, turned pages, and words with a character the model does not have.
   No other OCR software is involved.
3. **Two guards against leaking the evaluation set:** books are blocked by title without digits and punctuation, in any
   volume or file type; and a page is dropped when more than 5 % of its four-word sequences occur in the evaluation set,
   whatever its book is called. Both guards check the evaluation files against the manifest and stop when they do not match.
4. The word set passes `dataset validate --purpose training-commercial` and carries `attribution.jsonl` with page, history,
   scan and author for every page used.

## Label quality
Checked on saved readings of validation pages (analysis only; nothing from them is trained on). About 75 % of the
transcribed words get a crop, 18 % of those are words our reader got wrong. In a contact sheet of 80 misread words the
letters of nearly all labels matched the print; the faults found were punctuation at word edges and joined words, and both
are now filtered.

## Gate
Real validation page CER better than the same setup without real words (paired over books, 95 % interval excluding 0) and no
language significantly worse. Then a release build, one read of the test split, and a new calibration.

## Result (session 41, 2026-12-21)
Data: 4,028 pages from public-domain books (3,813 train, 215 held out), 279,068 word crops, 88,343 of them words the
reader had got wrong. Pages skipped: 510 turned, 336 with too few anchors, 4 sharing text with the evaluation set.

`rec-v17-real` (`configs/recognition/v17-real.yaml`, 63,117 steps, random start) on REAL validation, 220 pages, 120 books,
against the served pipeline (RC8 with the RC9 partner and the language model, 0.1381 / 0.670):

| Pipeline | Page CER | Word recall |
|---|---|---|
| Served (RC8 + RC9 partner) | 0.1381 | 0.670 |
| `rec-v17-real` + RC9 partner | **0.1011** | **0.762** |
| RC8 + `rec-v17-real` as partner | 0.1059 | 0.750 |

As main recognizer: −0.0371 [−0.0445, −0.0298], word recall +0.092, **all ten languages significantly better** (Gujarati
−0.073, Hindi −0.065, Malayalam −0.052, Telugu −0.052; least English −0.010). Generated test words are also better
(crops-v2 test 0.044 → 0.036, crops-v4 0.092 → 0.080). Reports: `benchmarks/reports/real/comparisons/
v17-main-vs-served-validation.json`, `v17-partner-vs-served-validation.json`.

Per language (page CER): mr 0.059, bn 0.082, kn 0.083, gu 0.085, hi 0.086, ta 0.088, en 0.101, pa 0.106, ml 0.167,
te 0.196. Malayalam and Telugu remain far behind.

Next (T-109): more pages per book, words placed by the better reader (fewer skipped pages), and a partner trained the same way.

## Round 2 (T-109, session 42, 2026-12-22/23)
10,685 pages (12 per book, up to 160 books per language; 10,128 for training), placed by the RC10 reader: 795,420 word
crops (759,027 for training). 1,789 of these pages gave no crops; they were cut in round 3 (`strata-train-words-r3b-*`). `rec-v18-real2` (109,398 steps) against RC10 on real validation, both with the page-direction margin
(ADR-0043): 0.1011 → **0.0959**, −0.0051 [−0.0071, −0.0032], word recall 0.762 → 0.775, eight languages better, none worse.
1,360 pages were skipped as "turned" only because of the small deskew angle; from now on only quarter turns are skipped.
RC11 (`configs/release/rc11.yaml`) builds it together with a partner trained the same way.

## Risks
- The crops come from words our detector finds: pages it cannot read are missing.
- Transcribers may modernise spelling or use straight quotation marks, so a few labels differ from the print.
- Training and evaluation pages are both old books from the same site. The gain on other documents (forms, modern print) is
  not measured by this evaluation set.
- The download depends on a public site. The cache makes a rerun reproducible; the data itself is not kept in the repository.
