# ADR-0042: Real training words from public-domain books

## Status
**Proposed (2026-12-20), session 41.** The importer and the aligner are implemented and tested. No model has been judged
yet.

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
   twice, up to 100 books per language and 6 pages per book; one book in 20 is held out to watch the training. The site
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
   whatever its book is called.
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

## Risks
- The crops come from words our detector finds: pages it cannot read are missing.
- Transcribers may modernise spelling or use straight quotation marks, so a few labels differ from the print.
- Training and evaluation pages are both old books from the same site. The gain on other documents (forms, modern print) is
  not measured by this evaluation set.
- The download depends on a public site. The cache makes a rerun reproducible; the data itself is not kept in the repository.
