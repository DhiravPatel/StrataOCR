# NEXT_SESSION

## Last completed (session 20, 2026-12-01)
- **Real held-out evaluation exists** (T-016/T-061, ADR-0026): `strata-real-wikisource` v0.2.0 covers all 10
  languages with 12 books per split. It is evaluation-only: the licence policy refuses training on it.
  - Test page CER **0.544**, word recall 0.164.
  - Per language: mr 0.347 … ml 0.805 (book-clustered CIs in the report).
  - Gates M5 and P8 now pass.
- **New required gate P10**: real CER must meet the owner's per-language targets. `release check --run-tests` is
  **34/37**; failing: M7 ×2 (stable promotion) and P10 (no targets declared).
- **RC3 done:** detector, classifier and table activated (table cell-structure F1 0.706 → 0.982). The recognizer
  and layout RCs stayed inactive. The RC plan test no longer requires gitignored datasets, so the next RC's P1
  should pass.
- Ground-truth defects in the import were found and fixed before reporting:
  - contest banners inside the page text;
  - the per-line script rule;
  - 4 handwritten or translated books, found by a blind review of 441 pages;
  - an illegible scan.

## Branch / working tree
`master` @ `eb7e7bb` plus **uncommitted** session-19 and session-20 changes. The user commits; do not commit or push.
Data under `datasets/real/` is gitignored. Rebuild it without network from the cache:
`strataocr dataset import-wikisource --offline --out datasets/real/strata-real-wikisource --version 0.2.0 --books-per-split 12 --pages-per-book 2`.

## Next three actions
1. **T-062: real-data error analysis on the validation split only.** Never tune on `test`.
   - Use `benchmarks/reports/real/strata-real-wikisource-0.2.0-validation.json` → `per_page`.
   - Split the errors into detection misses (word recall vs detected boxes), recognition errors and reading order.
     Start with ml/kn/te/ta (recall < 0.06).
   - Likely causes: old orthography and conjunct forms, low contrast, verse/TOC layouts.
   - Turn the findings into synthetic recipe changes and build RC4. Accept only with a paired, book-clustered
     improvement on the real **test** split, and keep synthetic results non-inferior.
2. **Rebuild bundles from a committed tree** (`make model-bundle`, `make offline-bundle`, `scripts/deploy_smoke.py`)
   so that P9 evidence ships the RC3 models.
3. T-047, model-side (unruled tables).

## Outstanding decisions / inputs for the user
- Commit the session-19 and session-20 work.
- **T-063: quality targets for P10** (`configs/release/quality-targets.yaml`, `max_page_cer` per language or
  `default`). Today's real CER (0.35–0.81) would fail any useful target.
- Stable promotion (M7): only after P10 can pass.
- Modern real documents (forms, receipts, invoices, photos) for evaluation; Wikisource covers printed books only.
