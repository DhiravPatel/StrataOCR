# ADR-0036: Text stored in digital PDFs

## Status
**Accepted (2026-12-08), session 35.** On by default as a separate field. The OCR output is unchanged.

## Context
A PDF made by a program (not a scanner) already holds its text. Reading such a page only as an image adds OCR errors
for no reason. Spec v2 allows using that text but requires it to stay separate: §5.1 "stored separately as
`pdf_text_layer`, never mixed into OCR text".

The stored text cannot simply be trusted:
- it may be another program's OCR behind a scan;
- old Indic fonts store Latin codes, and some producers store vowel signs in visual order;
- it may be hidden, or cover only part of the page.

PDFium's plain extraction is also unsuitable for Indic text. In the first experiments only 21–67 % of words survived,
because it sorts glyphs by position and inserts false spaces.

## Decision
1. **Reading** (`strataocr/preprocessing/pdf_text.py`). Text objects are walked in stored order, also inside forms.
   `/ActualText` is used once per span. Spaces come from stored spaces or from the gap along the writing direction, so
   rotated pages work too.
2. **Isolation.** Reading runs in the existing PDF child process, after the rendered pages have been handed over. A
   crash, hang or timeout there (`STRATAOCR_PDF_TEXT_TIMEOUT_S`, default 20, 0 = off) loses only the stored text.
   Limits: 50,000 characters and 100,000 objects per page.
3. **Checks** (`strataocr/pipeline/pdf_text_check.py`). Any failed check makes the page's text not `reliable`:

   | Issue | Meaning |
   |---|---|
   | `truncated` | over the size limit |
   | `unmapped_characters` | more than 0.5 % without a usable Unicode value |
   | `invisible_text` | more than 1 % drawn in an invisible mode |
   | `page_is_an_image` | one image covers more than half of the page |
   | `hidden_text` | a line with nothing visible at its place |
   | `broken_syllables` | more than 0.5 % of words with a misplaced vowel sign |
   | `legacy_font` | known pre-Unicode Indic font |
   | `not_verified` | OCR failed or found no text |
   | `script_mismatch` | different script from the visible text |
   | `partial_text` | covers less than 85 % of the OCR words |
   | `disagrees_with_ocr` | letter-pair overlap with the OCR words at the same place below 0.4 |

4. **Output.** `Page.pdf_text_layer` (`text`, `reliable`, `issues`, `ocr_agreement`), result schema 1.5. The new export
   `best_txt` takes the stored text for reliable pages and OCR for the others, and labels every page with its source.
   All other exports contain OCR text only. Studio shows the stored text in its own tab.

## Evidence
`scripts/pdf_text_eval.py` → `benchmarks/reports/pdf-text/validation.json`. One real Wikisource validation page per
language, printed by Chromium (Noto and system fonts) and macOS Quartz: 30 PDFs.

| Result | Value |
|---|---|
| PDFs accepted | 25 of 30 |
| Words exact in every accepted PDF | 100 % |
| Lowest OCR agreement of an accepted PDF | 0.526 |
| Highest agreement of wrong text (another page of the same language at the same places) | 0.311 |

- The 0.4 threshold was set on these same PDFs, so they are not an independent test of it.
- Rejected correctly: Quartz Bengali, Malayalam, Punjabi and Tamil (vowel signs in visual order).
- Rejected needlessly: Quartz Gujarati. Its text is exact, but OCR reads that font badly (agreement 0.293).
- Comparing letter pairs over the whole page does not work: another page of the same language scores up to 0.73.
- End to end: all 17 pages of the setup guide PDF are accepted. The searchable PDF made from our own OCR of it is
  rejected on all 17 pages (`invisible_text`, `page_is_an_image`).

## Limits
- **Not protection against forgery.** A PDF can be built so that a few stored words or numbers differ from what is
  visible, and the checks will not notice. Use the OCR text when the document's author is not trusted.
- The evidence covers two producers and clean text. Word, InDesign and TeX PDFs from real use are not measured. A real
  legacy-font PDF was not available; that check is covered by unit tests only.
- The text keeps the order in which the PDF stores it, which is not always the reading order.
- Tables, fields and confidence still come from OCR only.

## Consequences
- The OCR words do not change, so the stored calibration stays valid (ADR-0029).
- Real accuracy numbers for scanned pages do not change either.
- Possible follow-up: put visual-order vowel signs back in logical order instead of rejecting the page.
