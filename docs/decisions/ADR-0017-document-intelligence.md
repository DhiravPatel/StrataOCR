# ADR-0017: Document intelligence — scratch classifier plus evidence-only field extraction

## Status
Accepted. Implemented in `strataocr/document/` and `strataocr/training/classification.py`. Evaluated by
`strataocr/evaluation/fields_eval.py`.

## Context
Prompt §16 requires document classification, invoice, receipt and form structure, key-value extraction, field
provenance, confidence and ambiguity reporting, no hallucinated values, and no external LLM.

## Decision
- **Classification:** StrataDocNet, a compact residual CNN trained from scratch on whole pages (384 px). The output
  is a raw softmax with the top alternatives. It is optional in the pipeline (active model `strataocr-doc-classifier`).
  The labels are synthetic template types, which is a much easier task than real classification, so results are
  labelled accordingly.
- **Fields:** deterministic rules over recognized words only. Keys end with ':'. In form-field blocks without a
  colon, the largest word gap splits key from value. Typed entities (date, amount, identifier, phone, percentage)
  are matched by pattern.
- **Provenance:** every field carries word references, polygons and the minimum raw recognizer score.
- **No guessing:** missing values stay `null`, conflicting values for one key are flagged `ambiguous`, and nothing
  is normalized unless parsing is unambiguous.

## Rationale
It is traceable by construction and can never hallucinate. It also gives the baseline that any future learned
extractor must beat on the same evaluation.

## Risks
- Rules depend on layout quality and OCR accuracy, and exact-match evaluation is strict.
- Real invoices need schema mapping (synonyms, multi-line values), which is future work.
