# ADR-0052: Several variants are evaluated at once and share model results

Status: Accepted (2026-12-27). `gpu-check.sh` found every text, box and score equal on the GPU; first official run: six variants, 220 pages, 42 minutes

## Context
`run-judge.sh` reads the same 220 validation pages once per variant. The variants differ in a recognizer, a partner or a setting. Detection, layout and most recognizer batches are the same in all of them.

## Decision
1. `evaluate-pages --variants FILE` takes a YAML list of variants (`label`, `recognizer`, `detector`, `layout`, `partners`, `set`). All variants read a page before the next page starts.
2. A memory for one page (`evaluation/page_memory.py`) keeps what the detector, layout, classifier, recognizers and word search gave, by the model and the SHA-256 of the exact input and options. It is emptied after every page.
3. For recognizers the input is the whole batch. A word's scores depend a little on its batch (ADR-0046), so no word is taken from another batch.
4. Every model and the word counts are loaded once (`OCRPipeline.from_registry(beside=...)`).
5. A variant's report, page texts and provenance are as from its own run. The speed fields are empty, with a note. Speed is measured with `models latency-ab`.
6. What was read is stored page by page in `artifacts/page-texts/<report>.part.jsonl`. A rerun uses it only with the same code, libraries, device, word counts, models (version and checksum), settings and dataset. Pages that failed are read again.
7. Finished variants are skipped. A report on other models or settings under the same label is refused.
8. A single variant is read without the memory. `run-judge.sh` uses this when `gpu-check.sh` finds a difference on this GPU, or when reading at once keeps breaking off.
9. `evaluate-pages` without `--variants` gives the same results as before.

## Evidence
CPU, real models, against separate processes: texts, boxes and scores are equal on 2 pages with 3 variants, and on 1 page with 3 variants, one of them with strips. Six variants on 3 pages: recognizer batches 192 -> 72, detector 30 -> 5, layout 18 -> 3, word searches 1995 -> 588. Memory held per page: up to 253 MB. Fourteen rounds of random settings with fake networks were equal to separate runs.

## Limits
- Equality and time on the GPU are not measured yet; `gpu-check.sh` checks equality on 4 pages before every judge reading.
- The reports of all variants arrive together at the end.
- Without word counts the word search is not shared. The table model is not shared.
