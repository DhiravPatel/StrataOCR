# ADR-0035: Text printed sideways (vertical text)

## Status
**Both detectors rejected; sideways reading is opt-in and off by default (2026-12-08), session 33.** Spec v2
REQ-OCR-010 (SHOULD) stays partial.

## Context
Spines, margin notes and axis labels print words turned by 90 degrees. The RC5 detector never saw such words and often
splits them into letter-sized boxes, and the pipeline had no way to read them (ADR-0032).

## Decision
1. **Reading (kept, off by default).** With `PipelineConfig.vertical_min_aspect` set (for example 2.0), boxes at least
   that many times taller than wide are also read turned each way (`strataocr/pipeline/vertical.py`):
   - a turned reading wins only if it scores higher and has at least 3 letters or digits;
   - a phrase shares one direction and takes in its short words;
   - vertical lines come after the page's other text, with `Line.rotation` 90 (running up) or 270 (running down),
     result schema 1.4.

   While off, nothing is read twice and the stored calibration stays valid.
2. **Data (kept).** `PagesConfig.vertical_text` adds sideways phrases on free space, from its own RNG stream. Earlier
   datasets stay byte-identical. Dataset: `configs/synthetic/pages-v4-vertical.yaml` (900 / 100 / 100 pages).
3. **Detectors (both rejected, neither registered).** Both are the RC5 recipe plus that dataset:
   - `det-v5-vertical` (`configs/detection/v5-vertical.yaml`);
   - `det-v5b-vertical` (`configs/detection/v5b-vertical.yaml`), which also turns 20 % of the training crops by
     90 degrees (`rotate90_probability`, off by default and then absent from the recorded config).

## Evidence
All runs use recognizer v10-upright (ADR-0034) and validation splits. **No test split was read.**

### Synthetic pages with sideways phrases (100 pages, 510 sideways and 29,679 horizontal words)
| Detector | `vertical_min_aspect` | Sideways located (up / down) | Sideways correct (up / down) | Horizontal located | Horizontal correct |
|---|---|---|---|---|---|
| RC5 | off | 0.578 / 0.598 | 0.000 / 0.006 | 0.920 | 0.674 |
| RC5 | 2.0 | 0.578 / 0.598 | 0.252 / 0.284 | 0.920 | 0.674 |
| v5 | 2.0 | 0.478 / 0.432 | 0.273 / 0.260 | 0.916 | 0.681 |
| v5b | 1.5 | 0.780 / 0.811 | 0.493 / 0.533 | 0.934 | 0.683 |
| v5b | 2.0 | 0.780 / 0.811 | 0.487 / 0.533 | 0.934 | 0.683 |
| v5b | 3.0 | 0.780 / 0.811 | 0.375 / 0.402 | 0.934 | 0.682 |

- v5 keeps sideways words whole but merges small neighbouring ones (merged 253 of 510, against 25 for RC5). Only 1.6 %
  of the words in the vertical dataset are sideways. Turning crops (v5b) fixed most of this.
- v5b read 348 horizontal words as sideways at 2.0. Nearly all come from one page that the orientation step turned by
  270 degrees (`validation-000038`).

### Real Wikisource validation (220 pages, 120 books; paired against RC5 + v10-upright, page CER 0.301868)
| Detector | `vertical_min_aspect` | Page CER | Change [95 %] | Languages worse |
|---|---|---|---|---|
| RC5 | 2.0 | 0.302130 | +0.0003 [+0.0001, +0.0006] | none |
| v5 | off | 0.302931 | +0.0011 [−0.0037, +0.0054] | pa (+0.0248) |
| v5 | 2.0 | 0.302520 | +0.0007 [−0.0042, +0.0051] | pa (+0.0254) |
| v5b | off | 0.308622 | +0.0068 [+0.0019, +0.0115] | pa (+0.0424), gu (+0.0054) |
| v5b | 2.0 | 0.309377 | +0.0075 [+0.0029, +0.0125] | pa (+0.0470), gu (+0.0055), hi (+0.0054) |

Word recall is unchanged within noise for both detectors. Why Punjabi page CER rises was not investigated.

### Page orientation (40 synthetic pages × 4 rotations, `scripts/orientation_eval.py`)
| Detector + recognizer | Correct |
|---|---|
| RC5 + RC6 (served) | 159 / 160 |
| RC5 + v10-upright | 159 / 160 |
| v5 + v10-upright | 159 / 160 |
| v5b + v10-upright | 160 / 160 |

Reports: `benchmarks/reports/vertical/`, `benchmarks/reports/real/comparisons/det-{v5-off,v5-vert2,v5b-off,v5b-vert2,rc5-vert2}-validation.json`.

## Consequences
- The served pipeline is unchanged. Real books here contain almost no sideways text, so any cost on normal text is a
  net loss for them.
- Documents with sideways text can switch on `vertical_min_aspect=2.0`: about a quarter of the sideways words on the
  synthetic pages are read, against almost none. The calibrated confidence is then not available (ADR-0029).
- Before a third detector: find out why Punjabi gets worse, and try a smaller `rotate90_probability`. The v5b recipe
  shows that turned crops are what teaches the detector sideways words.
