# ADR-0032: Read word boxes taller than wide upright

## Status
**Accepted (2026-12-07), session 31.** On by default (`PipelineConfig.tall_words = "upright"`).

**Correction (2026-12-07, ADR-0034):** this ADR says tall words were "turned 90 degrees". They were not turned. The old
crop **stretched them sideways** into a wide image, with the top still on top. Read "turned" below as "stretched". The
measurements and the decision are unaffected.

## Context
`crop_word` rectifies each detected word with its minimum-area rectangle and always made the **long side** the
text axis. A word box taller than wide was therefore turned 90 degrees before recognition.

On upright pages such boxes are common: single tall syllables with vowel signs above and below (के, से, है, તે, ਹੈ),
"I", digits and danda. On a quarter of the real **validation** pages (55 pages, 10,399 words), 9.4 % of words were
taller than wide: Hindi 20 %, Punjabi 15 %, Gujarati 10 %, English 3 %.

Recognizer training crops are cut by the same function (`synthetic/crops.py`), so the recognizer has learned to read
turned tall words. That is why most of them still came out right. It has also seen the same syllables upright,
whenever their box happened to be slightly wider than tall.

## Decision
1. `crop_word(..., upright=True)` uses the side closest to the page's horizontal as the text axis. For every box
   whose default crop is not turned, the result is the same as before; a test checks this byte-for-byte.
2. `PipelineConfig.tall_words`:
   - `rotate`: the old behaviour;
   - `upright`: tall words are read as they stand;
   - `best`: read both ways and keep the higher recognizer score; ties keep `rotate`.

   **Default `upright`.** All crops are cut with `upright=True` at once, so there is no second read and no extra
   cost. TTA re-crops (`accurate` profile) use the same orientation.
3. `turned_by_crop(poly)` names the affected boxes: those whose default text axis is more than 45° off horizontal.
4. `CropsConfig.upright_tall_words` (default False, so every earlier dataset is byte-identical) cuts training crops the
   same way. **New recognizer training data should set it**, so training matches serving.
5. `tall_words` changes the recognised words, so it is part of the calibration fingerprint. The calibration was refit
   for the new default (ADR-0029 rule: every new default setting needs `strataocr calibrate`).

## Evidence (real Wikisource **validation**, 220 pages, 120 books; paired bootstrap over books; vs session 30 served)
| `tall_words` | Page CER | Δ CER | Word recall | Languages better / worse |
|---|---|---|---|---|
| `rotate` (session 30 served) | 0.317438 | – | 0.296246 | – |
| `best` | 0.316197 | −0.0012 [−0.0017, −0.0008] | 0.299701 | 5 / 0 (bn, gu, hi, mr, pa) |
| **`upright`** | **0.315990** | **−0.0014 [−0.0020, −0.0009]** | **0.300661** | **7 / 0** (bn, en, gu, hi, kn, mr, pa) |

Reports: `benchmarks/reports/real/candidates/strata-real-wikisource-0.2.0-validation-tall-{best,upright}.json`.

### Served pipeline with the default (single pass), paired against session 30
| Real split | Before | After | Δ CER | Word recall | Languages better / worse |
|---|---|---|---|---|---|
| validation | 0.317438 | 0.316019 | −0.0014 [−0.0020, −0.0009] | 0.296246 → 0.300387 | – |
| **test** (read once) | 0.370736 | **0.369482** | **−0.0013 [−0.0018, −0.0007]** | 0.253222 → 0.257290 | 6 / 0 (bn, en, gu, kn, mr, pa) |

The single-pass default matches the two-pass measurement (0.316019 against 0.315990).
Reports: `benchmarks/reports/real/strata-real-wikisource-0.2.0-{validation,test}.json`,
`benchmarks/reports/real/comparisons/tall-words-{validation,test}.json`.

**Calibration refit** (`strataocr calibrate --manifest datasets/real/strata-real-wikisource/manifest.yaml --split
validation --check-split test`): report `d2da79b7e0521f18`, a = 0.8018, b = −2.4688. Fit on validation:
ECE 0.469 → 0.036. Checked on test: ECE 0.483 → **0.032**, Brier 0.409 → 0.152. A served page carries
`calibrated_confidence` on every word.

## Vertical text (REQ-OCR-010) is still not supported
Tall boxes have height/width ratios of 1.3 (median), 1.9 (90th percentile) and 3.4 (99th percentile) on real pages.
The few above that are thin glyphs and rules, which also read best upright.

A rendered test page with a vertical "Chapter Seven" (one running up, one running down) shows the actual limit: the
**detector splits each vertical phrase into about five letter-sized boxes**. Every `tall_words` mode then reads
garbage. The detector never saw vertical words in training. Supporting vertical text needs:
- rotated and vertical words in the synthetic detector data, and a detector retrain;
- a 90° or 270° direction choice in recognition (read both, keep the higher score).

That is follow-up T-097. This decision changes nothing for vertical text, which was already unreadable.

## Consequences
- Tall syllables, digits and single letters are read upright: real word recall +0.4 points on validation.
- The served recognizer was trained on turned tall crops. Its next training data should use `upright_tall_words`
  (T-096 note in NEXT_SESSION).
