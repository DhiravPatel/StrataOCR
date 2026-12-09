# ADR-0008: Synthetic data architecture

## Status
Accepted for line generation (`strataocr/synthetic/`). Full-page and template generation (letters, forms, receipts, invoices, tables) is Planned.

## Context
The first training data must be legally clean and exactly labeled. Real data requires license verification (ADR-0007).

## Alternatives
1. Scrape text from the web (copyright exposure).
2. Use system fonts (license and reproducibility problems).
3. Original lexicons, pinned OFL fonts, and a deterministic generator (chosen).

## Decision
- Determinism: per-sample seeds from `numpy.random.default_rng([seed, split_idx, i, attempt])`; rendering uses an independent stream. Output is the same for any worker count.
- Text sources: repo-authored CC0 lexicons (`strataocr/synthetic/lexicon/`), a Unicode syllable generator, and structured tokens (numbers, prices, dates, identifiers, phone numbers, percentages).
- Fonts: OFL-1.1 Noto fonts pinned by SHA-256 in `configs/fonts/inventory.yaml`; binaries are gitignored and verified by `strataocr fonts verify`.
- Shaping: HarfBuzz via Pillow libraqm is required; generation fails if it is missing.
- Font runs: text is segmented per grapheme into font runs with a cmap coverage check, so missing glyphs (tofu) are avoided.
- Degradations: blur, motion blur, noise, salt-and-pepper, JPEG, low contrast, downscale, shadow, uneven illumination, stains, fold, bleed-through, rotate, perspective, shear. Geometric operations return a homography.
- Splits are text-disjoint; test texts are drawn first, then validation, then train.
- Output is written to a staging directory then renamed into place; the generator writes a manifest with license components.

## Rationale
Original text and open fonts avoid copyright exposure; determinism and exact labels make experiments reproducible.

## Consequences
- Lexicons are word lists combined randomly; they do not form meaningful prose, so the language model implied by the data is weak.
- Results on synthetic data do not predict real-document accuracy (`docs/research/synthetic-to-real-gap.md`).
- The staging swap removes an existing output directory (with `--overwrite`) before renaming, so the final step is not strictly atomic.

## Risks
- Limited font diversity per script (a small set of Noto families).
- Libraqm availability varies by platform.
- Homographies are returned but only line generation uses them today.

## Amendment (2026-11-26): hash-seed determinism bug fixed in the page generator

**Bug.** `_Composer` drew per-script fonts while iterating a Python `set` of script names. Set iteration order
depends on per-process hash randomization (`PYTHONHASHSEED`). For pages whose script has more than one font per
weight (Devanagari: Sans and Serif), the random draws, and therefore the fonts and glyph geometry, varied between
processes. It was found by regenerating `pages-smoke` from its config: 80 of 1200 pages differed. The first
explanation (the default layout list had grown) was ruled out by pinning the layouts. Generating Hindi pages from
the committed generator under `PYTHONHASHSEED=0` and `=3` produced different hashes.

**Fix.** Iterate in `sorted()` order (`pages.py`, and defensively `lines.py`). The generator id is now
`strataocr.synthetic.pages 0.1.0 r2`. The regression test `tests/unit/test_hashseed_reproducibility.py` runs
generation in subprocesses with different hash seeds. The existing in-process determinism test could not catch
this.

**Impact.** The page-derived datasets generated before the fix (pages-smoke, layout-smoke, crops v1/v2,
tables-v2) have correct labels but are not byte-reproducible from config. Trained models stay reproducible
because their provenance pins the on-disk manifests by SHA-256. Keep those dataset directories, or regenerate
with r2 and retrain. Line datasets were unaffected (`_pick_fonts` already sorted).

## Amendment (2026-12-02): book-print fonts and print realism (T-062)

**Why.** The first real evaluation (ADR-0026) showed recognition, not detection, dominating the error. Inventory v1
has only Noto Sans (2 faces per script), while real books are mostly serif letterpress.

**What changed.**
- **`configs/fonts/inventory-v2.yaml`:** a pinned superset of v1, 48 OFL-1.1 fonts with 4–7 faces per script.
  - It adds Noto Serif (regular and bold) for every script, the Tiro Indic faces (letterpress-style; Devanagari
    Hindi/Marathi, Bangla, Tamil, Telugu, Kannada, Gurmukhi), Old Standard (19th-century Latin) and Manjari (Malayalam
    with traditional stacked conjuncts).
  - Each font's own name table states the OFL.
  - `scripts/fetch_fonts.py` fetches every inventory and refuses conflicting pins.
- **Page and crop configs:** they take `font_inventory` and `print_realism` (the per-page probability of ink
  spread/starvation, aged paper and bitonal scanning).
  - Print effects use their own RNG stream (`[seed, split, index, 11]`).
  - Both settings are left out of the recorded and hashed config while unset.
- **Rendering:** a grapheme no chosen font covers is drawn with the first approved font of the same weight that covers
  it, by font id (no RNG). Before, it raised; it never drew tofu.

**Reproducibility, checked.**
- Pages rendered from `crops-v2`, `pages-smoke` and `tables-v3b` hash identically with HEAD code and with this code
  (image, regions, meta).
- Every dataset whose recorded generator-config hash matched before still matches.

**Result (`crops-v3` → recognizer `rec-v4-book`).** Real Wikisource page CER with the served pipeline:

| split | before | after | role |
|---|---|---|---|
| validation | 0.489 | 0.401 | decision |
| test | 0.535 | 0.473 | confirmation, paired CI95 [−0.090, −0.039] |

Synthetic held-out CER also improved (crops-v2-r2 0.047 → 0.036).

### Amendment (2026-12-02): letter-spaced pages (T-062, detector side)
- **Setting:** `PagesConfig.letter_spacing`, also passed through from crop configs, is the per-page probability that
  a page is set like letter-spaced movable type.
  - Each spacing unit is drawn separately, 0.08–0.35 em apart.
  - Word spaces widen by the same amount.
  - The word keeps one box and one label.
  - The amount is recorded in page meta as `letter_spacing`.
- **RNG:** the choice and the amount come from their own stream (`[seed, split, index, 13]`).
- **Unchanged datasets:** unset, the setting is left out of the hashed config. With HEAD code and this code, renders
  of `pages-smoke`, `layout-smoke` and `tables-v3b` hash identically.
- **Spacing units** (`render.spacing_units`) are grapheme clusters (UAX #29). A cluster that ends in a virama, ZWJ or
  ZWNJ stays with the next one, so conjuncts and subjoined forms are never drawn apart with a visible halant.
  - This matters because UAX #29 keeps Devanagari, Bengali, Gujarati, Telugu and Malayalam conjuncts together, but
    splits Gurmukhi ਪ੍|ਰ and Kannada ನ್|ನ.
- **Why:** real letterpress Malayalam and Telugu pages split into fragments under the detector (ADR-0006
  amendment 2).

### Amendment (2026-12-03): traditional orthography, oblique type, v2 syllables (T-066)
**Why.** After RC4, ml, te and ta were still above 0.5 real page CER. A grapheme-aligned error profile on the
Wikisource **validation** split (detector `det-v4-book`; test not used) showed three causes:
- **Attached vowel signs and stacked conjuncts read as the bare letter:** കു→ക, ന്ന→ന, ക്ക→ക, ൾ→ഠം; ము→మ, ని→న; து→த.
  - Real Malayalam books use the traditional orthography (stacked conjuncts, ligated ു/ൂ).
  - Both Noto Malayalam faces draw the reformed forms; only Manjari drew traditional forms.
  - Real Telugu letterpress draws the ra-vattu as a bracket in front of the letter (ప్ర); none of our Telugu faces did.
- **Slanted type:** many real Tamil (and some Telugu) books are set in oblique DTP faces. No dataset had slanted text.
- **A label ambiguity in the syllable generator (v1):**
  - For Tamil, v1 adds the anusvara U+0B82 to about 10% of syllables. It is drawn as a dot above, like the pulli
    (U+0BCD), so one glyph had two labels.
  - The anusvara is not used in modern Tamil. The model wrote ன் as னஂ (30 times on validation).
  - v1 also never produces the very common Tamil word-final dead consonant.

**What changed (all opt-in, earlier datasets unchanged).**
- **`configs/fonts/inventory-v3.yaml`:** a pinned superset of v2 (53 fonts).
  - Rachana regular and bold (Swathanthra Malayalam Computing, tag Version7.0.3): traditional Malayalam, "designed for
    printing old Malayalam books". The regular face is dual OFL-1.1/GPL-3+, and the OFL is used.
  - Mandali, Peddana and Suranna (google/fonts at commit 90abd17): Telugu news/book faces with the letterpress
    bracket ra-vattu.
  - Each font's name table states OFL-1.1, and every URL is pinned to a commit.
  - Build-time only: `scripts/fetch_fonts.py` (`make fonts`, CI, the container build) now also downloads from
    gitlab.com (Rachana). Every file is SHA-256 checked, and nothing is fetched at runtime.
- **`PagesConfig.oblique`** (also in crop configs): the per-page probability of an oblique face.
  - Every word is sheared 0.12–0.30 (tangent of the slant) to the right inside its upright box (`render.shear_mask`;
    rows do not move, so baselines stay valid).
  - It uses its own RNG stream (`[seed, split, index, 17]`), and the amount is recorded in page meta as `oblique`.
- **`PagesConfig.syllables: v2`** (also in crop configs; `TextSampler(syllables="v2")`):
  - Tamil: no anusvara, and about 30% of syllables end in a dead consonant with pulli.
  - Malayalam: the last syllable may end in an atomic chillu (ൺ ൻ ർ ൽ ൾ) or a virama.
  - Other scripts, and v1 (the default), draw exactly as before.
- **`crops-v4`** uses all of the above plus `letter_spacing`, weighting ml, te and ta.

**Reproducibility, checked.** Renders from `crops-v3`, `crops-v2`, `pages-smoke`, `pages-v3-book`, `tables-v3b` and
`layout-smoke` hash identically with HEAD code (6c25549) and with this code (image, regions, meta).

**Result (`crops-v4` → recognizer `rec-v5-book`, random init, v4-book recipe + crops-v4).** Real Wikisource page CER
with the served pipeline (active RC5 detector), paired over 120 books:

| split | before | after | role |
|---|---|---|---|
| validation | 0.368 | 0.343 | decision, CI95 [−0.032, −0.020] |
| test | 0.427 | 0.403 | confirmation, CI95 [−0.030, −0.017] |

- **Per language on test:** ta −0.063, ml −0.041, te −0.034 and en −0.031; kn, gu and mr are also better. bn, hi and
  pa are within noise, and none is worse.
- **Synthetic held-out CER, paired:** crops-v2-r2 0.0357 → 0.0326, crops-v3-r4 0.118 → 0.096, crops-v4 0.188 → 0.100.
- **Activation:** RC6 rebuilds it from a clean commit.

## Amendment (2026-12-04): layout classes v2 and crop padding 0.15 data (T-085, T-084)

**`PagesConfig.layout_classes: v2`** (spec v2 REQ-LAY-001). This option adds four layout classes after the page
layout is drawn:
- **footnote** (`paragraphs`, `book`; p = 0.6): a short rule and one or two small lines (0.6–0.8 × body size)
  between the body text and the page number. The first line starts with a footnote marker.
- **footer** (`paragraphs`, `book`, `letter`, `invoice`, `form`; p = 0.5): one small line in the bottom margin. On
  pages with a centred page number it stays in the left half.
- **signature** (every `letter`): a pen scribble between the closing line and the typed name. The signature block
  covers the scribble and the name, and the `signature` words map to the new class instead of `paragraph`.
- **stamp** (`invoice`, `receipt`, `form`, `letter`; p = 0.6): a single or double ring, or a box, at a random ink level
  0.35–0.9, with one or two short bold words inside. It is placed only on blank space.

How it is built:
- Elements go only where the ink canvas is empty (`_Composer.free`), so earlier ground truth never changes.
- Non-word ink joins its block through `_Composer.mark`.
- Footnotes come before the page number in reading order.
- An own RNG stream (`[seed, split, index, 19]`) is swapped in for the additions. Page meta records
  `layout_classes_v2`, and the option is left out of recorded configs while unset.
- `LAYOUT_CLASSES_V2` lists the 14 classes.

Checks:
- Renders of `crops-v3`, `crops-v2`, `crops-v4`, `pages-smoke`, `pages-v3-book`, `tables-v3b` and `layout-smoke` hash
  identically before and after the change: 21 pages, image + regions + meta.
- `tests/unit/test_layout_classes_v2.py` covers:
  - v2 off changes nothing;
  - v2 only adds;
  - added words never overlap earlier words;
  - reading order stays strictly increasing;
  - identical output across `PYTHONHASHSEED` values.
- Dataset `strata-synth-layout-v2` (`configs/synthetic/layout-v2.yaml`) has 2,500 / 120 / 160 pages and validates for
  commercial training.

**`crops-v5`**: `crops-v4` cut at the served crop padding of 0.15 (ADR-0028); same seed, pages and words. The recognizer
`rec-v6-pad` is the v5-book recipe with crops-v4 replaced by crops-v5, to isolate the train/serve padding match. On
real validation it is **not better**:
- page CER +0.005, CI95 [−0.001, +0.014];
- ta +0.013 and kn +0.025, both significantly worse;
- pa −0.016 and mr −0.009, both better.

Recognizers trained on 0.25-padded crops already read 0.15-padded crops well, so `rec-v6-pad` is rejected.

**`rec-v7-h64`** (v6 with input height 48 → 64; same data, schedule and seed) is **not better** either:
- real validation page CER +0.005, CI95 [−0.002, +0.015];
- ta +0.014, kn +0.016 and gu +0.010, all significantly worse;
- mr −0.014, better.

v6 and v7 score the same (0.3241 and 0.3239), and both have a worse AER than the active recognizer.

**Conclusion (T-084).** Neither the crop geometry nor the input resolution limits the recognizer on real books. The
remaining errors (vowel signs and stacked conjuncts read as the bare letter, Tamil stem confusions) come from the gap
between synthetic and real typography and orthography. The next recognizer work should change the *data*:
- more real-world type designs and old orthographies;
- old English print (long s, which vocabulary v1 cannot even output: 0.6% of English validation characters);
- not the input pipeline.

Both experiments stay unregistered. Their reports: `benchmarks/reports/real/comparisons/rec-v{6-pad,7-h64}-validation.json`.

## Amendment (2026-12-05): inventory-v4 book faces, the long s, vocabulary v2 (T-089)

T-084 showed that the recognizer's real-book errors come from typography and orthography, not geometry. This
amendment widens both.

- **`configs/fonts/inventory-v4.yaml`**: inventory-v3 unchanged, plus 17 static OFL faces from google/fonts at commit
  `4662aa0` (2026-12-04).
  - Tamil: Hind Madurai (regular, bold), Mukta Malar (regular, bold), Pavanam, Meera Inimai.
  - Malayalam: Gayathri (regular, bold).
  - Telugu book faces: Ramaraja, Gurajada, NTR, Mallanna, Tenali Ramakrishna, Sree Krushnadevaraya.
  - English: IM Fell English, DW Pica and Great Primer romans, digitised 17th-century letterpress types with the long s.
  - Every file is SHA-256 pinned, and each font's own name table states the OFL. Gidugu was left out because its name
    table states no licence: fail closed.
  - Build-time only: `make fonts` verifies 70/70 pins.
- **`PagesConfig.long_s`** (also in crop configs): the per-page probability that an *English* page uses the old
  orthography.
  - Every `s` becomes `ſ` except word-finally (before a non-letter) and next to an `f` (`pages.long_s_word`).
  - It uses its own RNG stream (`[seed, split, index, 23]`), and page meta records `long_s: true`.
  - Non-English pages are never touched.
  - The real Wikisource English validation text has 118 long s characters (0.6% of English characters).
- **`configs/recognition/vocab-v2.json`**: vocabulary v1 plus `ſ` (945 tokens). Vocabulary v1 cannot output the
  character at all, so every long s in the ground truth was an error.
- **Reproducibility:** renders of the 7 earlier configs (21 pages) still hash identically, and both options are left
  out of recorded configs while unset.
- **Data and experiment:**
  - `crops-v6` (`configs/synthetic/crops-v6.yaml`): the crops-v4 setup with inventory-v4, `long_s: 0.3`, English
    weight 1.5 and seed 9595.
  - `rec-v8-type` (`configs/recognition/v8-type.yaml`): the v5-book recipe with crops-v4 replaced by crops-v6, and
    vocabulary v2.
- **Result (real validation, paired over books, against the active RC6 recognizer): not better.**
  - Overall page CER +0.0004, CI95 [−0.003, +0.004].
  - bn −0.009: better.
  - en −0.011, CI [−0.020, +0.000], p = 0.056: borderline. It now outputs the long s.
  - kn +0.022 and gu +0.009: worse.
  - **Rejected.** It stays unregistered. inventory-v4, `long_s` and vocabulary v2 stay available as opt-in options.

**Conclusion after T-084 and T-089.** Three controlled recognizer experiments failed to move real validation page CER
from about 0.319: crop geometry (v6), input resolution (v7), and typography plus orthography (v8). Synthetic data
alone appears to have reached its plateau for real book pages. The next real gain probably needs *real* training text
(licensed page images with transcriptions), which is an owner decision. The Wikisource set is evaluation-only
(ADR-0026). The annotation workflow (ADR-0022) can produce such data.

**Correction (2026-12-08, ADR-0037): this conclusion was wrong.** The limit was the words, not synthetic data: about two
thirds of the training words came from lists of about 50 words per language. With varied words the same model reads
real pages far better.
