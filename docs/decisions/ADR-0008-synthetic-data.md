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
