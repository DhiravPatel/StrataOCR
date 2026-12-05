# ADR-0007: Dataset manifest and license enforcement

## Status
Accepted. Implemented in `strataocr/data/manifest.py`, `strataocr/data/license_policy.py`, `strataocr/data/validate.py`.

## Context
Unknown license or provenance must fail closed (specification section 4.3). A paper being public does not make its dataset usable.

## Alternatives
1. README-level license notes.
2. A manifest with advisory warnings.
3. A strict manifest schema plus a fail-closed policy and validator (chosen).

## Decision
- Manifest schema (`DatasetManifest`, `extra="forbid"`): dataset id/version, origin, license (SPDX, evidence, verified flag, verifier and date, commercial use, redistribution, derivatives, model-weights redistribution), privacy, tasks, languages, scripts, annotation format, split policy, splits with annotation SHA-256 and counts.
- `evaluate_license(manifest, purpose)` with purposes `training-commercial` (default), `training-research` and `evaluation`. Rules are detailed in `docs/data-governance/license-policy.md`.
- `validate_dataset` checks: manifest schema, license decision, annotation and image checksums, corrupt or unreadable images, size limits (decompression-bomb guard), Unicode label rules, script/language consistency, declared language coverage, duplicate ids, cross-split leakage by image hash and by text (when `isolate_by` includes text) and by other meta keys, path traversal, and record counts and dimensions.
- Training refuses datasets that fail validation. Evaluation also validates its dataset first.

## Rationale
Putting the rules in code and tests makes "unverified data is blocked" a property of the system, not a convention.

## Consequences
- Every dataset, including synthetic data, ships with a manifest; the generator writes one.
- Unreviewed SPDX identifiers are rejected until added through an ADR.
- A verified license still requires a human to set `verified`, `verified_by`, `verified_on`; the code checks that these fields exist, not that the claim is true.

## Risks
- Human error in recording license facts is not detectable by the validator.
- Leakage detection is exact-match (image hash, exact text); near-duplicates are not detected.
- Validation reads every image and may be slow on large datasets (`--skip-images` exists but weakens checks).

## Amendment 2026-12-03: perceptual near-duplicate detection (spec v2 Phase 1 "dedup", §10.8)
- **Check.** The validator hashes every image it already decodes with a 64-bit DCT perceptual hash
  (`strataocr/data/dedup.py`). A banded index (4 × 16 bits) finds every pair within Hamming distance 3 without
  comparing all pairs. Buckets with more than 64 members (near-blank images) are counted, not expanded.
- **Severity.** Cross-split pairs that are not byte-identical are **warnings** (`near_duplicate_image`, the first 20
  listed, then a count). A perceptual hash can match two different pages of one template, so a person reviews them.
  Byte-identical images across splits remain the `leakage_image` error. Within-split pairs are counted in
  `stats.near_duplicates`.
- **Cost.** About 88 µs per image, about 9 s for a 104k-crop dataset.
- **Findings (2026-12-03):**
  - Real Wikisource evaluation set: 435 pages, **0** near-duplicate pairs within or across validation and test.
  - `strata-synth-crops-v2-r2` (104,593 crops): 612 cross-split pairs. 603 of them are the **same word** drawn almost
    identically in train and test (for example মোট, ಶಾಲೆ).
    - Synthetic crop splits are disjoint by page, not by word, so frequent words recur and synthetic test CER is
      somewhat optimistic.
    - Real-data decisions (ADR-0026) are not affected.
    - Isolating synthetic crop splits by text is a possible future generator option. It would change every crop
      dataset hash, so it is not done silently.
- **Tests:** `tests/unit/test_dedup.py`:
  - re-encoded and rescaled copies match, while other pages do not;
  - band-index recall up to distance 3;
  - degenerate buckets are skipped;
  - the validator warns on a re-encoded cross-split copy.

## Amendment (2026-12-04): near-duplicate text across splits (T-087)

Exact text across splits is already `leakage_text` (an error when splits isolate by text) or
`text_shared_across_splits` (a warning). The validator now also finds **near-identical** texts across splits, such as
a line retyped with a few changes or a corrected re-issue of a page.

**Method** (`strataocr/data/dedup.py`):
- MinHash over character 5-grams: 64 multiply-shift hash functions over 64-bit BLAKE2b shingle hashes. Python's
  `hash()` is not used, so results do not depend on `PYTHONHASHSEED` (tested).
- LSH with 16 bands of 4 rows finds a pair at Jaccard 0.8 with probability above 0.999.
- Every candidate pair is checked exactly against Jaccard ≥ 0.8.
- Only texts of at least 40 code points (lines and pages) take part. Words and short labels repeat legitimately
  across splits; in the synthetic crop sets they share one lexicon.
- Buckets with more than 64 members are counted and skipped, which keeps the cost linear.

**Output:**
- Cross-split pairs that are not identical become `near_duplicate_text` warnings for human review: at most 20
  listed, then a summary.
- `stats.near_duplicate_texts` records `checked`, `cross_split_pairs`, `within_split_pairs` and
  `oversized_buckets_skipped`.

**Findings:**
- Real Wikisource set: 1,872 long lines checked, **0** cross-split pairs. The 142 within-split pairs are repeated
  running headers inside one book.
- `strata-synth-lines-multiscript-smoke`: 116 long lines checked, 0 pairs.
