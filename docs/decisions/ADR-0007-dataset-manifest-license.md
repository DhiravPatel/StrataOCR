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
