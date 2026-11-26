# ADR-0003: Model provenance and scratch-training definition

## Status
Accepted. Implemented in `strataocr/registry/provenance.py` (`ModelProvenance`) and enforced at artifact export and load (`strataocr/registry/checkpoint.py`).

## Context
The product claim is that primary models are original architectures trained from random initialization. That claim must be machine-checkable and impossible to forge by accident (specification sections 3.1 and 5).

## Alternatives
1. Free-text model cards only.
2. Provenance as optional metadata.
3. A strict, validated schema that refuses contradictory records (chosen).

## Decision
`ModelProvenance` records family, version, architecture, initialization, datasets (with manifest hashes and license decisions), training config and hash, git commit, seed, framework versions, device, tokenizer hash, checkpoint file and SHA-256, parameter count, and flags `research_only` and `smoke_test`.

Tracks:
- `strataocr-scratch` (Track A): the validator rejects the record if `initialization_method != "random"`, if `pretrained_weights_used` is true, or if `external_weights_source` is set.
- `research-external` (Track B): if pretrained weights are used, the source must be named.

Dataset rules:
- An artifact trained on any `research_only` dataset must itself be marked `research_only`.
- An artifact referencing a dataset whose license check did not pass (`license_allowed` false) is rejected.

Validation runs at construction, so invalid provenance cannot be serialized.

## Rationale
Validation at the type level prevents a scratch label being applied to a fine-tuned or externally initialized model, and propagates research-only restrictions to derived artifacts.

## Consequences
- Export fails loudly for contradictory metadata.
- Registry registration and promotion rely on this record (see ADR-0014).
- `git_commit` can be `unknown` or end in `-dirty`; the registry blocks stable promotion in that case.

## Risks
- The validator checks declared metadata; it cannot prove that no pretrained weights were loaded by arbitrary code. The model code in this repository has no weight-loading path other than its own artifacts, and code review remains the control.
- Track B tooling does not exist yet; the `research-external` branch is schema-only.
