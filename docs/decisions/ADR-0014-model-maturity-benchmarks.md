# ADR-0014: Model maturity and benchmark policy

## Status
Accepted for the registry lifecycle and the recognition evaluator (`strataocr/registry/registry.py`, `strataocr/evaluation/recognition_eval.py`). Detection, layout, table and end-to-end benchmarks are Planned.

## Context
Specification sections 6 and 12 require release gates and forbid unsupported accuracy claims.

## Alternatives
1. Informal "good enough" promotion.
2. Automatic promotion on metric thresholds.
3. Explicit statuses with mechanical gates and human confirmation (chosen).

## Decision
Registry statuses: `experimental` -> `candidate` -> `stable` -> `archived`.
- `register` verifies checksum and provenance; new entries are `experimental`.
- `candidate` requires a held-out evaluation report (a JSON in the artifact's `evaluations/` whose `split` is `test`) and `model_card.md`.
- `stable` requires: current status `candidate`; not a smoke-test model; not research-only; a known, clean git commit; explicit confirmation. Smoke models can never be stable. The previous stable of the family becomes `archived`; `rollback` restores the most recently archived one. Every transition is written to `registry_audit`.
- `activate` can select any version for inference, including non-stable ones, for development.

Evaluation reports (`evaluate_recognizer`) record: dataset id, version, license and origin, manifest SHA-256, split annotation SHA-256, checkpoint SHA-256, hardware (`DeviceInfo`), runtime versions, preprocessing version, decoder, batch size, normalization rules, timing methodology (wall clock per batch after one warm-up, accelerator synchronized), exclusions and limitations.

The evaluator validates the dataset first and refuses to evaluate on a split that appears in the model's `splits_used` for the same dataset id.

## Rationale
Mechanical gates prevent smoke runs and research-only models from being presented as releases; recording methodology makes numbers reproducible and comparable.

## Consequences
- No metric is reported unless an evaluation actually ran.
- `candidate` does not check metric values, only the existence of a held-out report; humans judge adequacy.
- Provenance `splits_used` lists training and validation splits; the guard matches by dataset id, not by content hash, so a copied dataset under a new id bypasses it.

## Risks
- Report existence is not report quality; reports are not signed.
- Repeated tuning against the test split is not technically detectable.
- Specification gates not yet automated: robustness tests, security review, per-script thresholds.
