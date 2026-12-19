# Dataset license policy

Source of truth: `strataocr/data/license_policy.py` (`evaluate_license`). This page restates it; if they disagree, the code governs and this page is a bug.

The policy is fail-closed: anything unverified, unknown or without evidence is rejected for every purpose.

## Purposes
| Purpose | Meaning |
|---|---|
| `training-commercial` (default) | Data may train models whose weights StrataOCR may redistribute for any purpose. |
| `training-research` | Research-only models. Terms must be known; commercial use may be prohibited. Resulting artifacts must be marked `research_only`. |
| `evaluation` | Held-out evaluation only; never feeds training. |

## Rules applied to every purpose
Each failed rule adds a reason; the dataset is allowed only if there are no reasons.
1. `license.spdx` must not be empty, `UNVERIFIED`, `UNKNOWN`, `NOASSERTION` or `NONE` (case-insensitive).
2. The SPDX id must be in the reviewed lists. Known permissive: `CC0-1.0`, `CC-BY-4.0`, `CC-BY-SA-4.0`, `Apache-2.0`, `MIT`, `BSD-3-Clause`, `OFL-1.1`, `LicenseRef-StrataOCR-Synthetic`. Known restricted: `CC-BY-NC-4.0`, `CC-BY-NC-SA-4.0`, `CC-BY-NC-ND-4.0`, `LicenseRef-Research-Only`. Any other id is rejected until added through an ADR.
   Synthetic datasets with `text: v2`, `v3` or `v4` (ADR-0037, ADR-0039) also contain single words from Unicode CLDR names (Unicode-3.0,
   permissive, notice required). They list it under `license.components` and set `attribution_required`. The license
   text is in `strataocr/synthetic/lexicon/cldr/README.md`. With `text: v4` they also contain single words from CC0-1.0
   text (Common Voice sentences, Wikidata); sources and evidence are in `strataocr/synthetic/lexicon/words/README.md`.
3. `license.verified` must be true.
4. `license.evidence` or `license.license_url` must be present.
5. If verified, `verified_by` and `verified_on` must both be recorded.
6. `privacy.contains_personal_data` must be known (not null); if true, `privacy.consent_status` must be `obtained`.

## Additional rules by purpose
- `training-commercial`: `commercial_use` must be `allowed`; `model_weights_redistribution` must be `allowed`; the SPDX id must not be in the restricted list.
- `training-research`: `commercial_use` must not be `unknown`; `derivatives` must not be `prohibited` (models are derivatives). `research_only` is set to true when `commercial_use` is not `allowed` or the id is restricted.
- `evaluation`: no additional rules.

## Output
`LicenseDecision(purpose, allowed, reasons, research_only)`. `strataocr dataset validate` reports it and records each reason as a `license_rejected` error. Training stops if validation fails. The decision (`license_purpose`, `license_allowed`, `research_only`) is stored in model provenance (`DatasetRef`); provenance rejects artifacts trained on research-only data unless the artifact is marked `research_only`, and rejects datasets whose check did not pass.

## Limits
The policy checks recorded metadata. It cannot confirm that a human verified the license correctly; reviewers must check the evidence.
