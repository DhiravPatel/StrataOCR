# Importing manually provided data

StrataOCR does not download datasets. A user obtains data under its terms, converts annotations, and describes the result in a manifest. Training and evaluation use the manifest only.

## Steps
1. **Obtain legitimately.** Download or collect the data outside StrataOCR. Read the license and terms of the exact version (see `candidate-datasets.md` checklist). If you cannot determine the terms, stop: leave `license.spdx: UNVERIFIED`.
2. **Place files** under a data root such as `datasets/raw/<name>/` (contents are gitignored). Do not commit data.
3. **Write annotations** as JSONL in `strata-lines-jsonl` (or `strata-pages-jsonl`) format; see `dataset-manifest.md`. Labels must be NFC. Compute image SHA-256 values and the annotation file SHA-256.
4. **Create the splits yourself** with isolation appropriate to the data (by writer, document, or text), and declare it in `split_policy.isolate_by`. Keep a test split untouched by tuning.
5. **Write the manifest** (YAML) with origin, license SPDX id, evidence or URL, permissions (`commercial_use`, `redistribution`, `derivatives`, `model_weights_redistribution`), privacy status, languages and scripts, split entries with checksums and counts, and known limitations.
6. **Only set `license.verified: true`** when the verification has been done, with `verified_by` and `verified_on`. Do not set it to make validation pass.
7. **Validate:**
   ```bash
   strataocr dataset validate path/to/manifest.yaml --purpose training-commercial
   ```
   Use `--purpose training-research` for data whose terms prohibit commercial use (the resulting models are `research_only`), or `--purpose evaluation` for held-out sets. Exit code 0 means passed; 1 means failed. Fix every error; do not use `--skip-images` for the final check.
8. **Reference the manifest** in a training or evaluation config. Training and evaluation re-run validation and refuse to proceed on failure.

## Annotation exports from the server (ADR-0022)
`GET /api/v1/annotations/exports/{id}/download` returns a `tar.gz` that contains `manifest.yaml`, `<split>.jsonl`,
`images/` and `PROVENANCE.json`. The archive's SHA-256 is in the `X-Content-SHA256` header. The manifest is
deliberately **not usable** as delivered: the license is `UNVERIFIED` and consent is `unknown`. To use it:

1. Confirm who holds the rights to the uploaded documents and whether they contain personal data.
2. Decide which splits the dataset may serve. Keep any held-out test pages away from model development.
3. Edit `manifest.yaml`:
   - `license`: SPDX id or `LicenseRef-*`, `evidence`, `verified: true`, `verified_by`, `verified_on`, and the
     `commercial_use` / `redistribution` / `model_weights_redistribution` permissions.
   - `privacy`: `contains_personal_data` and `consent_status`.
   - `dataset.maintainer`.
4. Run `strataocr dataset validate <manifest>`. It must pass for the intended purpose.
5. Keep `PROVENANCE.json` with the dataset. It names every annotation revision, its author and its approver.

Never mark a license verified without the evidence (CLAUDE.md: "Don't mark a license verified without evidence").

## Why unverified data is blocked
- Training on data you cannot legally use contaminates every model derived from it and its redistribution.
- Provenance records dataset ids and license decisions inside each artifact; an artifact referencing a failed license check is rejected (ADR-0003).
- Fail-closed behavior means a missing or unknown field is treated as a problem, not as permission.

## What the validator does not do
It does not verify that the license claim is true, detect near-duplicate images, or check labels against image content. Those remain the responsibility of the person who writes the manifest and of reviewers.
