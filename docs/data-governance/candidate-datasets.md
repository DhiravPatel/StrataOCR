# Candidate public datasets

None of the datasets below has been imported, downloaded or verified by this project. Status for every entry: **UNVERIFIED / not imported**. Being described in a paper, or being freely downloadable, does not make a dataset usable. Licenses are not stated here; each must be established "to be verified against the exact version's terms" and then recorded in a manifest with evidence (`docs/data-governance/license-policy.md`). `UNVERIFIED` datasets are blocked from training by the validator.

## Checklist for every candidate (exact dataset version)
1. Identify the exact version, source and download location.
2. Image license, annotation license, and any additional terms (these may differ).
3. Commercial use permitted or not.
4. Redistribution and derivative works permitted or not.
5. Whether trained model weights may be redistributed.
6. Attribution requirements.
7. Personal data and consent (names, handwriting identity, faces, addresses, document contents).
8. Whether registration, agreements or request forms apply, and who may sign them.
9. Annotation format and conversion to `strata-lines-jsonl` or `strata-pages-jsonl`; known label errors.
10. Languages and scripts actually present, and whether the labels meet NFC and label rules.
11. Existing splits; whether they fit the split policy (writer, document, text isolation).

## Candidates
| Dataset | Task relevance (from the specification) | Status | To verify beyond the checklist |
|---|---|---|---|
| IAM Handwriting Database | English handwritten lines | UNVERIFIED / not imported | Registration and terms of the exact release; writer identity and consent; handwriting is out of scope until a handwriting model exists. |
| RIMES | French handwritten documents | UNVERIFIED / not imported | Distribution terms of the exact release; language is outside the ten priority languages. |
| MJSynth / Synth90k | English synthetic word images | UNVERIFIED / not imported | Origin of the rendering text and fonts used to build it, and whether those rights carry into the images; English words only. |
| IIIT-ILST | Indic scene text | UNVERIFIED / not imported | Terms of the exact release, source image rights, scripts covered, annotation quality and format. |
| FUNSD | Form understanding (English) | UNVERIFIED / not imported | Source document rights (the underlying scanned forms), personal data, annotation license; relevant to later key-value work. |
| PubLayNet | Layout (scientific articles) | UNVERIFIED / not imported | Rights of the underlying article images and of the annotations; layout is Planned. |
| DocLayNet | Layout (varied documents) | UNVERIFIED / not imported | Per-source document rights and annotation terms; layout is Planned. |
| **Wikisource validated pages** (10 priority languages) | Real page-level end-to-end evaluation (no geometry) | **Imported for evaluation only** (ADR-0026, owner-approved 2026-12-01) | Scan licence checked per page from file metadata (PD / CC0 / CC BY / CC BY-SA 4.0 only); text CC BY-SA, attribution per page; never used for training (policy blocks it). |

## How a candidate becomes usable
Follow `import-workflow.md`: obtain the data manually under its terms, write a manifest with real evidence, set `license.verified` only after the verification is done and recorded by a named person, then run `strataocr dataset validate`.
