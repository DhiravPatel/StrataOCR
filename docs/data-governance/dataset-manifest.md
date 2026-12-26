# Dataset manifest reference

Source of truth: `strataocr/data/manifest.py` (pydantic models with `extra="forbid"`; unknown keys are errors). Manifest files are YAML. Current `manifest_version`: 1.

## Top-level fields
| Field | Type | Notes |
|---|---|---|
| `manifest_version` | int | Must be 1. |
| `dataset` | object | `id` (regex `^[a-z0-9][a-z0-9._-]{2,79}$`), `name`, `version` (`MAJOR.MINOR.PATCH`), `description`, `maintainer`, optional `collection_date`. |
| `origin` | object | `type` (`synthetic`, `public`, `internal`, `user_provided`), `source_description` (min 3 chars), optional `source_url`, `generator`, `generator_config_sha256`. |
| `license` | object | See below. |
| `privacy` | object | `contains_personal_data` (bool or null = unknown), `consent_status` (`not_applicable`, `obtained`, `unknown`), `notes`. |
| `tasks` | list | One or more of `recognition`, `detection`, `handwriting`, `layout`, `table`, `classification`, `key_value`. |
| `languages` | list | Codes from `LANGUAGE_SCRIPTS`: en, hi, mr, gu, bn, ta, te, kn, ml, pa. |
| `scripts` | list | From `SUPPORTED_SCRIPTS`: Latin, Devanagari, Gujarati, Bengali, Tamil, Telugu, Kannada, Malayalam, Gurmukhi. Each language's script must be listed. |
| `annotation` | object | `format` (`strata-lines-jsonl` or `strata-pages-jsonl`), `version` (default 1). |
| `split_policy` | object | `description`; `isolate_by` list of `image`, `text`, `font`, `writer`, `template`, `source_document` (default `[image]`). |
| `root` | string | Data root relative to the manifest file (default `.`). |
| `splits` | map | Keys `train`, `validation`, `test` (at least one). Each: `annotations` (path under root), `sha256` (64 hex), `count`. |
| `scoring` | object | Optional. `drop_drawn_rules` (bool): page-level evaluation leaves out words made only of three or more rule characters (ADR-0049). Without the field a dataset is scored as before. |
| `notes`, `known_limitations` | text / list | Optional. |

### `license`
`spdx`, `license_url`, `evidence`, `verified` (default false), `verified_by`, `verified_on`, `commercial_use`, `redistribution`, `derivatives`, `model_weights_redistribution` (each `allowed`, `prohibited` or `unknown`; default `unknown`), `attribution_required`, `attribution_text`, `components` (licenses of embedded fonts or text for synthetic data). Rules: see `license-policy.md`.

## Record formats
Annotation files are JSONL (one JSON object per line, UTF-8). Records are strict (unknown keys rejected). `image` paths are relative to `root`, may not be absolute and may not escape `root`.

### `strata-lines-jsonl` v1 (`LineRecord`)
| Field | Notes |
|---|---|
| `id` | Non-empty; unique across all splits. |
| `image` | Relative path. |
| `sha256` | 64 hex chars of the image file. |
| `text` | Transcription; must be NFC and pass label validation. |
| `language` | Code that is declared in the manifest. |
| `width`, `height` | Positive ints; must equal the actual image size. |
| `meta` | Free object; keys named in `split_policy.isolate_by` (for example `font`, `writer`) are checked for cross-split leakage. |

### `strata-pages-jsonl` v1 (`PageRecord`)
`id`, `image`, `sha256`, `width`, `height`, `meta` as above, plus `regions`: list of `Region`:
- `polygon`: at least 3 `[x, y]` points in page pixel coordinates (must lie within the page; area at least 1).
- `level`: `word`, `line` or `block` (default `line`).
- `text`: optional transcription (validated like line labels).
- `language`: optional.
- `ignore`: bool, default false.

Page-record support exists in the schema and validator. No trainer or generator consumes page records yet.

### `strata-pagetext-jsonl` v1 (`PageTextRecord`)
`id`, `image`, `sha256`, `width`, `height`, `language`, `meta` as above, plus `lines` (the transcription in reading order) and
optional `ignore`: a list of regions with `box` (`[left, top, right, bottom]` in image pixels, inside the page), `kind` (short
lower-case name) and `reason`. Words read in such a region are not scored (ADR-0049). The format has no positions of text; only
page-level evaluation and the training builders of ADR-0042 use it.

## What the validator checks
Schema; license decision for the chosen purpose; annotation file and image SHA-256; readable images within limits (side 4 to 16384 px, at most 80,000,000 pixels); declared dimensions; NFC and character rules for text (ADR-0004); script and language consistency; duplicate ids; image-hash and text leakage across splits; leakage on other `isolate_by` keys; per-split record counts; empty splits. Details: ADR-0007.

## Related command
`strataocr dataset validate <manifest> [--purpose training-commercial|training-research|evaluation] [--skip-images]`; `strataocr dataset card <manifest>` writes a dataset card.
