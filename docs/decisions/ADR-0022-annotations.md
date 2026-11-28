# ADR-0022: Human annotations: revisions, review, and fail-closed export

## Status
Accepted. Implemented in:
- `strataocr/api/annotations.py`
- `strataocr/api/storage.py` (migration 3)
- `strataocr/api/app.py` (`/annotations*`)
- Studio: the Annotation screen

Tests are in `tests/unit/test_annotation_schema.py` and `tests/integration/test_annotations.py`.

## Context
The specification lists `Annotation` as a storage entity, and Studio has an Annotation screen covering geometry, text, reading order, table cells and history (§8, §10). It also names "malicious annotation data" as a threat (§11).

The working agreement (CLAUDE.md) adds three rules:
- data fails closed;
- language claims need real held-out data;
- user corrections must **never** enter training automatically (task T-035).

Until now, corrections in the OCR Workspace stayed in the browser tab.

## Decision
1. **One annotation per document page.** It is seeded from the latest succeeded OCR result (`prefill=result`) or starts empty.
   - Content is a strict, versioned JSON schema (`PageAnnotation` v1): word, line and block regions with polygons in original-page pixels (ADR-0006), text, language, category, group, reading order and an `ignore` flag. Tables are grids of cells that point to block regions.
   - The content is treated as untrusted input:
     - `extra=forbid`, bounded counts and sizes, and an 8 MB body read through a capped stream;
     - finite in-page coordinates;
     - NFC text without control characters (ADR-0004);
     - known languages and categories, and id patterns;
     - table cells that tile their grid exactly.
2. **Append-only history.** Every save is a new revision.
   - Content is stored on disk under generated ids, with its SHA-256 recorded and verified on every read; tampering returns `integrity_check_failed`.
   - Each revision records author, time, comment, and change **counts** (never text).
   - Saves use optimistic concurrency (`base_revision`, otherwise 409). An identical save creates no revision.
   - Revert writes the old content as a new revision.
3. **Review workflow.** The states are draft → submitted → approved or rejected; a rejection must carry a comment.
   - Any edit returns the annotation to draft and clears the review.
   - Permissions:
     - `annotations:read`: all roles;
     - `annotations:write`: reviewer, operator, admin;
     - `annotations:review`: reviewer, admin;
     - `annotations:export`: admin.
   - **Four-eyes rule:** nobody can approve a revision they authored.
4. **Export is explicit and fails closed.** An admin exports **approved** annotations, at most 2,000 pages per export, into one chosen split.
   - A background worker renders each page through the isolated render pool and checks that the page size matches the annotation.
   - It then writes a `strata-pages-jsonl` v1 dataset:
     - table cells are written as `table_cell` regions with the generator's `t<k>-r<r>-c<c>-rs<rs>-cs<cs>` groups, so the table tooling reads them unchanged;
     - `PROVENANCE.json` holds every annotation's full revision history, author, approver and source OCR job;
     - the archive is a deterministic `tar.gz` with a SHA-256.
   - The manifest says `origin: user_provided`, license `UNVERIFIED` and consent `unknown`. `strataocr dataset validate` therefore **rejects it for every purpose** until a human records the license and consent evidence.
   - The export runs the validator itself and stores `structure_ok` (every non-license check passed) and `license_blocked`.
   - Original filenames are not exported.
5. **Deletion wins.** Deleting a document deletes its annotations and every export that contains it, archives included. An export that is still being built is discarded.
6. **Audit.** Every action is audited: `annotation.create | update | revert | submit | approve | reject | export | export_download | export_delete`.

## Alternatives considered
- **Store content in SQLite.** That is simpler, but it bloats the WAL with multi-megabyte JSON on every save. Files under generated ids with recorded checksums follow ADR-0009.
- **Auto-ingest approved annotations into a training set.** Rejected: it violates the no-automatic-training rule and the fail-closed license policy. Rights to customer documents cannot be inferred.
- **CRDT or real-time collaborative editing.** Out of scope. Optimistic concurrency with an explicit 409 is enough for review-style work.

## Consequences
- The data path from real documents to a licensed dataset now exists. It ends in a human license and consent decision, which is the prerequisite for real held-out evaluation (T-016, gates M5/P8). No language support is claimed from it.
- Editing table structure (spans) in Studio is not implemented yet; tables are read-only in the editor.
- Exports run one at a time. Large exports are bounded and refused with 413 above the page limit.
