# ADR-0009: SQLite metadata and filesystem artifact storage

## Status
Accepted for the registry and experiment tracker. The application metadata database (documents, jobs, users) is Planned.

## Context
Single-node v1 must work offline with no mandatory server (specification sections 8 and 11).

## Alternatives
1. PostgreSQL from day one.
2. Files only (JSON indexes).
3. SQLite for metadata plus files on disk (chosen).
4. Hosted trackers (rejected by the free-first policy).

## Decision
- `artifacts/registry.sqlite` (`strataocr/registry/registry.py`): `model_versions`, `active_models`, `registry_audit`.
- `artifacts/tracking.sqlite` (`strataocr/training/tracker.py`): `runs`, `metrics`; per-run JSONL files in the run directory.
- Planned: an application metadata database for documents, jobs, API keys and audit events, with migrations.
- Binary data (weights, images, uploads) lives on disk under generated IDs with SHA-256 checksums; SQLite stores metadata only.
- The tracker enables WAL mode (`PRAGMA journal_mode=WAL`). The registry does not currently set WAL; it uses a connection timeout of 30 seconds.
- Artifact files are written atomically (`strataocr/core/io.py`).

## Rationale
SQLite needs no service, is transactional, and is sufficient for single-node concurrency. Keeping binaries out of the database simplifies backup and checksum verification.

## Consequences
- The registry stores the artifact directory as an absolute path, so moving `artifacts/` requires re-registration.
- PostgreSQL remains optional later.
- Schema changes need a migration mechanism that does not exist yet.

## Risks
- Concurrent writers across processes can hit lock contention.
- SQLite files on network filesystems are unsafe.
- Backup and restore procedures are not yet written or tested.
