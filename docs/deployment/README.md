# Deployment and operations

> Status: the local Python install is verified on this machine. Docker files exist but the image build
> has **not** been verified, because the Docker daemon was not running during development (see IMPLEMENTATION_STATUS.md).

## Local (self-hosted, no container)
```bash
make install
.venv/bin/strataocr doctor
.venv/bin/strataocr models list && .venv/bin/strataocr models activate <version>   # detector + recognizer
.venv/bin/strataocr serve --host 127.0.0.1 --port 8765      # loopback only by default
```
Binding a non-loopback address requires `--allow-public`. For remote access, put a TLS reverse proxy in front.

## Docker
```bash
docker build -f deployment/docker/Dockerfile -t strataocr:local .
docker compose -f deployment/compose/docker-compose.yml up -d
```
- The image is multi-stage, uses CPU PyTorch wheels, runs as non-root (uid 10001), and has a healthcheck on `/api/v1/health/live`.
- Compose publishes the port on `127.0.0.1` only. It sets a read-only root filesystem, `no-new-privileges`, drops all
  capabilities, applies CPU/memory limits, and does not mount the Docker socket.
- Volumes: `/data` (API metadata DB, uploads, results) and `/artifacts` (models, registry).

## Offline installation
1. On a connected machine: `pip download -d wheelhouse -e ".[dev]"` and `python scripts/fetch_fonts.py`.
   Copy the repository, `wheelhouse/`, `assets/fonts/` and `artifacts/models/` to the target.
2. On the offline host: `python3.13 -m venv .venv && .venv/bin/pip install --no-index --find-links wheelhouse -e .`
3. `strataocr doctor`. Fonts are verified against SHA-256 pins. Inference makes no network calls.

## Backup and restore
```bash
.venv/bin/strataocr backup --data-dir var -o backups/strata-$(date +%F).tar.gz
.venv/bin/strataocr restore backups/strata-2026-11-25.tar.gz /srv/strataocr-restored   # target must be empty
```
- SQLite databases are snapshotted with the online backup API, so this is safe while the service runs.
- Every member is checksummed in `BACKUP_MANIFEST.json`. Restore refuses tampered archives, path traversal and
  non-empty targets. Experiment run directories are excluded. Back them up separately if needed.
- Tested by `tests/integration/test_backup_restore.py`.

## Upgrades
Back up first. Model artifacts are immutable and versioned. Registry promotion and rollback are CLI-only
(`strataocr models promote|rollback`) and are audited.

## Retention
Configured with `STRATAOCR_RETENTION_DAYS` (see `docs/api/README.md`). Deleting a document removes its file and results.
