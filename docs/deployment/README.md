# Deployment and operations

> Status (2026-12-01): the local Python install, the container image (`make docker-build`, gate P6), the compose
> deployment and the offline install (`scripts/deploy_smoke.py`, gate P9) are verified on this machine with colima.

## Local (self-hosted, no container)
```bash
make install
.venv/bin/strataocr doctor
.venv/bin/strataocr models list && .venv/bin/strataocr models activate <version>   # detector + recognizer
.venv/bin/strataocr serve --host 127.0.0.1 --port 8765      # loopback only by default
```
Binding a non-loopback address requires `--allow-public`. For remote access, put a TLS reverse proxy in front.

## Model bundle (what a server gets)
```bash
make model-bundle      # = strataocr models bundle --out dist/model-bundle && strataocr models verify-bundle dist/model-bundle
```
- Contains only the **active** model versions, each verified against its provenance checksum, plus a fresh
  `registry.sqlite` that lists only them. Artifact paths are relative, so the bundle can be copied anywhere.
- `BUNDLE_MANIFEST.json` holds the SHA-256 of every model file and the expected registry content (versions, status,
  checksums, active flags). `strataocr models verify-bundle <dir>` rejects missing, changed or extra files and
  registry edits, such as an unaudited promotion.
- When the directory is not writable, the registry opens it read-only. Servers never write to it: evaluation,
  promotion and activation happen on the build machine, and a new bundle is shipped.

## Signed bundles (ADR-0025, recommended for production)
```bash
.venv/bin/strataocr models keygen --out ~/.config/strataocr/keys          # once; keep the private key off servers
make model-bundle && .venv/bin/strataocr models sign-bundle dist/model-bundle --key ~/.config/strataocr/keys/signing-<id>.pem
.venv/bin/strataocr models verify-bundle dist/model-bundle --trusted-keys <dir with <id>.pub>
```
Set `STRATAOCR_SIGNING_PASSPHRASE` before `keygen` to encrypt the private key. On servers, put the `.pub` files in a
directory and set `STRATAOCR_TRUSTED_KEYS` (compose: `STRATAOCR_TRUSTED_KEYS_DIR`). The server then refuses to start
unless the bundle is signed by a trusted key and verifies, and `/health/ready` reports `bundle_signed_by`. For offline
installs, build with `scripts/offline_bundle.py --sign-key <pem>` and run `STRATAOCR_TRUSTED_KEYS=<dir> sh install.sh`.

## Docker / compose
```bash
make docker-build                              # hash-locked, digest-pinned image + smoke test (gate P6)
make model-bundle
export STRATAOCR_SECRET_KEY=$(.venv/bin/strataocr admin secret-keygen | cut -d= -f2)   # keep it in a secret store
docker compose -f deployment/compose/docker-compose.yml up -d --wait
docker compose -f deployment/compose/docker-compose.yml exec strataocr \
  strataocr admin create-key --workspace main --role admin --name ops --data-dir /data
```
- The image is multi-stage and runs as non-root (uid 10001). It has a healthcheck on `/api/v1/health/live`. Base image
  and Python packages are pinned (T-057).
- Compose:
  - publishes the port on `127.0.0.1` only;
  - mounts the model bundle **read-only** (`STRATAOCR_BUNDLE`, default `dist/model-bundle`);
  - sets a read-only root filesystem and `no-new-privileges`, drops all capabilities and applies CPU/memory limits;
  - does not mount the Docker socket;
  - refuses to start without `STRATAOCR_SECRET_KEY`, so the MFA key never lives on the data volume.
- Volumes: `/data` (metadata DB, uploads, results; back it up) and `/artifacts` (the model bundle, read-only).

## Offline installation (Linux host without network)
On a connected machine with a **clean, committed** tree:
```bash
make offline-bundle PLATFORM=linux-x86_64      # or linux-aarch64 -> dist/strataocr-offline-<platform>/
```
The bundle holds:
- `wheelhouse/`: every wheel of `deployment/docker/requirements-docker.lock`, downloaded with `--require-hashes`;
- the lock itself;
- the source tree, the SHA-pinned fonts, a model bundle and a smoke sample;
- `install.sh`, `SHA256SUMS` and `OFFLINE_MANIFEST.json`.

Copy the directory to the target (Python 3.13 with `venv` required), then:
```bash
sh install.sh /opt/strataocr      # verifies SHA256SUMS, installs with --no-index --require-hashes, verifies the models
/opt/strataocr/venv/bin/strataocr --artifacts /opt/strataocr/artifacts serve --data-dir /opt/strataocr/data
```
No network access is used during installation or at inference time. `scripts/deploy_smoke.py` checks exactly this
inside the pinned base image with `--network none`, then OCRs the bundled sample page (gate P9).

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
