# Production operations runbook

> **Status:** the machinery for running StrataOCR in production exists and is tested. **The current models are not
> production-ready.** `strataocr release check` lists the blocking gates (real-data evaluation, stable promotion,
> clean training commit, verified container build). Do not deploy smoke models for business-critical OCR.

## 1. Release process (gated, nothing automatic)
0. Build a release candidate reproducibly: `make release-rc`, which is `strataocr release build-rc --plan
   configs/release/rc1.yaml` (ADR-0019). Training, evaluation and ONNX export run in a clean worktree of HEAD;
   the report is `artifacts/rc/<name>-<commit>/report.md`.
1. Train from a **clean commit** (`git status` empty). Provenance records `git_commit`, and `-dirty` blocks stable.
2. Evaluate on a **held-out, non-synthetic, license-verified** test split:
   `strataocr evaluate --model <ver> --manifest <real manifest> --split test`.
3. Compare with the current version: `strataocr models compare <current> <ver>` (ADR-0023). It only compares splits with
   identical annotations and flags differences that are within sampling noise. A "better" inside the noise band
   is not evidence of improvement. For speed claims use `strataocr models latency-ab <current> <ver> --manifest <m>` on a
   quiet host. Its result says `unreliable` when the host is overloaded.
4. `strataocr models card <ver>`, then `strataocr models promote <ver> --to candidate`.
5. Run the full gate check: `strataocr release check --run-tests -o benchmarks/reports/release-gates.json`.
   It exits 0 only when every required gate passes.
6. `strataocr models promote <ver> --to stable --yes`. This is audited, and the previous stable version is archived.
7. Rollback: `strataocr models rollback <family> --yes`.

**After a candidate's models are active** (ADR-0028 amendment), `.venv/bin/python scripts/after_rc.py --look` says what is done and
what is open; it changes nothing. Without `--look` it does the open steps in order: activate the word counts, fit the calibration on
validation, time the recognizer and every profile on a quiet host. Rerun it at any time; exit code 75 means "not now" (on battery,
GPU in use, or not quiet). It never activates a model and stops before the test split. A running server uses
new word counts from its next job, so until the calibration is fitted `calibrated_confidence` is `null`.

Gate list and rationale: `strataocr/release/gates.py` and spec §12.

## 2. Deployment
- Container: `make docker-build` runs `scripts/docker_build.py`, which records `benchmarks/reports/docker-build.json`
  and refuses an image that runs as root. Compose: `deployment/compose/docker-compose.yml` (loopback port,
  read-only root filesystem, no capabilities, CPU and memory limits).
- Without a container: `strataocr serve --host 127.0.0.1`. Put a TLS reverse proxy in front for remote access.
  Binding a non-loopback address requires `--allow-public`.
- Offline: see `docs/deployment/README.md`. No network is needed at inference time. Telemetry is off.
- First admin (ADR-0021):
  ```bash
  strataocr admin create-user --workspace <ws> --username <name> --role admin
  ```
  Enter the password at the prompt, or pass `--password-stdin` / `--generate-password`. People then sign in to
  Studio with a password, while integrations keep using API keys (`strataocr admin create-key`).
- Serve Studio and the API from **one origin**: the proxy forwards `/api/` to the API and serves Studio's `dist/`
  for everything else. Session cookies are `Secure`, so this needs TLS (or http://localhost).
- If the proxy rewrites `Host`, list the public origin in `STRATAOCR_TRUSTED_ORIGINS`; otherwise
  cookie-authenticated writes get 403 `csrf_failed`.

## 3. Configuration (environment, `STRATAOCR_*`)
The full table is in `docs/api/README.md`. Production-relevant settings:

| Variable | Default | Notes |
|---|---|---|
| `WORKERS` | 1 | OCR child processes. Each holds its own copy of the models (≈ 1.5–2 GB RSS measured for the full stack). |
| `MAX_QUEUE` | 16 | Requests beyond this get 503 `queue_full`. |
| `JOB_TIMEOUT_S` | 300 | Hard wall-clock limit. On expiry the child is SIGKILLed and restarted. |
| `RENDER_CONCURRENCY` / `RENDER_TIMEOUT_S` | 2 / 120 | Page images and PDF export, rendered in child processes. |
| `RATE_LIMIT_PER_MINUTE` | 120 | Per API key, in memory, per process. |
| `RETENTION_DAYS` | 0 (keep) | Purged at startup and every `MAINTENANCE_INTERVAL_S` (3600). |
| `PAGE_CACHE_MAX_BYTES` | 2 GB | Rendered-page cache. Oldest files are evicted first; 0 disables the cache. |
| `DEVICE` | auto | `cpu` in containers. MPS and CUDA are detected and recorded. |

Optional models (layout, classifier, table) are used only when one is active in the registry. With an active `strataocr-table-split` model, tables are read by the **hybrid** reader: rule-based for full ruling grids, the learned model otherwise (ADR-0020). To disable it, run `strataocr models deactivate strataocr-table-split --yes` (audited; the version stays registered and can be re-activated). Each table records the reader it used in `structure_version`.

Memory is **not** capped by the application. Use the container or cgroup limit (compose sets 6 GB).

## 4. Monitoring
- `GET /api/v1/health/live` (process up) and `GET /api/v1/health/ready` (models resolvable; 503 otherwise).
- `GET /api/v1/metrics` (admin, Prometheus text): request counts and latency histograms by route template,
  queue depth and capacity, jobs by status, worker liveness and restarts. It contains no document content or
  workspace data.
- `GET /api/v1/system` (admin): backend, CPU/RAM, worker processes.
- Logs: JSON lines on stderr with request id, route, status and duration. Document text, keys and full filenames
  are never logged.
- Alert on rising `strataocr_worker_restarts` (crashes or timeouts), on `strataocr_queue_depth` near capacity,
  and on a high 5xx rate.

## 5. Capacity planning (measured, not promised)
`make benchmark` writes `benchmarks/reports/benchmark-*.json`: pages/s, p50/p95/p99 latency, per-stage latency,
peak RSS and model sizes, with hardware, OS and runtime versions. Benchmark on your own hardware and documents.
The repository reports come from an Apple M4 laptop and synthetic pages.

## 6. Backup and restore
- `strataocr backup --data-dir <data> -o <file>` makes consistent SQLite snapshots plus checksummed files.
- `strataocr restore <file> <empty dir>` verifies every checksum and refuses traversal or a non-empty target.
- Schedule daily backups and test a restore at least monthly (`tests/integration/test_backup_restore.py` shows
  the procedure).
- Backups contain password hashes and API-key hashes, so store and transfer them as sensitive data. Browser
  sessions are never archived: after a restore, everyone signs in again.
- **MFA server key (ADR-0024).** TOTP seeds in the backup are encrypted. `<data_dir>/keys/` is deliberately **not**
  in backups, so keep the key separately: set `STRATAOCR_SECRET_KEY` from your secret store
  (`strataocr admin secret-keygen` prints one), or copy `keys/secret.key` to a separate safe location. If a restore
  comes without the key, enrolled users get 503 `mfa_unavailable`. Then reset their MFA (`strataocr admin reset-mfa
  --username <u>`), and they enroll again.
- To require MFA: `strataocr admin mfa-policy --workspace <ws> --set admin` (or `all`), or use Studio → Users.

## 7. Supply chain
- `requirements.lock` is hash-pinned (`make lock`), `make audit` runs pip-audit, and `make sbom` writes a
  CycloneDX SBOM. Release gate P2 requires a clean audit less than 30 days old.
- **Container (T-057):**
  - The base image is pinned by digest (`ARG BASE_IMAGE` in `deployment/docker/Dockerfile`).
  - Every Python package, including the build backend, is installed with `pip --require-hashes` from
    `deployment/docker/requirements-docker.lock`. The project itself is installed with `--no-deps --no-build-isolation`,
    so nothing unpinned is fetched. Regenerate the lock with `make lock-docker` (uv; CPU-only torch from the PyTorch
    index; identical resolution for x86_64 and aarch64). `make audit` also audits that lock.
  - `torch 2.15.0+cpu` cannot be audited by pip-audit, because PyPI does not list `+cpu` builds. It is the same upstream
    release as `torch 2.15.0` in the main lock.
  - `make docker-build` builds and smoke-tests the image: non-root, read-only rootfs, `/health/live`, CPU torch, no
    build tools. It records the Dockerfile and lock SHA-256. Gate P6 fails when either file changed after the last
    verified build.
- Fonts are pinned by SHA-256 (`configs/fonts/inventory.yaml`). Model artifacts are safetensors, with SHA-256
  checked against provenance on every load.
- Optional ONNX export (`strataocr models export-onnx <ver>`) is written only alongside a parity report.
  Exports that fail parity are flagged and must not be deployed.

## 8. Incident response
1. Check `/metrics` and the logs, filtering by `request_id` from the client's `X-Request-ID`.
2. Worker crash loops: the job error is `worker_crashed`. Isolate the input document; parsing or decoding bugs stay
   contained in the child process.
3. Suspected key leak: `DELETE /api/v1/admin/keys/{id}` (revocation is immediate), then review `GET /api/v1/audit`.
4. Suspected account compromise:
   - Run `strataocr admin set-user --username <u> --disable` (or `PATCH /admin/users/{id}` with `{"disabled": true}`).
     This signs every session of that user out immediately.
   - Then `strataocr admin reset-password --username <u> --generate-password`.
   - Review `GET /api/v1/audit?actor=<user id>` and `?action=auth`.

   Repeated `auth.login_failed` events with `"locked": true` mean someone is guessing passwords.
5. Bad model release: `strataocr models rollback <family> --yes`. Worker processes check the registry's active
   versions before each job and reload automatically. No restart is needed.
