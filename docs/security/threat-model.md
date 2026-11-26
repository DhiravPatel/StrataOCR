# Threat model

Scope: threats from specification sections 7 and 11. Most of the runtime surface (API, worker, Studio, authentication, Docker) does not exist yet; those controls are Planned. "Implemented" means code exists in the cited file; it does not mean a security review has been done.

Assets: user documents and OCR text; model artifacts and provenance; datasets and license records; API keys; host resources.

Trust boundaries: untrusted inputs (uploads, datasets, model artifacts from other parties) vs the local trainer and CLI user.

| Threat | Control | Status |
|---|---|---|
| Malicious or malformed images/PDFs | Dataset images are opened with Pillow, verified, then loaded; failures are errors. Upload validation, MIME sniffing and PDF handling in a constrained worker | Dataset image check: Implemented (`strataocr/data/validate.py`). OCR jobs and `/ocr/preview`: decoding, PDF rasterization and inference run in supervised worker child processes, never in the API process: Implemented (`strataocr/api/worker.py`, `strataocr/api/jobs.py`; tests in `tests/integration/test_api.py`). Page images and searchable-PDF export (T-041): decoding and PDF building run in a supervised render child pool (no models loaded), never in the API process: Implemented (`strataocr/api/worker.py` render tasks, `JobManager.run_render` in `strataocr/api/jobs.py`; parent-side booby-trap test, crash and timeout tests in `tests/integration/test_api.py`) |
| Parser/model crash or hang in an OCR job, page render or PDF export (segfault, `os._exit`, runaway loop) | One spawned child per worker slot (jobs, previews, renders); child death fails only that job (`worker_crashed`) and a fresh child is started; wall-clock timeout and unacknowledged cancel => SIGKILL of the child's process group; child exits if the API process dies; core dumps disabled (`RLIMIT_CORE=0`) | Implemented (`strataocr/api/worker.py`, `strataocr/api/jobs.py`, ADR-0011 amendments T-032 and T-041). Not a sandbox: same user, no seccomp/namespaces |
| Decompression bombs | Dimension and pixel limits (side 16384, 80,000,000 pixels) checked before decode; `DecompressionBombError` handled | Dataset validation: Implemented (`strataocr/data/validate.py`). Upload path: Planned |
| Memory exhaustion / queue DoS | Bounded queue, timeouts, quotas, rate limits, cancellation | Bounded queue (503 `queue_full`), bounded render pool (`render_concurrency`; 503 `queue_full` after waiting `render_timeout_s`), per-job and per-render wall-clock timeout with kill, per-job `RLIMIT_CPU` in the worker child (POSIX), cancellation with kill fallback, upload/pixel/page limits, per-key rate limits: Implemented (`strataocr/api/jobs.py`, `strataocr/api/worker.py`, `strataocr/api/security.py`). Per-job memory limit: Not enforced (RLIMIT_AS unreliable on macOS; use container/cgroup limits). Page-image disk cache has no size cap/eviction (removed on document delete). Quotas: Planned |
| Path traversal | `safe_join` rejects absolute paths and paths escaping the root; used for manifest annotation and image paths | Implemented (`strataocr/core/io.py`, used in `strataocr/data/validate.py` and `strataocr/training/data.py`/`recognition_eval.py`). Upload storage under generated ids: Planned |
| Unsafe checkpoint deserialization | Safetensors for artifacts; SHA-256 verified before load; `torch.load(weights_only=True)` for resume state in the trainer's directory | Implemented (`strataocr/registry/checkpoint.py`, ADR-0012) |
| Tampered or inconsistent model metadata | Provenance schema validation on export and load; registry registers only verified artifacts | Implemented (`strataocr/registry/provenance.py`, `registry.py`). Not a signature scheme |
| Pretrained or external weights passed off as scratch | Validator rejects scratch records with non-random init, pretrained flag, or external source | Implemented (`strataocr/registry/provenance.py`) |
| Unlicensed or unknown-license training data | Fail-closed license policy; training and evaluation refuse failing datasets | Implemented (`strataocr/data/license_policy.py`, `validate.py`) |
| Cross-split leakage biasing results | Image-hash and text leakage checks; evaluator refuses splits used for training | Implemented (`validate.py`, `evaluation/recognition_eval.py`) |
| Partial or corrupt writes | Atomic write helper (temp, fsync, rename) | Implemented (`strataocr/core/io.py`) |
| Promotion of unverified or smoke models | Registry gates and audit table | Implemented (`strataocr/registry/registry.py`, ADR-0014) |
| Sensitive text in logs | Document text omitted from logs by default; redacted structured logs | Planned. Evaluation reports include up to 50 reference/hypothesis error samples; treat reports of non-public data as sensitive |
| Unauthorized document access, API key theft, cross-workspace leakage | API keys hashed and shown once, roles, workspace scoping on every query, audit events | Planned (no API or auth code) |
| Public network exposure | Bind to localhost by default; explicit opt-in for public binding | `strataocr serve` code in the CLI refuses non-loopback hosts without `--allow-public`, but it imports API modules that do not exist yet, so it is not functional. Treat as Planned |
| Studio XSS/CSRF, CORS misconfiguration | Safe text rendering, CSP, strict CORS, CSRF protection | Planned (ADR-0013) |
| Supply-chain compromise | Dependency pinning, vulnerability scanning, font hashes | Fonts pinned by SHA-256 (`configs/fonts/inventory.yaml`, `strataocr fonts verify`): Implemented. Dependency pinning and scanning: Planned (`pyproject.toml` uses lower bounds) |
| Malicious annotation data | Strict schema (`extra=forbid`), label validation, size and count checks | Implemented for dataset records (`strataocr/data/manifest.py`, `core/unicode.py`). User-correction export: Planned |
| Telemetry / external network use | No telemetry or network calls in current code | Believed true for current code; no automated check exists |
| Container hardening (root, privileged, Docker socket) | Non-root, multi-stage images, no privileged mode | Planned (no deployment files) |

## Known gaps
- No artifact signing; checksum and provenance can be replaced together.
- `StrataError.details` may include paths; an API layer must filter them before exposure.
- No fuzzing or security test suite exists yet (`tests/security/` is empty).
