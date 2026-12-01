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
| Unauthorized document access, API key theft, cross-workspace leakage | API keys hashed (SHA-256) and shown once; four roles; workspace scoping on every query (other-workspace ids return 404); audit events with the actor (key or user) | Implemented (`strataocr/api/storage.py`, `security.py`, `app.py`; `tests/security/test_api_security.py`, `test_sessions_csrf.py`) |
| Public network exposure | Bind to localhost by default; explicit opt-in for public binding | Implemented: `strataocr serve` refuses non-loopback hosts without `--allow-public` |
| Studio XSS/CSRF, CORS misconfiguration | React escaping (no raw HTML), strict CSP on the bundle and API; explicit CORS origins only (`*` refused, no credentialed CORS); cookie sessions are `HttpOnly`, `SameSite=Strict` and `Secure`; synchronizer CSRF token required on every cookie-authenticated write; `Sec-Fetch-Site` and `Origin` checks, including on login (login CSRF) | Implemented (ADR-0013, ADR-0021; `tests/security/test_sessions_csrf.py`) |
| Supply-chain compromise | Dependency pinning, vulnerability scanning, font hashes | Implemented: fonts pinned by SHA-256; hash-pinned `requirements.lock`, `pip-audit` and CycloneDX SBOM (`make lock audit sbom`, release gates P2–P4) |
| Malicious annotation data | Strict schema (`extra=forbid`), label validation, size and count checks | Implemented for dataset records (`strataocr/data/manifest.py`, `core/unicode.py`) and for user annotations (`strataocr/api/annotations.py`: bounded counts and sizes, 8 MB streamed body cap, finite in-page coordinates, NFC without control characters, id, language and category allow-lists, exact table tiling; content checksums verified on read; tests in `tests/unit/test_annotation_schema.py`). Exports are fail-closed (`UNVERIFIED` license) and never feed training automatically (ADR-0022) |
| Unreviewed or self-approved corrections poisoning datasets | Four-eyes approval (an author cannot approve their own revision), any edit resets approval, only approved revisions are exported (and re-checked at build time), full revision history in `PROVENANCE.json` | Implemented (ADR-0022; `tests/integration/test_annotations.py`) |
| Telemetry / external network use | No telemetry or network calls in current code | Believed true for current code; no automated check exists |
| Container hardening (root, privileged, Docker socket) | Non-root, multi-stage images, no privileged mode | Written (`deployment/docker/Dockerfile`: non-root uid 10001; compose with read-only root FS, no capabilities, resource limits); the image build has not been run yet (gate P6) |
| Password guessing, credential stuffing, session theft or fixation, user enumeration | scrypt password hashes with a length-based policy; per-user lockout after consecutive failures; per-address rate limit on failed authentication; identical responses and hashing cost for unknown, disabled and locked accounts; 256-bit session tokens stored only as hashes and issued fresh at every login and password change; idle and absolute expiry; sessions revoked on sign-out, password change or reset, role change and disable; passwords never accepted on the CLI command line; last-admin and self-demotion guards | Implemented (`strataocr/api/accounts.py`, `storage.py`, `app.py`, ADR-0021; `tests/security/test_sessions_csrf.py`). TOTP MFA with sealed seeds, single-use challenges, replay refusal and a workspace policy (ADR-0024, `tests/security/test_mfa.py`); no SSO yet; lockout state is per user, so an attacker can lock a known username for the lockout window (accepted; admins can reset) |

## Known gaps
- Development registries (`artifacts/`) are unsigned: checksum and provenance can be replaced together there. Deployment
  bundles are signed with Ed25519, and servers configured with trusted keys refuse anything else (ADR-0025). Signature
  enforcement is opt-in per deployment.
- `StrataError.details` can contain paths. The API never returns them (`test_strata_error_details_and_paths_never_exposed`).
- Fuzzing (`tests/security/test_fuzz_inputs.py`) covers:
  - mutated images in 6 formats, plus a uniformly random mutation campaign;
  - mutated PDFs through the isolated rasterizer;
  - annotation JSON, dataset and bundle manifests, MFA codes and the upload endpoint.

  It found and fixed two crashes: a Pillow `TypeError` on corrupt multi-frame TIFFs (`decode_image` and the dataset
  validator now treat any parser exception as malformed input) and non-object bundle manifests. Runs are
  deterministic in CI (300 examples per target); set `STRATAOCR_FUZZ_EXAMPLES` higher for longer local runs.
  Coverage-guided fuzzing (e.g. atheris) is not set up.
- No SSO (OIDC/SAML) and no WebAuthn; local password accounts with optional/required TOTP MFA (ADR-0024).
- The MFA server key protects seeds at rest; whoever holds both the database and the key can mint second factors.
  Keep the key out of backups (the default) and out of the data volume (prefer `STRATAOCR_SECRET_KEY`).
