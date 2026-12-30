# StrataOCR REST API (v1) and Python SDK

Status: implemented in `strataocr/api/` (FastAPI) and `strataocr/sdk/` (httpx). Tested by
`tests/integration/test_api.py`, `tests/integration/test_sdk.py` and `tests/security/test_api_security.py`.
Design decisions: ADR-0009 (SQLite + files), ADR-0010 (versioning, envelope), ADR-0011 (limits, workers).

## Running

```bash
strataocr admin create-key --workspace default --role admin --name me --data-dir var   # prints the key ONCE
strataocr --artifacts artifacts serve --host 127.0.0.1 --port 8765 --data-dir var
```

`serve` binds loopback by default and refuses a non-loopback address without `--allow-public`.
There is no telemetry and no outbound network access. Interactive docs (Swagger/ReDoc) are disabled;
the OpenAPI schema is at `GET /api/v1/openapi.json` (unauthenticated, contains no data).

### Configuration (`STRATAOCR_*` environment variables)

| Variable | Default | Meaning |
|---|---|---|
| `STRATAOCR_DATA_DIR` | `var` (CLI `--data-dir` wins) | uploads, results, `metadata.sqlite`, page-image cache (`cache/pages/`) |
| `STRATAOCR_ARTIFACTS` | `artifacts` (CLI `--artifacts` wins) | model registry + experiment tracking |
| `STRATAOCR_DEVICE` | `auto` | `auto`, `cpu`, `mps`, `cuda` |
| `STRATAOCR_MAX_UPLOAD_BYTES` | 52428800 (50 MB) | document upload limit |
| `STRATAOCR_MAX_PIXELS` / `STRATAOCR_MAX_SIDE` | 40,000,000 / 12,000 | decoded image limits |
| `STRATAOCR_MAX_PDF_PAGES` / `STRATAOCR_PDF_DPI` | 50 / 200 | pages per document (PDF pages and multi-page TIFF frames) / PDF rasterization DPI |
| `STRATAOCR_PDF_TIMEOUT_S` / `STRATAOCR_PDF_TEXT_TIMEOUT_S` | 120 / 20 | time to render a PDF / extra time to read its stored text (`pdf_text_layer`); 0 for the second turns that off |
| `STRATAOCR_MAX_TOTAL_PIXELS` | 200000000 | decoded pixels across all frames of a multi-page TIFF (checked from headers before decoding) |
| `STRATAOCR_PREVIEW_MAX_BYTES` / `STRATAOCR_PREVIEW_TIMEOUT_S` | 10 MB / 60 | `/ocr/preview` limits |
| `STRATAOCR_MAX_QUEUE` | 16 | bounded job queue; full queue => 503 `queue_full` |
| `STRATAOCR_MAX_JOB_ATTEMPTS` | 3 | runs per job including retries (`POST /ocr/jobs/{id}/retry`), 1-20 |
| `STRATAOCR_WORKERS` | 1 | OCR worker processes (one supervised child process each) |
| `STRATAOCR_JOB_TIMEOUT_S` | 300 | per-job wall-clock limit; the worker child is killed => job `failed` / `timeout` |
| `STRATAOCR_RENDER_CONCURRENCY` | 2 | render child processes for page images and `format=pdf` export (started on first use); a request waits up to `STRATAOCR_RENDER_TIMEOUT_S` for a free one, then 503 `queue_full` |
| `STRATAOCR_RENDER_TIMEOUT_S` | 120 | per-render wall-clock limit; the render child is killed => 504 `timeout` |
| `STRATAOCR_CANCEL_GRACE_S` | 2 | after a cancel request, seconds before an unresponsive worker child is killed |
| `STRATAOCR_RATE_LIMIT_PER_MINUTE` | 120 | per API key token bucket => 429 `rate_limited` |
| `STRATAOCR_CORS_ORIGINS` | empty (no CORS) | comma-separated explicit origins; `*` is refused |
| `STRATAOCR_RETENTION_DAYS` | 0 (keep) | documents older than N days are deleted at startup |
| `STRATAOCR_DATASETS_ROOT` | `datasets` | root scanned by `GET /datasets` |
| `STRATAOCR_SESSION_IDLE_MINUTES` / `STRATAOCR_SESSION_MAX_HOURS` | 30 / 12 | browser session idle and absolute lifetime |
| `STRATAOCR_COOKIE_SECURE` | 1 | `Secure` session cookie; set 0 only for plain-HTTP development on a non-loopback name |
| `STRATAOCR_LOGIN_MAX_FAILURES` / `STRATAOCR_LOGIN_LOCKOUT_MINUTES` | 5 / 15 | per-user lockout after consecutive wrong passwords |
| `STRATAOCR_TRUSTED_ORIGINS` | empty | extra `scheme://host[:port]` origins allowed for cookie-authenticated writes (e.g. the TLS proxy name if it rewrites `Host`) |

## Authentication and roles

API keys look like `sk_strata_<43 url-safe chars>`. They are shown once at creation (CLI
`strataocr admin create-key` or `POST /admin/keys`); only the SHA-256 hash and a 16-character prefix are
stored. Send the key as `Authorization: Bearer <key>` or `X-API-Key: <key>`. Revoked keys get 401.
Repeated failed authentication from one client address is rate limited too.

### Users and browser sessions (Studio)

People sign in to Studio with a **username and password** (`POST /auth/login`). The server sets a session cookie
`strataocr_session`, which is `HttpOnly`, `SameSite=Strict`, `Secure` and scoped to `Path=/api/v1`, and returns a
**CSRF token** for the page:
- Only the SHA-256 of the session token is stored.
- Sessions end after 30 idle minutes or 12 hours, whichever comes first.
- Sign-out, a password change, an admin password reset, a role change or disabling the user revokes the user's
  sessions immediately.

**CSRF:** every cookie-authenticated request other than GET/HEAD/OPTIONS must send `X-CSRF-Token: <token>`.
Requests from another site are refused with 403 `csrf_failed`, based on `Sec-Fetch-Site` or an `Origin` that is
not the API's own host, a CORS origin or a trusted origin. Login itself also refuses cross-site requests.
Requests that carry an API key header are not cookie-authenticated, so they need no CSRF token. If both a key
header and a cookie are present, the key wins.

**Passwords** are stored as scrypt hashes (N=2^14, r=8, p=1, random salt):
- The policy is length-based: 12–256 characters, NFKC-normalized, not the username, not trivially repetitive.
- After `LOGIN_MAX_FAILURES` consecutive wrong passwords, the account is locked for `LOGIN_LOCKOUT_MINUTES`.
- Unknown users, wrong passwords, disabled and locked accounts all get the same 401
  `invalid username or password`, with the same hashing cost, so usernames cannot be enumerated.
- Failed logins are also rate limited per client address.
- Users are created by an admin (`POST /admin/users`, or `strataocr admin create-user`). Leave the password out and
  the server generates a one-time password, returned once.
- Passwords are never accepted on the CLI command line; use the prompt, `--password-stdin` or
  `--generate-password`.

**Multi-factor authentication** (TOTP, RFC 6238; ADR-0024):
- When a user has MFA, or the workspace policy (`none` / `admin` / `all`) requires it for their role, a correct
  password does **not** start a session. `/auth/login` answers `{"mfa_required": true, "next": "mfa_verify" |
  "mfa_enroll", "challenge", "expires_at"}` with no cookie. The challenge is single use, valid for
  `MFA_CHALLENGE_TTL_S` (300 s) and `MFA_MAX_ATTEMPTS` (5) tries.
- `mfa_verify`: send the challenge plus a 6-digit authenticator code or an unused recovery code to `/auth/mfa/verify`.
  A code is accepted once (replays are refused). Wrong codes count toward the account lockout.
- `mfa_enroll`: `/auth/mfa/enroll/start` with the challenge returns the seed once (`secret`, `otpauth_uri`), and
  `/auth/mfa/enroll/confirm` with a code returns the session plus ten recovery codes, shown once.
- Seeds are encrypted with AES-256-GCM under the server key (`STRATAOCR_SECRET_KEY`, or `<data_dir>/keys/secret.key`).
  If the key is lost or replaced, MFA sign-in fails closed with 503 `mfa_unavailable` until an admin resets that user's MFA.
- API keys are not subject to MFA.

**Guards:**
- An admin cannot change their own role or disable themselves.
- No change may remove a workspace's last active admin; admin users and admin API keys both count, otherwise
  409 `conflict`.

Health endpoints are unauthenticated; every other endpoint needs a key or a session. Each key belongs to one
workspace and every data query is scoped to that workspace. Resources of another workspace return
**404** (not 403), so their existence is not revealed.

| Permission | readonly | reviewer | operator | admin |
|---|:-:|:-:|:-:|:-:|
| read capabilities, models, documents, jobs, results | yes | yes | yes | yes |
| export results | | yes | yes | yes |
| upload/delete documents, create/cancel jobs, preview | | | yes | yes |
| API keys, users, audit log, model provenance, experiments, datasets, system | | | | yes |

## Envelope

Every JSON response (except file exports):

```json
{"data": {...}, "meta": {"request_id": "…", "api_version": "v1"}, "error": null}
{"data": null, "meta": {"request_id": "…", "api_version": "v1"}, "error": {"code": "not_found", "message": "document not found"}}
```

List endpoints add `meta.pagination` (`limit`, `offset`, `total`). The request id is taken from a client
`X-Request-ID` header if it matches `^[A-Za-z0-9-]{1,64}$`, otherwise generated; it is echoed in the
`X-Request-ID` response header and stored on jobs (it becomes `OCRResult.request_id`).

Error messages never contain stack traces or server filesystem paths; `StrataError.details` is never
returned. Unexpected errors return 500 `internal_error` / `internal server error` and are logged
server-side with the request id.

Responses carry `X-Content-Type-Options: nosniff`, `Content-Security-Policy: default-src 'none'; frame-ancestors 'none'`,
`Referrer-Policy: no-referrer`, `X-Frame-Options: DENY`, `Cache-Control: no-store`.

### Error codes

| HTTP | code | when |
|---|---|---|
| 400 | `input_rejected` | content is not a supported image/PDF (sniffed from bytes), empty file, malformed multipart |
| 401 | `unauthorized` | missing, invalid or revoked key |
| 403 | `forbidden` | role lacks permission; wrong current password on `/auth/password`; changing your own role |
| 403 | `csrf_failed` | cookie-authenticated write without a valid `X-CSRF-Token`, or from another site/origin |
| 404 | `not_found` | unknown id, other workspace, deleted document, unknown route |
| 405 | `method_not_allowed` | |
| 409 | `conflict` | `Idempotency-Key` reused with a different body; cancelling a finished job |
| 409 | `result_not_ready` | result/export requested before a job succeeded |
| 413 | `limit_exceeded` | upload larger than the limit (enforced while the body streams) |
| 422 | `validation_failed` | invalid parameters/body, unsupported export format |
| 429 | `rate_limited` | per-key limit; `Retry-After` header set |
| 503 | `model_unavailable` | no active detector/recognizer (readiness, preview) |
| 503 | `queue_full` | job queue or preview slot full; retry later |
| 503 | `not_ready` | workers not running (readiness) |
| 504 | `timeout` | preview exceeded its time limit (the preview worker child is killed) |
| 500 | `worker_crashed` | the preview worker child died (signal, abnormal exit); a fresh child is started |
| 500 | `internal_error` | unexpected server error |

Job-level failures are reported in the job's `error` field: `model_unavailable`, `input_rejected`,
`limit_exceeded`, `timeout` (wall-clock or CPU limit), `cancelled`, `interrupted` (server restarted/shut
down), `worker_crashed` (the worker child process died while processing the job), `internal_error`.

## Endpoints (prefix `/api/v1`)

| Method | Path | Permission | Notes |
|---|---|---|---|
| GET | `/health/live` | none | process is up |
| GET | `/health/ready` | none | 200 when active detector + recognizer resolve and workers run, else 503 |
| GET | `/capabilities` | any key | export formats, input types, limits, languages, each with `status` (`supported` only when the owner's quality target in `configs/release/quality-targets.yaml` is met on real held-out data; otherwise `experimental`), `maturity` (`alpha` when the served detector+recognizer have a comparable real held-out test report, spec §24) and the `real_test` numbers behind it, backend, features |
| GET | `/system` | admin | CPU/RAM/disk free, compute backend, queue state |
| GET | `/models` | any key | families with active version/status |
| GET | `/models/{family}/versions` | any key | registered versions (no filesystem paths) |
| GET | `/models/{family}/versions/{version}` | admin | provenance (absolute paths redacted) |
| GET | `/models/{family}/versions/{version}/evaluations` | readonly+ | held-out evaluation report summaries of a version: dataset identity (incl. split annotations SHA-256), split, samples, headline metrics. Error samples are never returned |
| GET | `/models/{family}/compare?a=&b=` | readonly+ | B against A on every split both were evaluated on with identical annotations: per-metric Δ with direction, an approximate 95% noise band, `better`/`worse`/`equal`/`within_noise`, the primary verdict (the RC rule), a breakdown, `comparable=false` with reasons when methodology or sample counts differ (ADR-0023). When both reports carry per-sample results (report_version 2), each metric has `test: paired_bootstrap` and `paired: {delta, ci95, p_value, resamples, seed, n}`, and that test decides `change`. `untested` means no uncertainty estimate exists. Warnings flag a significantly collapsed breakdown group |
| POST | `/documents` | operator | multipart field `file`; type sniffed from content; 201 |
| GET | `/documents` | any key | `limit` (1-200), `offset`, `status` (`uploaded` or a job status of the latest job) |
| GET | `/documents/{id}` | any key | metadata |
| DELETE | `/documents/{id}` | operator | deletes upload + all results, cancels queued jobs, audited |
| GET | `/documents/{id}/export?format=json\|txt\|best_txt\|md\|csv\|html\|table_csv\|alto\|hocr\|pdf` | reviewer | latest succeeded job; file download (not enveloped). `best_txt` takes, page by page, the PDF's own text if it passed every check and the OCR text otherwise, and labels each page with its source (ADR-0036); all other formats contain OCR text only. `alto` is ALTO v4 XML (`<id>.alto.xml`, validated against the ALTO 4.4 XSD), `hocr` is hOCR HTML (`<id>.hocr.html`); both carry boxes in original-page pixels and raw, uncalibrated scores. `pdf` (searchable PDF) is built in a render child process |
| GET | `/documents/{id}/pages/{n}/image` | any key | page `n` (0-based) as grayscale PNG, decoded with the job limits so it matches result geometry; rendered in a render child and cached on disk; 404 `not_found` if out of range |
| POST | `/ocr/jobs` | operator | body `{"document_id": "…", "profile": "fast"\|"balanced"\|"accurate"}` (`profile` optional, default `balanced`), optional `Idempotency-Key` header; 202 (200 on replay) |
| GET | `/ocr/jobs` | any key | `limit`, `offset`, `status`, `document_id` |
| GET | `/ocr/jobs/{id}` | any key | status, error, timestamps, `progress`, `profile`, `attempts` |
| POST | `/ocr/jobs/{id}/cancel` | operator | queued: cancelled immediately; running: signalled (takes effect at the next pipeline checkpoint) |
| GET | `/ocr/jobs/{id}/result` | any key | versioned `OCRResult` (409 unless `succeeded` or `partial`) |
| POST | `/ocr/jobs/{id}/retry` | operator | run a `failed`, `cancelled` or `partial` job again: same document, same profile, whole document; 202. 409 for other statuses or at `STRATAOCR_MAX_JOB_ATTEMPTS`; 503 `queue_full` leaves the job unchanged. Audited (`job.retry`) |
| POST | `/ocr/preview` | operator | synchronous single image, max 10 MB, PDFs rejected, one at a time, time-limited; nothing stored |
| GET | `/experiments` | admin | runs from `artifacts/tracking.sqlite` (run directories omitted) |
| GET | `/experiments/{run_id}/metrics` | admin | metric series |
| GET | `/datasets` | admin | `manifest.yaml` metadata under the datasets root: id, version, license, splits, languages |
| POST | `/admin/keys` | admin | body `{"name", "role"}`; returns the raw key once; audited |
| GET | `/admin/keys` | admin | keys of the caller's workspace (never hashes or raw keys) |
| DELETE | `/admin/keys/{id}` | admin | revoke; audited |
| GET | `/audit` | admin | the caller's workspace audit events, newest first, with `meta.pagination.total`. Filters: `action` (exact, or a prefix such as `auth`, `user`, `key`, `document`, `job`), `actor` (key or user id), `since` / `until` (ISO-8601). Each event names its actor (`key_id` + `key_name` or `user_id` + `username`). Never contains document text or filenames |
| POST | `/auth/login` | – | body `{"username", "password"}`; sets the session cookie; returns `{user, csrf_token, expires_at, idle_timeout_s}` |
| POST | `/auth/mfa/verify` | challenge | body `{"challenge", "code"}` (authenticator or recovery code); returns the session like `/auth/login`; audited |
| POST | `/auth/mfa/enroll/start` | session or `enroll` challenge | body `{"challenge"?}`; creates a pending seed, returns `{secret, otpauth_uri, digits, period}` once |
| POST | `/auth/mfa/enroll/confirm` | session or `enroll` challenge | body `{"challenge"?, "code"}`; enables MFA, signs out other sessions, returns a fresh session plus `recovery_codes` (once); audited |
| GET | `/auth/mfa` | session | `{enabled, enabled_at, recovery_codes_left, required_by_policy}` |
| POST | `/auth/mfa/recovery-codes` | session | body `{"code"}` (authenticator code); replaces all recovery codes; audited |
| POST | `/auth/mfa/disable` | session | body `{"current_password", "code"}`; 403 when the policy requires MFA for the user; audited |
| POST | `/admin/users/{id}/mfa/reset` | admin | remove another user's MFA and sign them out (not yourself); audited |
| GET / PUT | `/admin/security/mfa-policy` | admin | body `{"require_mfa_for": "none" \| "admin" \| "all"}`; audited |
| GET | `/auth/session` | session | the signed-in user and the page's CSRF token (after a reload) |
| POST | `/auth/logout` | session | revokes the session and clears the cookie; audited |
| POST | `/auth/password` | session | body `{"current_password", "new_password"}`; signs out all other sessions; returns a fresh session; audited |
| GET | `/admin/users` | admin | users of the caller's workspace (never password hashes) |
| POST | `/admin/users` | admin | body `{"username", "role", "display_name"?, "password"?}`; returns a one-time password if none was given; audited |
| PATCH | `/admin/users/{id}` | admin | body any of `{"role", "disabled", "display_name"}`; role change or disable signs the user out; audited |
| POST | `/admin/users/{id}/password` | admin | body `{"password"?}`; clears lockout, signs the user out, returns a one-time password if none was given; audited |
| GET | `/annotations` | readonly+ | annotations of the workspace (`status`, `document_id` filters; paginated) |
| POST | `/annotations` | reviewer, operator, admin | body `{"document_id", "page_index", "prefill": "result"\|"empty"}`; one per page (409 otherwise); `result_not_ready` if there is no succeeded OCR result to start from |
| GET | `/annotations/{id}` | readonly+ | metadata and content (`?revision=n` for history) |
| GET | `/annotations/{id}/revisions` | readonly+ | append-only history: author, time, comment, change counts (no text) |
| PUT | `/annotations/{id}` | reviewer, operator, admin | body `{"base_revision", "content", "comment"?}`; 409 if `base_revision` is stale; 413 above 8 MB; returns the annotation to draft |
| POST | `/annotations/{id}/revert` | reviewer, operator, admin | body `{"base_revision", "restore_revision"}`; restores as a new revision |
| POST | `/annotations/{id}/submit` | reviewer, operator, admin | body `{"revision"}`; from draft or rejected |
| POST | `/annotations/{id}/approve` | reviewer, admin | body `{"revision", "comment"?}`; 403 for the author of that revision (four-eyes) |
| POST | `/annotations/{id}/reject` | reviewer, admin | body `{"revision", "comment"}` (comment required) |
| POST | `/annotations/exports` | admin | body `{"dataset_id", "version", "split", "description"?}`; 202, built in the background from **approved** annotations (at most 2,000 pages) |
| GET | `/annotations/exports[/{id}]` | admin | status, page count, archive SHA-256, validation (`structure_ok`, `license_blocked`) |
| GET | `/annotations/exports/{id}/download` | admin | `tar.gz` dataset (`manifest.yaml`, `<split>.jsonl`, `images/`, `PROVENANCE.json`); audited |
| DELETE | `/annotations/exports/{id}` | admin | deletes the archive; audited |

Job `progress` is `{"stage": <status>, "fraction": 0.0 | null | 1.0}`. The pipeline does not report
per-page progress yet, so `fraction` is `null` while running.

Job statuses: `queued`, `running`, `succeeded`, `partial`, `failed`, `cancelled` (REQ-BAT-001).
- **`partial`**: at least one page failed and at least one was read. The result is stored and served; each failed
  page has `error` (`{code, message}`) and no blocks. Exports use it like a succeeded result.
- **`failed`** when every page failed: the job error is the first page's error and no result is kept.
- **Retry** (`POST /ocr/jobs/{id}/retry`) reprocesses the whole document. Processing is deterministic, so pages that
  succeeded before produce the same output. A previous partial result is not served while the retry runs.

### Pipeline profiles (spec §14.2, ADR-0028)
`/capabilities` lists `profiles` with descriptions and settings. A profile is a preset over the **same** active
models (StrataOCR has one detector and one recognizer size). The job's profile is recorded on the job and in the result
(`profile`, result schema 1.2). Measured on the real Wikisource splits (validation 220 pages, test 215 pages;
ADR-0028), re-measured 2026-12-09 with the RC8 recognizer, word clean-up and joined dandas (ADR-0037), the column handling (ADR-0030), region merging and the 14-class layout model
(ADR-0031) and upright tall words (ADR-0032):

| Profile | Settings | Real page CER (validation / test) | Time vs balanced |
|---|---|---|---|
| `fast` | no layout model (geometric reading order, rule-based tables), axis-vote orientation | 0.180 / 0.238 | about 0.85–0.95× |
| `balanced` (default) | all stages; crop padding 0.15 | 0.176 / 0.236 | 1× |
| `accurate` | balanced + recognition TTA (crop paddings 0.10 and 0.20, highest score kept) | 0.172 / 0.231 | about 2.5–3× |

Times come from one process on a shared Apple M4 host (session 25) and are indicative only. `fast` gives no layout block types and no learned tables. No profile changes the models, and none
uses a language model.

Settings for the time after release candidate 12 are prepared and **not active** (ADR-0028 amendment): strips and joined line
ends in `balanced`, these with a third reader and the second look in `accurate`, `fast` unchanged. `/capabilities` always
shows the settings in use. After the switch a result has the warning `profile_incomplete` when its profile was read without a partner
recognizer or the word counts it was measured with.

Idempotency: the same `Idempotency-Key` in the same workspace returns the original job (even if it
has finished); with a different `document_id` it returns 409 `conflict`. Keys are per workspace. A request
rejected with `queue_full` does not consume its key.

### Annotations and exported datasets (ADR-0022)
Annotation content (`PageAnnotation` v1) is validated as untrusted input. Polygons are in original-page pixels, text
is NFC, and table cells must tile their grid. An export is a dataset in `strata-pages-jsonl` format, but its
manifest says `license: UNVERIFIED` and `consent_status: unknown`. **`strataocr dataset validate` therefore rejects it
for training and evaluation until a person with authority over the documents records the license and consent
evidence** (ADR-0007). Corrections never reach training by any other path. Deleting a document deletes its
annotations and any export that contains it.

### Not exposed over HTTP (by design)

- **Training** (`strataocr train`), evaluation, dataset generation/validation: CLI only.
- **Model registration, promotion, activation, rollback**: CLI only
  (`strataocr models register|promote|activate|rollback`). The API is read-only over the registry.
- Arbitrary filesystem paths or client-chosen model locations: never accepted.

## Examples

```bash
KEY=sk_strata_...   # from `strataocr admin create-key`
API=http://127.0.0.1:8765/api/v1

curl -s $API/health/ready
curl -s -H "Authorization: Bearer $KEY" $API/capabilities
DOC=$(curl -s -H "Authorization: Bearer $KEY" -F file=@page.png $API/documents | jq -r .data.id)
JOB=$(curl -s -H "Authorization: Bearer $KEY" -H "Idempotency-Key: $(uuidgen)" \
       -H 'Content-Type: application/json' -d "{\"document_id\":\"$DOC\"}" $API/ocr/jobs | jq -r .data.id)
curl -s -H "Authorization: Bearer $KEY" $API/ocr/jobs/$JOB            # poll until "succeeded"
curl -s -H "Authorization: Bearer $KEY" $API/ocr/jobs/$JOB/result | jq .data.pages[0].text
curl -s -H "Authorization: Bearer $KEY" "$API/documents/$DOC/export?format=md" -o page.md
curl -s -X DELETE -H "Authorization: Bearer $KEY" $API/documents/$DOC
```

```python
from strataocr.sdk import StrataOCRClient, NotFoundError, StrataOCRError

with StrataOCRClient("http://127.0.0.1:8765", api_key=KEY, timeout=30.0) as client:
    print(client.health().ready, client.capabilities().export_formats)
    result = client.ocr_image("page.png")          # upload + job + wait + result -> OCRResult
    print(result.text, [w.code for w in result.warnings])

    doc = client.upload_document("scan.pdf")
    job = client.create_job(doc.id, profile="balanced")  # Idempotency-Key auto-generated
    job = client.wait_for_job(job.id, poll_interval=1.0, timeout=600)
    if job.status in ("succeeded", "partial"):      # partial: failed pages carry `error`
        md = client.export(doc.id, "md")
    elif job.status == "failed":
        client.retry_job(job.id)                   # same document and profile; limited attempts
    client.delete_document(doc.id)
```

SDK exceptions (all subclass `StrataOCRError` with `.code`, `.status`, `.request_id`):
`AuthenticationError` (401), `PermissionDeniedError` (403), `NotFoundError` (404), `ConflictError` (409),
`RateLimitError` (429, `.retry_after`), `ValidationError` (400/413/422), `ServerError` (5xx incl.
`queue_full`, `model_unavailable`), `TimeoutError` (client timeout, `wait_for_job` timeout, 504; also a
builtin `TimeoutError`), `JobFailedError` (from `ocr_image`/`ocr_pdf` when the job fails; a `partial` job
returns its result unless `allow_partial=False`).

The SDK never retries automatically. To retry `create_job` safely, pass the same `idempotency_key`.
Uploads are not idempotent; retrying an upload creates a second document. Inject a transport with
`http_client=` (any `httpx.Client`, e.g. `fastapi.testclient.TestClient(app)`).

## Result schema versions
The result (`GET /ocr/jobs/{id}/result`, `format=json`) carries `schema_version`. Changes within `/api/v1` are
additive, and older stored results still validate.
- **1.0**: lines, words, blocks, tables, document analysis.
- **1.1** (2026-12-03, spec v2 REQ-OCR-006):
  - `Word.min_char_score`;
  - `Line.min_token_score`;
  - `Line.low_confidence_spans`: `[{start, end, score}]`, in extended grapheme clusters of `Line.text`, end exclusive;
  - `Line.script_score`: the share of the line's script-bearing characters that are in `Line.script`. It is
    deterministic, not a probability.
  These are raw per-character recognizer scores (not calibrated). A span marks characters whose score is below the
  review threshold. `Line.low_confidence` keeps its meaning (line or word mean below the threshold).
- **1.2** (2026-12-04, spec v2 §14.2): `profile`, the pipeline profile that produced the result (`null` in older
  results).
- **1.3** (2026-12-04, spec v2 §7.7/§14.4, ADR-0029):
  - `Word.calibrated_confidence`: the probability that the word is read correctly;
  - `Line.calibrated_confidence`: the mean over the line's words;
  - `OCRResult.calibration`: `{report_id, method, target}`.
  These are filled only when a calibration fitted on real validation pages (`strataocr calibrate`) exists for
  exactly the models (detector, recognizer, partner, layout) and settings that produced the result. Otherwise they are
  `null`. Measured for the default `balanced` profile with the RC8 recognizer (2026-12-09): ECE on the real test split
  went from 0.36 (raw) to 0.04. Calibrations fitted before schema 1.6 do not name their layout model and are not used.
- **1.4** (2026-12-08, ADR-0035): `Line.rotation`, the clockwise turn that makes the line horizontal on the upright
  page: `0` for normal text, `90` for vertical text running up the page, `270` for text running down.
- **1.5** (2026-12-08, ADR-0036): `Page.pdf_text_layer`, the text stored in the PDF page itself:
  - `text`, `reliable` (every check passed), `issues` (the failed checks) and `ocr_agreement` (0 to 1, a plausibility
    check, not an accuracy);
  - `null` for images and for pages without stored text;
  - it never changes the OCR text. It is no protection against forged PDFs: a few stored words can differ from the
    visible ones.
- **1.6** (2026-12-25): `OCRResult.word_counts`, `{name, sha256}` of the word counts from real pages the language model
  used (`sha256`: checksum of the set's `counts.json`, which holds those of its other files). It is `null` when no set
  is in use and in older results. `/capabilities`, jobs and all other responses are unchanged.
- **1.7** (2026-12-27, ADR-0045): `Line.whole_word`, the whole word when the line's last word goes on in the next line of
  its block. `Page.text` and the TXT, Markdown and HTML exports then have that word in one piece, in the line it begins
  in. `Line.text`, `Line.words` and all polygons stay as printed, and so do the JSON lines, CSV, ALTO, hOCR and PDF
  exports. It is always `null` unless the pipeline setting `join_line_ends` is on, which is not the default.

Page warnings about marks that were left out of the text. Each names their number. The rules are settings of the
pipeline (`PipelineConfig` in Python, `--set` of `strataocr evaluate-pages`), not of an API request:

| Code | Left out | Setting that switches the rule off |
|---|---|---|
| `noise_words_dropped` (2026-12-09, ADR-0037) | low-scoring words in a script the page is not written in, usually ornaments or page borders | `noise_script_score: null` |
| `outside_page_ignored` (2026-12-25, ADR-0045) | marks on a dark area that reaches the edge of the image (scanner background, but also a dark header bar or sidebar of the page itself), and the cut-off lines of a facing page at the side of the scan | `skip_outside_page: false` |
| `noise_lines_dropped` (2026-12-25, ADR-0045) | lines whose mean word score is below 0.5, usually drawings, borders or stains | `min_line_score: null` |
| `edge_marks_dropped` (2026-12-25, ADR-0045) | marks without a letter or digit, scored below 0.7, at the start or end of a line: usually specks and rules read as punctuation, but also a lone `-` in the first or last column of a table | `edge_mark_score: null` |
| `stray_marks_dropped` (2026-12-28, ADR-0045) | only with `stray_mark_score` set: lines made only of dandas, bars and dashes whatever they score (page borders, ornaments, dirt; also a printed dash or danda on a line of its own), and in other lines marks and one or two stray Latin letters that score below it; tables found by the layout model are left alone | off by default (`stray_mark_score: null`) |
| `drawn_rules_dropped` (2026-12-28) | upright lines of a frame or a column rule that were read as a danda or a dash. Only given when `drawn_rule_height` is set, which is not the default | `drawn_rule_height: null` |

`dark_areas_inverted` (ADR-0050) leaves nothing out: it says how many dark areas with light text were inverted to read
them. It is only given when `dark_ground_area` is set, which is not the default.

`loose_marks_added` (2026-12-30, ADR-0045) leaves nothing out either: it says in how many places punctuation that
was printed beside a word, outside every word box, was added. It is only given when `loose_marks` is set, which is not
the default.

`no_text_detected` is also given when everything found on the page was left out this way.

Words (2026-12-09, ADR-0037): in Devanagari and Bengali lines, a danda printed after a space is now part of the word
before it (`थी।`, one word with one polygon), as in standard spelling. The schema is unchanged.

## OpenAPI document and changelog (spec §16.4)
`docs/api/openapi.json` is generated from the app (`make openapi`, sorted keys, byte-stable) and committed. The
test `tests/unit/test_openapi.py` fails when it is stale, or when its SHA-256 prefix has no line below: every API
change needs a note.
- `f3d47df6f9ae` (2026-12-04): first committed document. Since the previous release: `profile` on `POST /ocr/jobs`
  and `POST /ocr/preview`; `POST /ocr/jobs/{id}/retry`; job statuses `partial`; job fields `profile` and `attempts`;
  `/capabilities` `profiles`.
- Result schema 1.6 (2026-12-25, `word_counts`): run `make openapi` after merging. The document does not describe the
  body of a result, so its hash stays the same unless another change comes with it.
- `models` in a result can hold `recognizer_partner_2` (and further numbers) when more than one recognizer reads along
  (2026-12-26, ADR-0041 amendment). Nothing changes while only one partner is active; the document's hash is unchanged.
- Result schema 1.7 (2026-12-27, `whole_word`): the document does not describe the body of a result, so its hash stays the
  same.

## Operational notes and known limitations

- OCR jobs and previews run in separate worker **child processes** (ADR-0011, `strataocr/api/worker.py`):
  `STRATAOCR_WORKERS` job children (started with the server) plus one preview child
  (`preview_concurrency`, started on first preview), all using the `spawn` context. Each child loads the
  pipeline once (lazily, on its first job). The API process does
  not decode uploaded documents or run models for jobs/previews; it supervises the children with one
  thread per job slot and validates returned results against the `OCRResult` schema before storing them.
- A job that exceeds `STRATAOCR_JOB_TIMEOUT_S` (or a preview that exceeds `STRATAOCR_PREVIEW_TIMEOUT_S`)
  is ended by SIGKILL of the child's process group (including a PDF rasterizer grandchild) and a fresh
  child is started. Cancelling a running job first asks the child to stop cooperatively (effective between
  pipeline stages/pages); if it has not stopped after `STRATAOCR_CANCEL_GRACE_S` the child is killed.
- If a child dies (segfault, `os._exit`, OOM kill), only that job fails with `worker_crashed` (a preview
  returns 500 `worker_crashed`) and a fresh child is started; the API keeps serving.
- Per-job CPU time is capped with `RLIMIT_CPU` in the child on POSIX (default budget: timeout x CPU
  count + 30 s; exceeding it ends the job as `timeout`). Memory is **not** capped: `RLIMIT_AS` is
  unreliable on macOS and breaks PyTorch's virtual reservations on Linux; use container/cgroup limits.
  Process isolation is not a sandbox (no seccomp/namespaces; the child runs as the same user).
- Graceful shutdown stops accepting jobs, fails queued jobs as `interrupted`, lets running jobs finish
  for `shutdown_grace_s` (10 s), then cancels/kills them (`interrupted`) and joins every child.
- `GET /documents/{id}/pages/{n}/image` and `format=pdf` export run in a separate pool of
  `STRATAOCR_RENDER_CONCURRENCY` **render children** (T-041, started on first use) with the same
  supervision as jobs: SIGKILL of the process group after `STRATAOCR_RENDER_TIMEOUT_S` (504 `timeout`),
  crash => 500 `worker_crashed` plus a fresh child, structured `input_rejected` / `limit_exceeded` /
  `not_found` errors from the child. Render children never load the OCR pipeline or models. The API
  process only passes the server-generated upload path (plus, for PDF export, the stored result JSON) and
  checks the returned bytes start with the PNG/PDF signature; it never decodes uploads or builds PDFs.
- Rendered page PNGs are cached at `<data_dir>/cache/pages/<workspace>/<document>/<n>-<limits hash>.png`
  (generated names only; the hash covers the decode limits so a limits change re-renders). The cache is
  removed when the document is deleted (including retention purges). It has no size cap or eviction.
  Each page request for a multi-page PDF that is not cached rasterizes the whole PDF in the child (only
  the requested page is returned/cached). A request whose client disconnects keeps its render child busy
  until the render finishes or times out. Searchable-PDF exports are not cached.
- One API process per data directory: on startup, jobs left `queued`/`running` are marked `failed`
  with `interrupted`; running two processes on the same data directory would misreport each other's jobs.
- Rate-limit buckets are in memory (reset on restart, per process).
- Retention purging runs only at startup.
- Experiments, datasets and models are instance-wide metadata (not per workspace); they are admin-only
  (models summary/version lists are readable by any key).
- Deleting a document removes its upload and result files; metadata rows are kept soft-deleted (no
  document text is ever stored in the database).

## Studio (web UI)

`studio/` contains StrataOCR Studio, a static React single-page app that uses only this API under
`/api/v1` (same origin via the Vite dev/preview proxy or a reverse proxy; no CORS needed). See
`studio/README.md` for setup, the proxy, production serving and security notes.

Studio identifies the caller with `GET /api/v1/me` (any key): returns `{"key_id", "name", "role",
"permissions"}` for the presented key — never the raw key or its hash. Unauthenticated requests get 401.

Studio does not add capabilities the API lacks: page images are shown only for files selected in the
browser (no document download/PDF rendering endpoint), text corrections are local to the browser tab,
and promotion/rollback, dataset import/validation, training, evaluation and annotation are shown as
CLI-only or unavailable.
