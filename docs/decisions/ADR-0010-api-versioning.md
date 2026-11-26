# ADR-0010: API versioning and response envelope

## Status
Accepted and implemented in `strataocr/api/app.py`: `/api/v1` prefix, `{data, meta, error}` envelope, stable codes from `strataocr/core/errors.py`, `details` and paths never exposed. Endpoint reference: `docs/api/README.md`.

Note: `strataocr/cli/main.py` references `strataocr.api.app` and `strataocr.api.settings` (for `strataocr serve`); those modules do not exist yet.

## Context
The REST API will be consumed by the SDK, Studio and third parties (specification section 9). Clients need stability and safe error reporting.

## Alternatives
1. Unversioned paths.
2. Header-based versioning.
3. Path prefix `/api/v1` (proposed).
4. Bare responses without an envelope.

## Decision (proposed)
- All endpoints live under `/api/v1`.
- Responses use an envelope: `{"data": ..., "meta": {"request_id": "...", "api_version": "v1"}, "error": {"code": "...", "message": "..."}}`; `data` and `error` are mutually exclusive.
- Error codes are the stable `code` strings of `StrataError` subclasses (`validation_failed`, `license_rejected`, `provenance_invalid`, `integrity_check_failed`, `model_unavailable`, `input_rejected`, `limit_exceeded`, `not_found`, `unauthorized`, `forbidden`, `rate_limited`, `queue_full`, `cancelled`, `timeout`, `internal_error`) with the HTTP status each class defines.
- Messages are safe: no stack traces, no server filesystem paths. Internal details are logged server-side with the request id.
- Result payloads use a versioned schema (specification section 9).

## Rationale
A path prefix is explicit and easy to route; a fixed envelope lets clients handle errors uniformly; stable codes decouple clients from message text.

## Consequences
- `StrataError.details` may contain paths (for example `safe_join` includes the offending path); the API layer must filter `details` before exposure.
- Breaking changes require `/api/v2`.

## Risks
- Envelope overhead on large result payloads.
- Streaming or file downloads (exports) do not fit the envelope and need a documented exception.
- Not implemented, so no behavior is verified.
