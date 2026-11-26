# ADR-0013: Studio API boundary

## Status
Accepted and implemented: `studio/` (React/TS/Vite/Tailwind) calls only `/api/v1` with a session-scoped API key; page images come from `GET /documents/{id}/pages/{n}/image`. See `studio/README.md`.

## Context
Studio is the self-hosted web UI (specification section 10). It must not become a second privileged path into the filesystem or model runtime.

## Alternatives
1. Server-rendered pages with direct database access.
2. Electron or desktop shell with local filesystem access.
3. React/TypeScript/Vite/Tailwind single-page app that uses only `/api/v1` (proposed).

## Decision (proposed)
- Studio talks only to documented `/api/v1` endpoints.
- No filesystem paths, model loading or artifact paths are accepted from or exposed to the browser.
- Admin actions (model promotion, deletion, settings) require authentication; destructive operations and promotions are audited.
- Strict CORS and CSP; recognized text is rendered as text, never as HTML; CSRF protection when cookie auth is used.

## Rationale
One API surface means one place to enforce authentication, limits and auditing, and the same contract serves the SDK and CLI-adjacent tooling.

## Consequences
- Every Studio feature needs an API endpoint first, including registry and dataset views.
- Training endpoints stay CLI-only initially (specification section 9).

## Risks
- Rendering user-controlled OCR text and filenames invites XSS if escaping is bypassed.
- Studio may drive API additions that are not yet in the specification.
- Nothing here is verified by code.
