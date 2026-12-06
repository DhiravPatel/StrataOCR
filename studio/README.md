# StrataOCR Studio

Web UI for the self-hosted StrataOCR platform. React 18 + TypeScript (strict) + Vite + Tailwind CSS.
Studio talks **only** to the StrataOCR REST API under `/api/v1` (see `../docs/api/README.md`); it has no
backend of its own, no filesystem access, never loads models, and sends no analytics or telemetry.
All assets (including fonts: the system font stack) are bundled; nothing is fetched from a CDN.

Runtime dependencies: `react`, `react-dom`, `react-router-dom`. Charts are hand-written SVG.

## Setup

```bash
cd studio
npm install
```

Node 22 / npm 10 were used.

## Development (with API proxy)

Start the API (from the repository root) and create a key:

```bash
.venv/bin/strataocr admin create-key --workspace default --role admin --name me --data-dir var
.venv/bin/strataocr --artifacts artifacts serve --port 8765 --data-dir var
```

Then:

```bash
npm run dev        # http://127.0.0.1:5173, proxies /api -> http://127.0.0.1:8765
```

Override the proxy target with `STRATAOCR_API_URL=http://host:port npm run dev`. The browser only ever
requests same-origin `/api/v1/...`, so no CORS configuration is needed on the API.

## Scripts

| Script | What it does |
|---|---|
| `npm run dev` | Vite dev server with the `/api` proxy |
| `npm run typecheck` | `tsc --noEmit` (strict) |
| `npm test` | `vitest run` (jsdom, mocked `fetch`; no server needed) |
| `npm run build` | typecheck + production build into `studio/dist` |
| `npm run preview` | serve `dist/` on http://127.0.0.1:4173 with the same `/api` proxy |
| `npm run guide:pdf` | renders `../docs/guide/setup-guide.html` to `public/strataocr-setup-guide.pdf` (headless Chromium, no network); the PDF is the download on the public `/help` page, so rerun it after editing the guide |
| `npm run e2e` | real-browser journeys against the real API and real models (see below); also `make studio-e2e` |

## End-to-end tests (real API, real models, headless Chromium)

`e2e/studio.spec.ts` drives Studio with Playwright; **nothing is mocked**. `e2e/harness.py` (run by
`npm run e2e`) sets everything up and tears it down:

1. copies `../artifacts/registry.sqlite` (opened read-only) and the *active* model directories into a temp
   dir, keeping only active versions and rewriting `artifact_dir`; the repository's artifacts are never written;
2. creates admin, readonly, operator and reviewer keys (`strataocr admin create-key`) and an admin user `e2e-root` with a
   generated password (`strataocr admin create-user --generate-password`) in a temp data dir;
3. starts `strataocr serve` on a free loopback port with `STRATAOCR_DEVICE=cpu`, one worker and a raised
   per-key rate limit (the suite shares one key per role), and waits for `/health/ready`;
4. runs `npm run build` (skip with `--no-build`) and `vite preview` on a free port with `STRATAOCR_API_URL`
   pointing at that API;
5. writes the URLs, keys and the admin user's password to `<tmp>/e2e-state.json` (mode 0600, inside the 0700 temp dir) (`STRATAOCR_E2E_STATE`) and runs `npx playwright test`;
6. stops both servers and deletes the temp dir (kept with `--keep`, or automatically when tests fail:
   `api.log`, `preview.log`, `playwright/` screenshots and traces).

Prerequisites: `make install`, active detector + recognizer in `../artifacts` (e.g. the smoke models),
`datasets/synthetic/strata-synth-pages-smoke` (`make synthetic-pages-smoke`; one test page is uploaded),
and Chromium once: `npx playwright install chromium`. Pass a custom command after `--`, e.g.
`../.venv/bin/python e2e/harness.py --no-build -- npx playwright test --headed`.

Journeys (serial, one worker): invalid-key sign-in error with code, admin sign-in with role and the
experimental-model banner; OCR workspace upload of a real synthetic page, job to success, page image,
overlay polygons, non-empty recognized text, Blocks/Tables/Fields tabs; reopening the document (server
page-image endpoint) and JSON/HTML exports via real downloads; Documents listing and delete through the
confirmation dialog; readonly key (no upload control, `403 forbidden` from the API, no key management);
an accessibility smoke (one `main` landmark, primary `nav`, one `h1`, accessible names on every visible
control, `alt` on images); password sign-in as the admin user (cookie is HttpOnly, SameSite=Strict,
Path=/api/v1; nothing in Web Storage), a cookie-session `POST` without `X-CSRF-Token` rejected with
`403 csrf_failed`, session restore after reload, creating a user with a one-time password, signing in as
that user in a separate browser context and changing the password, the admin seeing `user.create`,
`auth.login`, `auth.password_change` and `auth.logout` in the Audit log, and sign-out (session gone: 401);
annotation: an operator key starts an annotation of a freshly OCR'd page (`prefill=empty`: the smoke models'
prefilled text is multi-script without region languages, which the export validator rejects), draws a line
region on the page image, transcribes it and saves (revision 2), drags a vertex and saves (revision 3), checks the
history change counts, draws a block region, creates a 2×2 table on it, merges the top row (shift-click selection,
highlighted on the overlay), checks that in-app navigation with unsaved edits asks first (Cancel stays), saves
(revision 4) and reads the revision back from the API (a cell with `col_span` 2), checks that navigation without
unsaved edits does not ask, and submits; a reviewer key in a separate context approves (four-eyes: a different actor);
the admin creates a dataset export, waits for `succeeded`, sees the "License UNVERIFIED" notice and downloads the
archive (gzip magic, `manifest.yaml`, the corrected text and the merged cell's `t0-r0-c0-rs1-cs2` group inside).
evaluation: a readonly key opens Evaluation, selects a family (the harness copies only active versions, so each family has
one), sees "Only one version … nothing to compare", no B selector, no `/compare` request, the held-out reports of the active
version matching `GET …/evaluations` from the real API (or the honest empty state when there are none), and the
admin-only notice for training-time validation metrics. The Evaluation screen is also in the accessibility smoke.
The signed-out session probe (`GET /auth/session` → 401) is an expected console entry and is allowed.
The API runs with the default `STRATAOCR_COOKIE_SECURE=1`: Chromium accepts `Secure` cookies on
`http://127.0.0.1` (loopback is a potentially trustworthy origin), so the harness does not disable it. Every test fails on unexpected browser console errors. There is no axe-core
scan (not a dependency); the accessibility check is a smoke test, not an audit.

## Production deployment

`dist/` is a static single-page app. Serve it from any static server or reverse proxy and route
`/api/` to the StrataOCR API on the same origin; send `index.html` for unknown paths (client-side routes
such as `/workspace`). Example (nginx):

```nginx
location /api/ { proxy_pass http://127.0.0.1:8765; client_max_body_size 51m; }
location /     { root /srv/strataocr-studio/dist; try_files $uri /index.html; }
```

The build injects a strict `Content-Security-Policy` `<meta>` (`script-src 'self'`, `connect-src 'self'`,
`img-src 'self' blob: data:`, `object-src 'none'`); sending the same policy as a response header from
the proxy (plus `frame-ancestors 'none'`) is recommended. Serve over HTTPS whenever the API key crosses a
network.

## Security notes

- **Password sign-in (default)**: `POST /auth/login` sets an `HttpOnly`, `SameSite=Strict`, `Path=/api/v1`
  session cookie that page scripts cannot read. The returned CSRF token is kept **in memory only** (never in
  Web Storage, cookies, URLs or logs) and re-fetched with `GET /auth/session` after a reload. Every
  non-GET/HEAD/OPTIONS request in session mode carries `X-CSRF-Token`; the server answers `403 csrf_failed`
  without it. Password fields are cleared after every submit and passwords are never stored. "Sign out"
  calls `POST /auth/logout`. Changing your password signs out your other sessions and replaces the CSRF token.
  `429` on sign-in disables the button for the `Retry-After` period. Failed sign-ins show the server's generic
  "invalid username or password" message.
- **API key (alternative)**: entered after "Use an API key instead", validated with `GET /api/v1/me` +
  `GET /api/v1/capabilities`, and stored in **`sessionStorage` only** (per tab, cleared when the tab closes).
  "Sign out" removes it. It is sent only as `Authorization: Bearer …` to same-origin `/api/v1`, never placed in
  URLs, never logged; API-key requests never carry the CSRF header (the server ignores cookies when an
  Authorization header is present).
- A `401` during use (either mode) ends the session and shows the "session ended" banner; a `401` from the
  initial session probe just means "signed out".
- One-time passwords generated by the server (new user, password reset) are shown once in the admin's page
  with a copy button and are dropped from memory when hidden; Studio never stores them.
- OCR text, filenames and server messages are rendered as React text nodes (no `dangerouslySetInnerHTML`).
- Requests use `credentials: "same-origin"` (the session cookie never goes cross-origin), `cache: "no-store"`,
  `referrerPolicy: "no-referrer"`.
- Uploads are checked client-side against `/capabilities` limits for convenience; the server remains the
  authority (it sniffs content and enforces limits while streaming).
- Role gating in the UI is cosmetic; the API enforces permissions (admin / operator / reviewer / readonly).

## Screens and what backs them

| Screen | API |
|---|---|
| Sign-in | `POST /auth/login`, `GET /auth/session` (reload), `POST /auth/logout`; API key: `/me`, `/capabilities` |
| Dashboard | `/health/live`, `/health/ready`, `/capabilities`, `/system` (admin), `/models`, `/models/{f}/versions/{v}` (admin, for `smoke_test`), `/documents?limit=1`, `/ocr/jobs?limit=5` |
| OCR Workspace | `POST /documents`, `POST /ocr/jobs` (with `Idempotency-Key`), `GET /ocr/jobs/{id}` polling, `POST /ocr/jobs/{id}/cancel`, `GET /ocr/jobs/{id}/result`, `GET /documents/{id}/pages/{n}/image`, `GET /documents/{id}/export?format=…` |
| Documents | `/documents` (limit/offset/status), `/documents/{id}`, `/ocr/jobs?document_id=`, `DELETE /documents/{id}` |
| Batch Jobs | `/ocr/jobs` (auto-refresh 5 s), `POST /ocr/jobs/{id}/cancel` |
| Model Registry | `/models`, `/models/{f}/versions`, `/models/{f}/versions/{v}` (admin) |
| Datasets (admin) | `/datasets` |
| Experiments (admin) | `/experiments`, `/experiments/{run}/metrics` |
| Evaluation | `/models` (family selector), `/models/{f}/versions` (A = active version, B = newest other version), `/models/{f}/versions/{v}/evaluations` (held-out reports of A), `/models/{f}/compare?a=&b=` (all roles, `models:read`); secondary: training-time validation from active models' provenance (`/models/{f}/versions/{v}`, admin) |
| Settings | `/me`, `/capabilities`, `POST /auth/password` (your account, password sessions), `/admin/users` (`users:manage`: list/create/`PATCH` role+disabled/`POST …/password` reset), `/admin/keys` (admin: create/list/revoke) |
| Annotation | `GET /annotations` (status filter, pagination), `POST /annotations` (document + page, `prefill=result`, fallback `empty`), `GET /annotations/{id}[?revision=n]`, `GET …/revisions`, `PUT /annotations/{id}` (`base_revision`), `POST …/submit` / `approve` / `reject` / `revert`, `GET /documents/{id}/pages/{n}/image`, `/documents?limit=100` (picker) |
| Annotation exports (`annotations:export`, admin) | `POST /annotations/exports`, `GET /annotations/exports` (polled while queued/running), `GET …/exports/{id}/download` (fetched with auth, saved via a Blob URL), `DELETE …/exports/{id}` |
| Audit log (`audit:read`) | `GET /audit?limit&offset&action&actor&since&until` (action category prefix, 32-hex actor id, local time range → ISO-8601) |

### Honest limitations (the API does not provide these)

- **Page images**: the workspace shows the locally selected image file (object URL); otherwise (PDFs,
  documents reopened from the Documents list) it fetches `GET /documents/{id}/pages/{n}/image`. If that
  fails, polygons are drawn on a blank page outline and the UI says why.
- **Corrections in the OCR Workspace** stay local to the tab ("Local edits, not saved to server"; a client-side
  `.txt` can be downloaded). Persistent, versioned corrections are made on the **Annotation** screen.
- **Search**: the documents filename filter applies to the loaded page only (no server-side search).
- **Job progress**: running jobs report `fraction: null` (no per-page progress).
- **Promotion/activation/rollback, dataset import/validation, training, evaluation runs**: CLI-only; shown as
  disabled controls with the CLI command.
- **Model comparison** (Evaluation screen) shows only what `strataocr evaluate` wrote: per held-out split shared by A and B
  (byte-identical split annotations), dataset id/version/split/samples, an origin badge ("synthetic data" is marked), every
  server warning, and for non-comparable pairs (methodology or sample count differ) the reasons in an alert with "No verdict".
  The metric table shows A, B, signed Δ (B − A, 4 decimals), direction, the approximate unpaired 95% noise band (or "not
  estimable"), n and a text+colour change badge (B better / B worse / within noise / equal); the primary-metric line
  follows the release-candidate rule. The per-group breakdown is collapsible; splits evaluated on only one side are listed.
  No paired significance test is possible (per-sample results are not stored). With a single registered version, or when
  neither version has a report (API 404), Studio shows an empty state with the `strataocr evaluate` command; it never
  computes metrics. Running evaluations stays CLI-only. Real-document benchmarks exist only if such reports were written.
- **Annotation editor** (`/annotation/:id`): region polygons over the server page image (colour + stroke width by
  level, ignored regions dashed, selected region filled with draggable vertex handles clamped to the page); a
  region list (level filter, text/id search; the first 300 matches are listed); text, language, category, ignore and
  reading order; delete (not for regions referenced by a table); new regions by dragging a rectangle in "Draw
  region" mode or with "Add box at page centre" (ids `new-<n>`); keyboard users edit vertices as numbers.
  **Table structure** (T-050, pure functions in `src/lib/tableEdit.ts`): each table is an ARIA grid (click or Space/Enter
  selects a cell, Shift-click / Shift+Space / Shift+arrow extends a rectangular selection, arrow keys move with a roving
  tabindex); the selected cells are outlined on the page overlay too. The toolbar inserts a row above/below or a
  column left/right of the selection (crossing spans grow; new cells are empty `table_cell` block regions taking the
  near half of the neighbouring slot, existing polygons are not moved), deletes the selected rows/columns (cells inside
  them are dropped and their regions deleted unless referenced elsewhere; crossing spans shrink; a table keeps ≥ 1 row
  and column), merges the selection (grown so no spanning cell crosses it) into one cell that keeps the top-left region,
  gets the bounding box of the merged regions and their texts joined by a space (language kept only when all agree;
  the other regions are removed), splits a spanning cell into 1×1 cells (top-left keeps the region, the rest are new
  `new-<n>` regions, the box divided evenly), and deletes a table with its cell regions (after confirmation; the
  table's block region stays). "Create table from this region" on a selected block region builds a rows×cols table
  (`t<k>`, next free id; the region's category becomes `table`; cells divide its bounding box evenly). Operations that
  would leave cells under 1 px² refuse with a message. Before saving, `validateTables` mirrors the server's structural
  rules (ids, polygons ≥ 3 finite in-page points with area ≥ 1 after 0.01 px rounding, table ids `t\d{1,4}`, unique ids,
  grid 1..1000 and ≤ 200,000 slots, exact tiling, block cell regions used once, existing table regions) and lists the
  problems while disabling Save; text/language rules are left to the server, whose `422` message is shown as is.
  Saving sends `base_revision`; a `409` shows "Changed by someone else" with a reload (which discards local edits).
  Unsaved edits are flagged; the browser warns before reload/close, and in-app navigation (links, back/forward) asks
  "Leave without saving?" (React Router `useBlocker`; the app uses a data router, `createBrowserRouter`, for this).
  Signing out or a session ending still discards unsaved edits without asking. Submit needs saved changes; Approve is disabled with an explanation when your
  actor id (`user_id`, else `key_id`) authored the current revision (four-eyes; the server enforces it too);
  Reject needs a comment. History lists revisions (author, time, comment, change counts, never text); an old
  revision opens read-only and can be restored with Revert (a new revision, after confirmation).
- **Exports** state "License UNVERIFIED — this dataset cannot be used for training or evaluation until a human
  records the license/consent evidence in manifest.yaml". Manifest languages come from the regions' language
  field (English when unset), so non-Latin text without a region language fails export validation
  (`label_script_not_allowed`); labels with edge/double spaces fail too (the editor warns about those).
- **Low-confidence words**: results flag low confidence per line; per-word highlighting uses a client-side
  threshold on the raw (uncalibrated) recognizer score, labelled as such.
