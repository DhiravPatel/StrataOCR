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

- The API key is entered on the sign-in screen, validated with `GET /api/v1/me` + `GET /api/v1/capabilities`,
  and stored in **`sessionStorage` only** (per tab, cleared when the tab closes). "Sign out" removes it. It is
  sent only as `Authorization: Bearer …` to same-origin `/api/v1`, never placed in URLs, never logged.
  A `401` from any call clears the stored key.
- OCR text, filenames and server messages are rendered as React text nodes (no `dangerouslySetInnerHTML`).
- Requests use `credentials: "omit"`, `cache: "no-store"`, `referrerPolicy: "no-referrer"`.
- Uploads are checked client-side against `/capabilities` limits for convenience; the server remains the
  authority (it sniffs content and enforces limits while streaming).
- Role gating in the UI is cosmetic; the API enforces permissions (admin / operator / reviewer / readonly).

## Screens and what backs them

| Screen | API |
|---|---|
| Sign-in | `/me`, `/capabilities` |
| Dashboard | `/health/live`, `/health/ready`, `/capabilities`, `/system` (admin), `/models`, `/models/{f}/versions/{v}` (admin, for `smoke_test`), `/documents?limit=1`, `/ocr/jobs?limit=5` |
| OCR Workspace | `POST /documents`, `POST /ocr/jobs` (with `Idempotency-Key`), `GET /ocr/jobs/{id}` polling, `POST /ocr/jobs/{id}/cancel`, `GET /ocr/jobs/{id}/result`, `GET /documents/{id}/export?format=…` |
| Documents | `/documents` (limit/offset/status), `/documents/{id}`, `/ocr/jobs?document_id=`, `DELETE /documents/{id}` |
| Batch Jobs | `/ocr/jobs` (auto-refresh 5 s), `POST /ocr/jobs/{id}/cancel` |
| Model Registry | `/models`, `/models/{f}/versions`, `/models/{f}/versions/{v}` (admin) |
| Datasets (admin) | `/datasets` |
| Experiments (admin) | `/experiments`, `/experiments/{run}/metrics` |
| Evaluation | evaluation recorded in active models' provenance (admin) |
| Settings | `/me`, `/capabilities`, `/admin/keys` (admin: create/list/revoke) |

### Honest limitations (the API does not provide these)

- **Page images**: there is no endpoint to download an uploaded document or render PDF pages. The workspace
  shows the image only for an image file selected in the current tab (object URL). For PDFs, and for
  documents opened from the Documents list, polygons are drawn on a blank page outline and the UI says why.
- **Corrections**: line edits are local to the tab ("Local edits, not saved to server"); there is no
  correction endpoint. A client-side `.txt` of the edited text can be downloaded.
- **Search**: the documents filename filter applies to the loaded page only (no server-side search).
- **Job progress**: running jobs report `fraction: null` (no per-page progress).
- **Promotion/activation/rollback, dataset import/validation, training, evaluation runs**: CLI-only; shown as
  disabled controls with the CLI command.
- **Model comparison / held-out or real-document evaluation**: not exposed; shown as a "Not available via API" panel.
- **Annotation**: unavailable until an annotation API exists.
- **Low-confidence words**: results flag low confidence per line; per-word highlighting uses a client-side
  threshold on the raw (uncalibrated) recognizer score, labelled as such.
