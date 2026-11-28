import { describe, expect, it, vi } from "vitest";
import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter, RouterProvider, createMemoryRouter } from "react-router-dom";
import { ApiClient, CSRF_HEADER } from "../api/client";
import type { AnnotationContent, AnnotationExport, AnnotationView } from "../api/types";
import { APP_ROUTE_OBJECTS, AppRoutes, ROUTER_FUTURE } from "../App";
import { LICENSE_UNVERIFIED_TEXT } from "../components/AnnotationExports";
import { AuthProvider, SESSION_KEY } from "../lib/auth";
import { newRegionId, rectPolygon, tableGrid } from "../lib/annotation";
import { envelope, errorEnvelope, headersOf, mockFetch } from "./fetchMock";

const KEY = "sk_strata_TESTKEY_abcdefghijklmnopqrstuvwxyz0123456789ABC";
const AID = "f".repeat(32);
const DOC = "d".repeat(32);
const ME = "k".repeat(32);
const OTHER = "o".repeat(32);

const capabilities = {
  api_version: "v1", export_formats: ["json"], input_mime_types: ["image/png"],
  limits: {
    max_upload_bytes: 1, max_pixels: 1, max_side: 1, min_side: 1, max_pdf_pages: 1, pdf_dpi: 1,
    preview_max_bytes: 1, preview_max_pages: 1, max_queue: 1, job_timeout_s: 1, rate_limit_per_minute: 1,
  },
  languages: [], backend: { requested: "cpu", selected: "cpu", reason: "t" }, features: {},
};

const PERMS: Record<string, string[]> = {
  operator: ["capabilities:read", "documents:read", "annotations:read", "annotations:write"],
  reviewer: ["capabilities:read", "documents:read", "annotations:read", "annotations:write", "annotations:review"],
  admin: ["capabilities:read", "documents:read", "annotations:read", "annotations:write", "annotations:review", "annotations:export"],
};

function content(): AnnotationContent {
  return {
    schema_version: 1,
    width: 1000,
    height: 800,
    regions: [
      { id: "b0", level: "block", polygon: [[10, 10], [500, 10], [500, 300], [10, 300]], text: null, language: null, category: "table", group: "b0", order: 0, ignore: false },
      { id: "w0", level: "word", polygon: [[20, 20], [80, 20], [80, 40], [20, 40]], text: "Helo", language: "en", category: null, group: "b0-l0", order: null, ignore: false },
      { id: "t0-c0", level: "block", polygon: [[10, 100], [250, 100], [250, 150], [10, 150]], text: "Total", language: null, category: "table_cell", group: "t0", order: null, ignore: false },
      { id: "t0-c1", level: "block", polygon: [[10, 150], [250, 150], [250, 200], [10, 200]], text: "3.50", language: null, category: "table_cell", group: "t0", order: null, ignore: false },
      { id: "t0-c2", level: "block", polygon: [[250, 150], [500, 150], [500, 200], [250, 200]], text: "4.00", language: null, category: "table_cell", group: "t0", order: null, ignore: true },
    ],
    tables: [
      {
        id: "t0", region_id: "b0", n_rows: 2, n_cols: 2,
        cells: [
          { row: 0, col: 0, row_span: 1, col_span: 2, region_id: "t0-c0" },
          { row: 1, col: 0, row_span: 1, col_span: 1, region_id: "t0-c1" },
          { row: 1, col: 1, row_span: 1, col_span: 1, region_id: "t0-c2" },
        ],
      },
    ],
  };
}

function annView(extra: Partial<AnnotationView> = {}): AnnotationView {
  return {
    id: AID, document_id: DOC, page_index: 0, status: "draft", current_revision: 1, source_job_id: "j".repeat(32),
    created_at: "2026-11-26T10:00:00Z", updated_at: "2026-11-26T10:00:00Z", reviewed_by: null, reviewed_at: null,
    review_comment: null, author_id: OTHER, author_kind: "api_key", filename: null, revision: 1, content: content(), ...extra,
  };
}

function json(body: unknown, status = 200) {
  return new Response(JSON.stringify(body), { status, headers: { "content-type": "application/json" } });
}

type Handler = (method: string, path: string, body: Record<string, unknown>, url: URL) => Response | undefined;

/** Fake API-key server: identity + capabilities + the given handler; everything else 404. */
function server(role: string, handler: Handler) {
  const f = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = new URL(String(input), "http://studio.test");
    const path = url.pathname.replace(/^\/api\/v1/, "");
    const method = (init?.method ?? "GET").toUpperCase();
    const body = init?.body && typeof init.body === "string" ? (JSON.parse(init.body) as Record<string, unknown>) : {};
    if (path === "/me") return json(envelope({ key_id: ME, user_id: null, name: "me", role, auth: "api_key", permissions: PERMS[role] }));
    if (path === "/capabilities") return json(envelope(capabilities));
    const r = handler(method, path, body, url);
    return r ?? json(errorEnvelope("not_found", "not found"), 404);
  });
  return f;
}

function renderAt(path: string, fetchImpl: typeof fetch) {
  window.sessionStorage.setItem(SESSION_KEY, KEY);
  return render(
    <MemoryRouter initialEntries={[path]} future={{ v7_startTransition: true, v7_relativeSplatPath: true }}>
      <AuthProvider fetchImpl={fetchImpl}>
        <AppRoutes />
      </AuthProvider>
    </MemoryRouter>,
  );
}

function callsTo(f: ReturnType<typeof vi.fn>, method: string, path: string) {
  return f.mock.calls.filter((c) => {
    const url = new URL(String(c[0]), "http://studio.test");
    return ((c[1] as RequestInit | undefined)?.method ?? "GET").toUpperCase() === method && url.pathname === `/api/v1${path}`;
  });
}

// ------------------------------------------------------------------ client
describe("annotation client methods", () => {
  it("lists with filters, saves with base_revision and sends CSRF on PUT in session mode", async () => {
    const f = mockFetch([
      { path: "/annotations", body: envelope([], { pagination: { limit: 10, offset: 0, total: 0 } }) },
      { method: "PUT", path: `/annotations/${AID}`, body: envelope(annView({ current_revision: 2, revision: 2 })) },
      { method: "POST", path: `/annotations/${AID}/approve`, body: envelope(annView({ status: "approved" })) },
    ]);
    const session = new ApiClient({ getKey: () => null, getCsrfToken: () => "csrf-123", fetchImpl: f as unknown as typeof fetch });
    await session.listAnnotations({ status: "submitted", document_id: DOC, limit: 10 });
    expect(String(f.mock.calls[0]![0])).toBe(`/api/v1/annotations?status=submitted&document_id=${DOC}&limit=10`);
    expect(headersOf(f.mock.calls[0]!)[CSRF_HEADER]).toBeUndefined(); // GET: no CSRF header

    const c = content();
    const v = await session.saveAnnotation(AID, 1, c, "  fix  ");
    expect(v.current_revision).toBe(2);
    const put = f.mock.calls[1]!;
    expect((put[1] as RequestInit).method).toBe("PUT");
    expect(headersOf(put)[CSRF_HEADER]).toBe("csrf-123");
    expect(headersOf(put).Authorization).toBeUndefined();
    expect(JSON.parse(String((put[1] as RequestInit).body))).toEqual({ base_revision: 1, content: c, comment: "fix" });

    await session.approveAnnotation(AID, 3);
    expect(JSON.parse(String((f.mock.calls[2]![1] as RequestInit).body))).toEqual({ revision: 3 });
  });

  it("API-key mode never sends the CSRF header; export download returns a blob with a sanitized filename", async () => {
    const f = vi.fn(
      async (_i: RequestInfo | URL, _init?: RequestInit) =>
        new Response(new Uint8Array([0x1f, 0x8b, 8, 0]), {
          status: 200,
          headers: { "content-type": "application/gzip", "content-disposition": 'attachment; filename="my ds-0.1.0.tar.gz"', "x-content-sha256": "ab" },
        }),
    );
    const c = new ApiClient({ getKey: () => KEY, getCsrfToken: () => "csrf-123", fetchImpl: f as unknown as typeof fetch });
    const { blob, filename, sha256 } = await c.downloadAnnotationExport("e1");
    expect(blob.size).toBe(4);
    expect(filename).toBe("my_ds-0.1.0.tar.gz");
    expect(sha256).toBe("ab");
    expect(String(f.mock.calls[0]![0])).toBe("/api/v1/annotations/exports/e1/download");
    expect(headersOf(f.mock.calls[0]!).Authorization).toBe(`Bearer ${KEY}`);
    await c.revertAnnotation(AID, 4, 2).catch(() => undefined);
    const h = headersOf(f.mock.calls[1]!);
    expect(h[CSRF_HEADER]).toBeUndefined();
    expect(JSON.parse(String((f.mock.calls[1]![1] as RequestInit).body))).toEqual({ base_revision: 4, restore_revision: 2 });
  });
});

describe("annotation helpers", () => {
  it("builds clockwise clamped rectangles, unique ids and table grids", () => {
    expect(rectPolygon([120, 50], [-5, 900], 100, 800)).toEqual([[0, 50], [100, 50], [100, 800], [0, 800]]);
    expect(newRegionId([{ id: "new-1" }, { id: "new-3" }] as never)).toBe("new-2");
    const g = tableGrid(content().tables[0]!);
    expect(g.map((r) => r.map((c) => [c.regionId, c.colSpan]))).toEqual([[["t0-c0", 2]], [["t0-c1", 1], ["t0-c2", 1]]]);
  });
});

// ------------------------------------------------------------------ list + create
describe("annotation list", () => {
  it("filters by status and offers prefill=empty when there is no OCR result", async () => {
    const user = userEvent.setup();
    const f = server("operator", (method, path, body, url) => {
      if (path === "/annotations" && method === "GET") {
        const items = url.searchParams.get("status") === "approved" ? [] : [annView({ filename: "scan.png" })];
        return json(envelope(items, { pagination: { limit: 25, offset: 0, total: items.length } }));
      }
      if (path === "/documents") {
        return json(envelope([{ id: DOC, filename: "scan.png", mime: "image/png", bytes: 1, sha256: "x", pages: 1, created_at: "", status: "uploaded" }], { pagination: { limit: 100, offset: 0, total: 1 } }));
      }
      if (path === "/annotations" && method === "POST") {
        if (body.prefill === "result") return json(errorEnvelope("result_not_ready", "document has no succeeded OCR job to start from; use prefill=empty"), 409);
        return json(envelope(annView({ id: "e".repeat(32) })), 201);
      }
      if (path === `/annotations/${"e".repeat(32)}`) return json(envelope(annView({ id: "e".repeat(32) })));
      if (path.endsWith("/revisions")) return json(envelope([]));
      return undefined;
    });
    renderAt("/annotation", f as unknown as typeof fetch);
    const table = await screen.findByRole("table", { name: "Annotations" });
    expect(within(table).getByRole("link", { name: "Open annotation of scan.png page 1" })).toBeInTheDocument();
    await user.selectOptions(screen.getByLabelText("Status"), "approved");
    expect(await screen.findByText("No annotations with status approved.")).toBeInTheDocument();

    const form = screen.getByRole("form", { name: "New annotation" });
    await screen.findByRole("option", { name: /scan\.png/ });
    await user.selectOptions(within(form).getByLabelText("Document"), DOC);
    await user.click(within(form).getByRole("button", { name: "Start annotation" }));
    await user.click(await screen.findByRole("button", { name: "Start with an empty page instead" }));
    // Wait for an editor-only landmark first: the list page has an h1 "Annotation" too, and under load
    // findByRole could grab that heading just before navigation unmounts it (reproduced under parallel load).
    expect(await screen.findByRole("region", { name: "Review workflow" })).toBeInTheDocument();
    expect(screen.getByRole("heading", { level: 1, name: "Annotation" })).toBeInTheDocument();
    const posts = callsTo(f, "POST", "/annotations").map((c) => JSON.parse(String((c[1] as RequestInit).body)) as Record<string, unknown>);
    expect(posts).toEqual([
      { document_id: DOC, page_index: 0, prefill: "result" },
      { document_id: DOC, page_index: 0, prefill: "empty" },
    ]);
    // readonly-style gating: operators see no export section
    expect(screen.queryByRole("form", { name: "Create export" })).toBeNull();
  });
});

// ------------------------------------------------------------------ editor
describe("annotation editor", () => {
  function editorServer(role: string, view: AnnotationView, put: (body: Record<string, unknown>) => Response) {
    return server(role, (method, path, body) => {
      if (path === `/annotations/${AID}` && method === "GET") return json(envelope(view));
      if (path === `/annotations/${AID}` && method === "PUT") return put(body);
      if (path === `/annotations/${AID}/revisions`) {
        return json(envelope([{ revision: 1, sha256: "a", bytes: 10, author_id: view.author_id, author_kind: "api_key", created_at: view.created_at, comment: "created", changes: { regions: 5, tables: 1 } }]));
      }
      if (path === `/annotations/${AID}/submit`) return json(envelope({ ...view, status: "submitted" }));
      return undefined;
    });
  }

  it("edits text, shows unsaved changes and saves with base_revision", async () => {
    const user = userEvent.setup();
    let saved: Record<string, unknown> | null = null;
    const f = editorServer("operator", annView(), (body) => {
      saved = body;
      const c = body.content as AnnotationContent;
      return json(envelope(annView({ current_revision: 2, revision: 2, content: c, author_id: ME })));
    });
    renderAt(`/annotation/${AID}`, f as unknown as typeof fetch);
    const list = await screen.findByRole("list", { name: "Region list" });
    expect(screen.getByText("All changes saved")).toBeInTheDocument();
    await user.click(within(list).getByRole("button", { name: /w0.*Helo/ }));
    const text = screen.getByLabelText("Region text");
    await user.clear(text);
    await user.type(text, "Hello");
    expect(screen.getByText("Unsaved changes")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Submit for review" })).toBeDisabled();
    expect(screen.getByText("Save your changes before submitting.")).toBeInTheDocument();
    await user.type(screen.getByLabelText("Revision comment (optional)"), "typo");
    await user.click(screen.getByRole("button", { name: "Save revision" }));
    expect(await screen.findByText("Saved revision 2.")).toBeInTheDocument();
    expect(saved).not.toBeNull();
    const s = saved as unknown as { base_revision: number; comment: string; content: AnnotationContent };
    expect(s.base_revision).toBe(1);
    expect(s.comment).toBe("typo");
    expect(s.content.regions.find((r) => r.id === "w0")?.text).toBe("Hello");
    expect(s.content.tables).toEqual(content().tables);
    expect(screen.getByText("All changes saved")).toBeInTheDocument();
    // The table grid shows spans; table-referenced regions cannot be deleted as plain regions.
    const grid = screen.getByRole("grid", { name: "Table t0" });
    await user.click(within(grid).getByRole("gridcell", { name: /Cell row 1, column 1 \(spans 1×2\): Total/ }));
    expect(screen.getByRole("button", { name: "Delete region" })).toBeDisabled();
    // Submit is now possible.
    await user.click(screen.getByRole("button", { name: "Submit for review" }));
    expect(await screen.findByText("Submitted for review.")).toBeInTheDocument();
    expect(JSON.parse(String((callsTo(f, "POST", `/annotations/${AID}/submit`)[0]![1] as RequestInit).body))).toEqual({ revision: 2 });
  });

  it("explains a 409 on save (changed by someone else) and offers a reload", async () => {
    const user = userEvent.setup();
    const f = editorServer("operator", annView(), () => json(errorEnvelope("conflict", "annotation changed since revision 1 (now 2); reload and retry"), 409));
    renderAt(`/annotation/${AID}`, f as unknown as typeof fetch);
    const list = await screen.findByRole("list", { name: "Region list" });
    await user.click(within(list).getByRole("button", { name: /w0/ }));
    await user.click(screen.getByLabelText("Ignore (illegible / do not care)"));
    await user.click(screen.getByRole("button", { name: "Save revision" }));
    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent("Changed by someone else");
    expect(alert).toHaveTextContent("now 2");
    expect(screen.getByText("Unsaved changes")).toBeInTheDocument();
    await user.click(within(alert).getByRole("button", { name: "Reload latest version" }));
    const dialog = screen.getByRole("alertdialog", { name: "Reload the latest version?" });
    await user.click(within(dialog).getByRole("button", { name: "Discard my edits and reload" }));
    await waitFor(() => expect(screen.getByText("All changes saved")).toBeInTheDocument());
    expect(callsTo(f, "GET", `/annotations/${AID}`).length).toBe(2);
  });

  it("disables Approve with an explanation when you authored the current revision (four-eyes)", async () => {
    const f = editorServer("reviewer", annView({ status: "submitted", author_id: ME }), () => json(envelope(null)));
    renderAt(`/annotation/${AID}`, f as unknown as typeof fetch);
    const approve = await screen.findByRole("button", { name: "Approve" });
    expect(approve).toBeDisabled();
    expect(screen.getByText(/You authored the current revision, so you cannot approve it \(four-eyes rule\)/)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Reject" })).toBeDisabled(); // comment required
  });

  it("enables Approve for a different reviewer; Reject needs a comment", async () => {
    const user = userEvent.setup();
    const f = editorServer("reviewer", annView({ status: "submitted", author_id: OTHER }), () => json(envelope(null)));
    renderAt(`/annotation/${AID}`, f as unknown as typeof fetch);
    expect(await screen.findByRole("button", { name: "Approve" })).toBeEnabled();
    expect(screen.queryByText(/four-eyes rule/)).toBeNull();
    await user.type(screen.getByLabelText("Review comment (required to reject)"), "fix w0");
    expect(screen.getByRole("button", { name: "Reject" })).toBeEnabled();
  });

  function saving() {
    const box: { body: { content: AnnotationContent } | null } = { body: null };
    const f = editorServer("operator", annView(), (body) => {
      box.body = body as unknown as { content: AnnotationContent };
      return json(envelope(annView({ current_revision: 2, revision: 2, content: box.body.content, author_id: ME })));
    });
    return { f, box };
  }

  it("merges a shift-click selection and splits a spanning cell via the table toolbar, then saves the structure", async () => {
    const user = userEvent.setup();
    const { f, box } = saving();
    renderAt(`/annotation/${AID}`, f as unknown as typeof fetch);
    const grid = await screen.findByRole("grid", { name: "Table t0" });
    const tools = screen.getByRole("toolbar", { name: "Table t0 structure tools" });
    expect(within(tools).getByRole("button", { name: "Merge cells" })).toBeDisabled();

    await user.click(within(grid).getByRole("gridcell", { name: /Cell row 2, column 1: 3\.50/ }));
    expect(screen.getByRole("heading", { name: "Region t0-c1 (block)" })).toBeInTheDocument();
    await user.keyboard("{Shift>}");
    await user.click(within(grid).getByRole("gridcell", { name: /Cell row 2, column 2: 4\.00/ }));
    await user.keyboard("{/Shift}");
    expect(screen.getByText(/Selected: rows 2–2, columns 1–2 \(2 cells\)/)).toBeInTheDocument();
    expect(within(grid).getAllByRole("gridcell", { selected: true })).toHaveLength(2);
    // the selected cells are highlighted on the page overlay too
    const overlay = await screen.findByTestId("annotation-overlay");
    expect([...overlay.querySelectorAll('polygon[data-table-selected="true"]')].map((p) => p.getAttribute("data-id"))).toEqual(["t0-c1", "t0-c2"]);
    await user.click(within(tools).getByRole("button", { name: "Merge cells" }));
    expect(screen.getByText(/Merged 2 cells of table t0 into one cell spanning 1×2/)).toBeInTheDocument();
    expect(within(grid).getByRole("gridcell", { name: /Cell row 2, column 1 \(spans 1×2\): 3\.50 4\.00/ })).toBeInTheDocument();
    expect(screen.getByText("Unsaved changes")).toBeInTheDocument();

    // split the header back into two cells
    await user.click(within(grid).getByRole("gridcell", { name: /Cell row 1, column 1 \(spans 1×2\): Total/ }));
    await user.click(within(tools).getByRole("button", { name: "Split cell" }));
    expect(within(grid).getByRole("gridcell", { name: "Cell row 1, column 2: no text" })).toBeInTheDocument();
    expect(screen.queryByRole("list", { name: "Problems that block saving" })).toBeNull();

    await user.click(screen.getByRole("button", { name: "Save revision" }));
    expect(await screen.findByText("Saved revision 2.")).toBeInTheDocument();
    const saved = box.body!.content;
    const cells = [...saved.tables[0]!.cells].sort((a, b) => a.row - b.row || a.col - b.col);
    expect(cells).toEqual([
      { row: 0, col: 0, row_span: 1, col_span: 1, region_id: "t0-c0" },
      { row: 0, col: 1, row_span: 1, col_span: 1, region_id: "new-1" },
      { row: 1, col: 0, row_span: 1, col_span: 2, region_id: "t0-c1" },
    ]);
    expect(saved.regions.find((r) => r.id === "t0-c2")).toBeUndefined();
    expect(saved.regions.find((r) => r.id === "new-1")).toMatchObject({ level: "block", category: "table_cell" });
  });

  it("selects cells with the keyboard (arrows, Shift+arrow, Space) and deletes a column", async () => {
    const user = userEvent.setup();
    const { f } = saving();
    renderAt(`/annotation/${AID}`, f as unknown as typeof fetch);
    const grid = await screen.findByRole("grid", { name: "Table t0" });
    const header = within(grid).getByRole("gridcell", { name: /Cell row 1, column 1/ });
    expect(header).toHaveAttribute("tabindex", "0"); // roving tabindex starts at the first cell
    header.focus();
    await user.keyboard("{ArrowDown}");
    const c10 = within(grid).getByRole("gridcell", { name: /Cell row 2, column 1/ });
    expect(c10).toHaveFocus();
    await user.keyboard(" ");
    expect(c10).toHaveAttribute("aria-selected", "true");
    await user.keyboard("{Shift>}{ArrowRight}{/Shift}");
    expect(within(grid).getByRole("gridcell", { name: /Cell row 2, column 2/ })).toHaveFocus();
    expect(within(grid).getAllByRole("gridcell", { selected: true })).toHaveLength(2);
    await user.keyboard("{ArrowUp}"); // moving without Shift collapses the selection to the header
    expect(header).toHaveFocus();
    expect(within(grid).getAllByRole("gridcell", { selected: true })).toEqual([header]);
    const tools = screen.getByRole("toolbar", { name: "Table t0 structure tools" });
    await user.keyboard("{ArrowDown}{Shift>}{ArrowRight}{/Shift}");
    await user.click(within(tools).getByRole("button", { name: "Insert column right" }));
    expect(screen.getByText(/Table t0: 2 × 3/)).toBeInTheDocument();
    await user.click(within(tools).getByRole("button", { name: "Delete selected columns" }));
    expect(screen.getByText(/Table t0: 2 × 2/)).toBeInTheDocument();
    expect(screen.queryByRole("list", { name: "Problems that block saving" })).toBeNull();
  });

  it("creates a 2x3 table from a block region and deletes a table after confirmation", async () => {
    const user = userEvent.setup();
    const { f, box } = saving();
    renderAt(`/annotation/${AID}`, f as unknown as typeof fetch);
    const list = await screen.findByRole("list", { name: "Region list" });
    // b0 already holds table t0: no "create table" for it; delete t0 first, then reuse b0
    await user.click(within(list).getByRole("button", { name: /^block\s*b0/ }));
    expect(screen.queryByRole("button", { name: "Create table from this region" })).toBeNull();
    await user.click(within(screen.getByRole("toolbar", { name: "Table t0 structure tools" })).getByRole("button", { name: "Delete table" }));
    const dialog = screen.getByRole("alertdialog", { name: "Delete table t0?" });
    await user.click(within(dialog).getByRole("button", { name: "Delete table" }));
    expect(screen.getByText("No tables on this page.")).toBeInTheDocument();
    await user.click(within(list).getByRole("button", { name: /^block\s*b0/ }));
    await user.clear(screen.getByLabelText("Table columns"));
    await user.type(screen.getByLabelText("Table columns"), "3");
    await user.click(screen.getByRole("button", { name: "Create table from this region" }));
    expect(screen.getByText(/Created table t0 \(2 × 3\) on region b0/)).toBeInTheDocument();
    const grid = screen.getByRole("grid", { name: "Table t0" });
    expect(within(grid).getAllByRole("gridcell")).toHaveLength(6);
    await user.click(screen.getByRole("button", { name: "Save revision" }));
    expect(await screen.findByText("Saved revision 2.")).toBeInTheDocument();
    const saved = box.body!.content;
    expect(saved.tables).toHaveLength(1);
    expect(saved.tables[0]).toMatchObject({ id: "t0", region_id: "b0", n_rows: 2, n_cols: 3 });
    expect(saved.regions.some((r) => r.id.startsWith("t0-c"))).toBe(false); // old cell regions were deleted
  });

  it("shows client-side validation problems and blocks Save until they are fixed", async () => {
    const user = userEvent.setup();
    const { f } = saving();
    renderAt(`/annotation/${AID}`, f as unknown as typeof fetch);
    const list = await screen.findByRole("list", { name: "Region list" });
    await user.click(within(list).getByRole("button", { name: /w0/ }));
    for (const i of [2, 3]) {
      for (const [axis, v] of [["x", "20"], ["y", "20"]] as const) {
        fireEvent.change(screen.getByLabelText(`Vertex ${i} ${axis}`), { target: { value: v } });
      }
    }
    const problems = screen.getByRole("list", { name: "Problems that block saving" });
    expect(problems).toHaveTextContent("region w0: polygon has (almost) zero area");
    expect(screen.getByRole("button", { name: "Save revision" })).toBeDisabled();
    expect(callsTo(f, "PUT", `/annotations/${AID}`)).toHaveLength(0);
  });

  it("shows the server's 422 message when the server rejects a save", async () => {
    const user = userEvent.setup();
    const f = editorServer("operator", annView(), () => json(errorEnvelope("validation_failed", "invalid annotation: table t0: cells overlap at (0,1)"), 422));
    renderAt(`/annotation/${AID}`, f as unknown as typeof fetch);
    const list = await screen.findByRole("list", { name: "Region list" });
    await user.click(within(list).getByRole("button", { name: /w0/ }));
    await user.click(screen.getByLabelText("Ignore (illegible / do not care)"));
    await user.click(screen.getByRole("button", { name: "Save revision" }));
    expect(await screen.findByText(/cells overlap at \(0,1\)/)).toBeInTheDocument();
    expect(screen.getByText("Unsaved changes")).toBeInTheDocument();
  });
});

// ------------------------------------------------------------------ navigation guard (data router)
describe("unsaved-changes navigation guard", () => {
  function renderDataRouter(fetchImpl: typeof fetch) {
    window.sessionStorage.setItem(SESSION_KEY, KEY);
    const router = createMemoryRouter(APP_ROUTE_OBJECTS, { initialEntries: [`/annotation/${AID}`], future: ROUTER_FUTURE });
    render(
      <AuthProvider fetchImpl={fetchImpl}>
        <RouterProvider router={router} future={{ v7_startTransition: true }} />
      </AuthProvider>,
    );
    return router;
  }
  function guardServer() {
    return server("operator", (method, path) => {
      if (path === `/annotations/${AID}` && method === "GET") return json(envelope(annView()));
      if (path === `/annotations/${AID}` && method === "PUT") return json(envelope(annView({ current_revision: 2, revision: 2, author_id: ME })));
      if (path === `/annotations/${AID}/revisions`) return json(envelope([]));
      if (path === "/annotations" && method === "GET") return json(envelope([], { pagination: { limit: 25, offset: 0, total: 0 } }));
      if (path === "/documents") return json(envelope([], { pagination: { limit: 100, offset: 0, total: 0 } }));
      return undefined;
    });
  }

  it("asks before leaving the editor through an in-app link with unsaved edits; Cancel stays, confirm leaves", async () => {
    const user = userEvent.setup();
    const router = renderDataRouter(guardServer() as unknown as typeof fetch);
    await screen.findByRole("list", { name: "Region list" });
    // no edits: navigation is not blocked
    await user.click(screen.getByRole("link", { name: "All annotations" }));
    await waitFor(() => expect(router.state.location.pathname).toBe("/annotation"));
    await act(() => router.navigate(`/annotation/${AID}`));
    await user.click(within(await screen.findByRole("list", { name: "Region list" })).getByRole("button", { name: /w0/ }));
    await user.click(screen.getByLabelText("Ignore (illegible / do not care)"));
    expect(screen.getByText("Unsaved changes")).toBeInTheDocument();

    await user.click(screen.getByRole("link", { name: "All annotations" }));
    const dialog = await screen.findByRole("alertdialog", { name: "Leave without saving?" });
    await user.click(within(dialog).getByRole("button", { name: "Cancel" }));
    expect(screen.queryByRole("alertdialog")).toBeNull();
    expect(router.state.location.pathname).toBe(`/annotation/${AID}`);
    expect(screen.getByText("Unsaved changes")).toBeInTheDocument();

    // browser back/forward inside the app is guarded too
    await act(() => router.navigate("/documents"));
    expect(await screen.findByRole("alertdialog", { name: "Leave without saving?" })).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Discard changes and leave" }));
    await waitFor(() => expect(router.state.location.pathname).toBe("/documents"));
  });

  it("does not ask after the edits were saved", async () => {
    const user = userEvent.setup();
    const router = renderDataRouter(guardServer() as unknown as typeof fetch);
    const list = await screen.findByRole("list", { name: "Region list" });
    await user.click(within(list).getByRole("button", { name: /w0/ }));
    await user.click(screen.getByLabelText("Ignore (illegible / do not care)"));
    await user.click(screen.getByRole("button", { name: "Save revision" }));
    expect(await screen.findByText("Saved revision 2.")).toBeInTheDocument();
    await user.click(screen.getByRole("link", { name: "All annotations" }));
    await waitFor(() => expect(router.state.location.pathname).toBe("/annotation"));
    expect(screen.queryByRole("alertdialog")).toBeNull();
  });
});

// ------------------------------------------------------------------ exports
describe("annotation exports (admin)", () => {
  function exp(extra: Partial<AnnotationExport>): AnnotationExport {
    return {
      id: "x".repeat(32), status: "running", dataset_id: "my-ds", dataset_version: "0.1.0", split: "test", created_by: ME,
      created_at: "2026-11-26T10:00:00Z", finished_at: null, error: null, pages: null, archive_sha256: null, archive_bytes: null,
      validation: null, annotations: 1, documents: 1, ...extra,
    };
  }

  it("polls until finished and shows the validation summary with the UNVERIFIED license", async () => {
    const user = userEvent.setup();
    let calls = 0;
    const done = exp({
      status: "succeeded", finished_at: "2026-11-26T10:00:05Z", pages: 1, archive_sha256: "c".repeat(64), archive_bytes: 2048,
      validation: { structure_ok: true, license_blocked: true, errors: [], stats: { records: 1 } },
    });
    const f = server("admin", (method, path, body) => {
      if (path === "/annotations" && method === "GET") return json(envelope([], { pagination: { limit: 25, offset: 0, total: 0 } }));
      if (path === "/documents") return json(envelope([], { pagination: { limit: 100, offset: 0, total: 0 } }));
      if (path === "/annotations/exports" && method === "GET") {
        calls++;
        return json(envelope(calls === 1 ? [] : calls === 2 ? [exp({})] : [done]));
      }
      if (path === "/annotations/exports" && method === "POST") return json(envelope(exp({ status: "queued", dataset_id: String(body.dataset_id) })), 202);
      return undefined;
    });
    renderAt("/annotation", f as unknown as typeof fetch);
    const form = await screen.findByRole("form", { name: "Create export" });
    expect(await screen.findByText("No exports yet.")).toBeInTheDocument();
    const create = within(form).getByRole("button", { name: "Create export" });
    await user.type(within(form).getByLabelText("Dataset id"), "My DS");
    expect(create).toBeDisabled(); // uppercase / space are not allowed
    await user.clear(within(form).getByLabelText("Dataset id"));
    await user.type(within(form).getByLabelText("Dataset id"), "my-ds");
    await user.click(create);
    expect(await screen.findByText("Export my-ds 0.1.0 queued.")).toBeInTheDocument();
    expect(JSON.parse(String((callsTo(f, "POST", "/annotations/exports")[0]![1] as RequestInit).body))).toEqual({ dataset_id: "my-ds", version: "0.1.0", split: "test" });
    expect(await screen.findByText(/Building and validating the archive/)).toBeInTheDocument();
    const item = await screen.findByRole("listitem", { name: "Export my-ds 0.1.0" }, { timeout: 4000 });
    await waitFor(() => expect(within(item).getByText("succeeded")).toBeInTheDocument(), { timeout: 4000 });
    expect(within(item).getByRole("note", { name: "License status" })).toHaveTextContent(LICENSE_UNVERIFIED_TEXT);
    expect(within(item).getByText("valid")).toBeInTheDocument();
    expect(within(item).getByRole("button", { name: "Download my-ds 0.1.0" })).toBeInTheDocument();
    await user.click(within(item).getByRole("button", { name: "Delete export my-ds 0.1.0" }));
    expect(screen.getByRole("alertdialog", { name: "Delete export?" })).toBeInTheDocument();
  });

  it("shows a failed export with its validation errors", async () => {
    const f = server("admin", (method, path) => {
      if (path === "/annotations" && method === "GET") return json(envelope([], { pagination: { limit: 25, offset: 0, total: 0 } }));
      if (path === "/documents") return json(envelope([], { pagination: { limit: 100, offset: 0, total: 0 } }));
      if (path === "/annotations/exports") {
        return json(envelope([exp({ status: "failed", error: "exported dataset failed validation: bad_polygon", validation: { structure_ok: false, license_blocked: true, errors: [{ code: "bad_polygon", message: "polygon outside image" }], stats: {} } })]));
      }
      return undefined;
    });
    renderAt("/annotation", f as unknown as typeof fetch);
    const item = await screen.findByRole("listitem", { name: "Export my-ds 0.1.0" });
    expect(within(item).getByText("failed")).toBeInTheDocument();
    expect(within(item).getByText("invalid")).toBeInTheDocument();
    expect(within(item).getByText(/polygon outside image/)).toBeInTheDocument();
    expect(within(item).queryByRole("button", { name: /^Download/ })).toBeNull();
  });
});
