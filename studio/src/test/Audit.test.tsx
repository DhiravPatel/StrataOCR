import { describe, expect, it, vi } from "vitest";
import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { AuthProvider } from "../lib/auth";
import { AppRoutes } from "../App";
import { localToIso } from "../pages/Audit";
import { envelope, errorEnvelope } from "./fetchMock";

const KEY = "sk_strata_AUDITKEY_000000000000000000000000000000";
const ACTOR = "d".repeat(32);

const capabilities = {
  api_version: "v1", export_formats: ["json"], input_mime_types: ["image/png"],
  limits: {
    max_upload_bytes: 1, max_pixels: 1, max_side: 1, min_side: 1, max_pdf_pages: 1, pdf_dpi: 1,
    preview_max_bytes: 1, preview_max_pages: 1, max_queue: 1, job_timeout_s: 1, rate_limit_per_minute: 1,
  },
  languages: [], backend: { requested: "cpu", selected: "cpu", reason: "t" }, features: {},
};

const EVENTS = [
  {
    id: 3, ts: "2026-11-26T10:00:00.000+00:00", key_id: null, user_id: ACTOR, username: "alice", key_name: null,
    action: "auth.password_change", target: ACTOR, request_id: "rid-3", detail: { sessions_revoked: 1 },
  },
  {
    id: 2, ts: "2026-11-26T09:00:00.000+00:00", key_id: "e".repeat(32), user_id: null, username: null, key_name: "ops",
    action: "user.create", target: "<img src=x onerror=alert(1)>", request_id: "rid-2", detail: { username: "<b>bob</b>", role: "readonly" },
  },
];

function server(permissions: string[]) {
  const f = vi.fn(async (input: RequestInfo | URL) => {
    const url = new URL(String(input), "http://studio.test");
    const path = url.pathname.replace(/^\/api\/v1/, "");
    const body = (x: unknown, meta: Record<string, unknown> = {}) =>
      new Response(JSON.stringify(envelope(x, meta)), { status: 200, headers: { "content-type": "application/json" } });
    if (path === "/me") return body({ key_id: "k".repeat(32), user_id: null, name: "ops", role: "admin", auth: "api_key", permissions });
    if (path === "/capabilities") return body(capabilities);
    if (path === "/audit") {
      const offset = Number(url.searchParams.get("offset") ?? 0);
      return body(offset === 0 ? EVENTS : [], { pagination: { limit: 50, offset, total: 120 } });
    }
    return new Response(JSON.stringify(errorEnvelope("not_found", "not found")), { status: 404 });
  });
  return f;
}

function renderAudit(f: typeof fetch) {
  window.sessionStorage.setItem("strataocr.studio.apiKey", KEY);
  return render(
    <AuthProvider fetchImpl={f}>
      <MemoryRouter initialEntries={["/audit"]} future={{ v7_startTransition: true, v7_relativeSplatPath: true }}>
        <AppRoutes />
      </MemoryRouter>
    </AuthProvider>,
  );
}

const auditUrls = (f: ReturnType<typeof server>) => f.mock.calls.map((c) => String(c[0])).filter((u) => u.startsWith("/api/v1/audit"));

describe("audit page", () => {
  it("lists events safely (text, not HTML) with compact detail JSON and a nav entry", async () => {
    const f = server(["capabilities:read", "audit:read"]);
    const { container } = renderAudit(f as unknown as typeof fetch);
    expect(await screen.findByRole("heading", { level: 1, name: "Audit log" })).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Audit log" })).toBeInTheDocument();
    const table = await screen.findByRole("table", { name: "Audit events" });
    expect(within(table).getByText("auth.password_change")).toBeInTheDocument();
    expect(within(table).getByText("alice")).toBeInTheDocument();
    expect(within(table).getByText("key ops")).toBeInTheDocument();
    expect(within(table).getByText('{"sessions_revoked":1}')).toBeInTheDocument();
    // hostile strings are rendered as text
    expect(within(table).getByText("<img src=x onerror=alert(1)>")).toBeInTheDocument();
    expect(within(table).getByText('{"username":"<b>bob</b>","role":"readonly"}')).toBeInTheDocument();
    expect(container.querySelector("table img, table b")).toBeNull();
    expect(screen.getByText(/Page 1 of 3 · 120 total/)).toBeInTheDocument();
    expect(auditUrls(f)[0]).toBe("/api/v1/audit?limit=50&offset=0");
  });

  it("applies action, actor and time filters and paginates", async () => {
    const f = server(["capabilities:read", "audit:read"]);
    renderAudit(f as unknown as typeof fetch);
    await screen.findByRole("table", { name: "Audit events" });
    await userEvent.selectOptions(screen.getByLabelText("Action"), "auth");
    await userEvent.type(screen.getByLabelText("Actor id"), ACTOR.toUpperCase());
    const since = screen.getByLabelText("From (local time)") as HTMLInputElement;
    await userEvent.clear(since);
    await userEvent.type(since, "2026-11-01T08:30");
    await userEvent.click(screen.getByRole("button", { name: "Apply filters" }));
    const expectedSince = encodeURIComponent(localToIso("2026-11-01T08:30")!);
    await vi.waitFor(() =>
      expect(auditUrls(f).at(-1)).toBe(`/api/v1/audit?limit=50&offset=0&action=auth&actor=${ACTOR}&since=${expectedSince}`),
    );

    await userEvent.click(screen.getByRole("button", { name: "Next" }));
    await vi.waitFor(() => expect(auditUrls(f).at(-1)).toContain("offset=50&action=auth"));

    await userEvent.click(screen.getByRole("button", { name: "Reset" }));
    await vi.waitFor(() => expect(auditUrls(f).at(-1)).toBe("/api/v1/audit?limit=50&offset=0"));
  });

  it("rejects an invalid actor id without calling the API", async () => {
    const f = server(["capabilities:read", "audit:read"]);
    renderAudit(f as unknown as typeof fetch);
    await screen.findByRole("table", { name: "Audit events" });
    const before = auditUrls(f).length;
    await userEvent.type(screen.getByLabelText("Actor id"), "not-an-id");
    await userEvent.click(screen.getByRole("button", { name: "Apply filters" }));
    expect(await screen.findByText(/Actor must be a 32-character hexadecimal/)).toBeInTheDocument();
    expect(auditUrls(f).length).toBe(before);
  });

  it("is hidden without audit:read", async () => {
    const f = server(["capabilities:read"]);
    renderAudit(f as unknown as typeof fetch);
    expect(await screen.findByRole("heading", { level: 1, name: "Audit log" })).toBeInTheDocument();
    expect(screen.getByText(/requires the/)).toBeInTheDocument();
    expect(screen.queryByRole("link", { name: "Audit log" })).toBeNull();
    expect(auditUrls(f)).toEqual([]);
  });
});
