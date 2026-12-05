import { describe, expect, it, vi } from "vitest";
import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { AuthProvider } from "../lib/auth";
import { AppRoutes } from "../App";
import { ApiClient } from "../api/client";
import { envelope, errorEnvelope, mockFetch } from "./fetchMock";

const KEY = "sk_strata_JOBSKEY_00000000000000000000000000000000";

const capabilities = {
  api_version: "v1", export_formats: ["json"], input_mime_types: ["image/png"],
  limits: {
    max_upload_bytes: 1, max_pixels: 1, max_side: 1, min_side: 1, max_pdf_pages: 1, pdf_dpi: 1,
    preview_max_bytes: 1, preview_max_pages: 1, max_queue: 1, job_timeout_s: 1, rate_limit_per_minute: 1,
  },
  languages: [], backend: { requested: "cpu", selected: "cpu", reason: "t" }, features: {},
  profiles: [
    { name: "fast", description: "High volume.", default: false, settings: {} },
    { name: "balanced", description: "Default.", default: true, settings: {} },
    { name: "accurate", description: "Quality-critical.", default: false, settings: {} },
  ],
};

function job(id: string, status: string, extra: Record<string, unknown> = {}) {
  return {
    id, document_id: "d".repeat(32), status, error: status === "failed" ? { code: "timeout", message: "too slow" } : null,
    created_at: "2026-12-04T10:00:00Z", started_at: "2026-12-04T10:00:01Z", finished_at: "2026-12-04T10:00:05Z",
    progress: { stage: status, fraction: 1 }, cancel_requested: false, result_available: status === "partial",
    idempotency_key: null, profile: "balanced", attempts: 1, ...extra,
  };
}

function server(permissions: string[]) {
  const retried: string[] = [];
  const f = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = new URL(String(input), "http://studio.test");
    const path = url.pathname.replace(/^\/api\/v1/, "");
    const body = (x: unknown, meta: Record<string, unknown> = {}, status = 200) =>
      new Response(JSON.stringify(envelope(x, meta)), { status, headers: { "content-type": "application/json" } });
    if (path === "/me") return body({ key_id: "k".repeat(32), user_id: null, name: "ops", role: "operator", auth: "api_key", permissions });
    if (path === "/capabilities") return body(capabilities);
    if (path === "/ocr/jobs") {
      return body([job("a".repeat(32), "partial", { profile: "accurate" }), job("b".repeat(32), "succeeded")],
        { pagination: { limit: 25, offset: 0, total: 2 } });
    }
    const m = path.match(/^\/ocr\/jobs\/(\w+)\/retry$/);
    if (m && init?.method === "POST") {
      retried.push(m[1]!);
      return body(job(m[1]!, "queued", { attempts: 2 }), {}, 202);
    }
    return new Response(JSON.stringify(errorEnvelope("not_found", "not found")), { status: 404 });
  });
  return { f, retried };
}

function renderJobs(f: typeof fetch) {
  window.sessionStorage.setItem("strataocr.studio.apiKey", KEY);
  return render(
    <AuthProvider fetchImpl={f}>
      <MemoryRouter initialEntries={["/jobs"]} future={{ v7_startTransition: true, v7_relativeSplatPath: true }}>
        <AppRoutes />
      </MemoryRouter>
    </AuthProvider>,
  );
}

describe("Jobs page: partial jobs, profiles and retry (REQ-BAT-001, spec §14.2)", () => {
  it("shows the profile and offers Retry only for retryable jobs, to writers", async () => {
    const { f, retried } = server(["jobs:read", "jobs:write"]);
    renderJobs(f as unknown as typeof fetch);
    const partialRow = (await screen.findByText("a".repeat(32))).closest("tr")!;
    expect(within(partialRow).getByText("partial")).toBeInTheDocument();
    expect(within(partialRow).getByText("accurate")).toBeInTheDocument();
    const doneRow = screen.getByText("b".repeat(32)).closest("tr")!;
    expect(within(doneRow).queryByRole("button", { name: /retry/i })).toBeNull();
    await userEvent.click(within(partialRow).getByRole("button", { name: `Retry job ${"a".repeat(32)}` }));
    expect(await screen.findByText(/queued again \(attempt 2\)/)).toBeInTheDocument();
    expect(retried).toEqual(["a".repeat(32)]);
  });

  it("hides Retry from read-only users", async () => {
    const { f } = server(["jobs:read"]);
    renderJobs(f as unknown as typeof fetch);
    await screen.findByText("a".repeat(32));
    expect(screen.queryByRole("button", { name: /retry/i })).toBeNull();
  });
});

describe("ApiClient profiles and retry", () => {
  it("sends the profile only when chosen, and retries with POST", async () => {
    const f = mockFetch([
      { method: "POST", path: "/ocr/jobs", status: 202, body: envelope({ id: "j1", status: "queued" }) },
      { method: "POST", path: "/ocr/jobs", status: 202, body: envelope({ id: "j2", status: "queued" }) },
      { method: "POST", path: "/ocr/jobs/j1/retry", status: 202, body: envelope({ id: "j1", status: "queued", attempts: 2 }) },
    ]);
    const c = new ApiClient({ getKey: () => KEY, fetchImpl: f });
    await c.createJob("doc-1", "k1");
    await c.createJob("doc-1", "k2", "accurate");
    expect((f.mock.calls[0]![1] as RequestInit).body).toBe(JSON.stringify({ document_id: "doc-1" }));
    expect((f.mock.calls[1]![1] as RequestInit).body).toBe(JSON.stringify({ document_id: "doc-1", profile: "accurate" }));
    expect((await c.retryJob("j1")).attempts).toBe(2);
    expect((f.mock.calls[2]![1] as RequestInit).method).toBe("POST");
  });
});
