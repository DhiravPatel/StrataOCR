import { describe, expect, it, vi } from "vitest";
import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { AuthProvider } from "../lib/auth";
import { AppRoutes } from "../App";
import { envelope, errorEnvelope, headersOf } from "./fetchMock";

const CSRF = "csrf-users-test-token-000000000000";
const ADMIN_ID = "a".repeat(32);
const BOB_ID = "b".repeat(32);
const ONE_TIME = "Gen3rated-0neTime-Pw_xyz";

function user(id: string, username: string, role: string, extra: Record<string, unknown> = {}): Record<string, unknown> {
  return {
    id, username, display_name: username, role, created_at: "2026-11-01T00:00:00Z", password_changed_at: null,
    disabled_at: null, last_login_at: null, locked_until: null, active: true, ...extra,
  };
}

function json(body: unknown, status = 200) {
  return new Response(JSON.stringify(body), { status, headers: { "content-type": "application/json" } });
}

const capabilities = {
  api_version: "v1", export_formats: ["json"], input_mime_types: ["image/png"],
  limits: {
    max_upload_bytes: 1, max_pixels: 1, max_side: 1, min_side: 1, max_pdf_pages: 1, pdf_dpi: 1,
    preview_max_bytes: 1, preview_max_pages: 1, max_queue: 1, job_timeout_s: 1, rate_limit_per_minute: 1,
  },
  languages: [], backend: { requested: "cpu", selected: "cpu", reason: "t" }, features: {},
};

function adminServer() {
  const users = [user(ADMIN_ID, "root", "admin"), user(BOB_ID, "bob", "operator")];
  const f = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = new URL(String(input), "http://studio.test");
    const path = url.pathname.replace(/^\/api\/v1/, "");
    const method = (init?.method ?? "GET").toUpperCase();
    const h = (init?.headers ?? {}) as Record<string, string>;
    if (method !== "GET" && h["X-CSRF-Token"] !== CSRF) return json(errorEnvelope("csrf_failed", "missing or invalid CSRF token"), 403);
    const body = init?.body ? (JSON.parse(String(init.body)) as Record<string, unknown>) : {};
    if (path === "/auth/session") return json(envelope({ user: users[0], csrf_token: CSRF, expires_at: "2026-11-27T00:00:00Z", idle_timeout_s: 1800 }));
    if (path === "/me") {
      return json(envelope({ key_id: null, user_id: ADMIN_ID, name: "root", role: "admin", auth: "session", permissions: ["capabilities:read", "users:manage", "audit:read", "keys:manage"] }));
    }
    if (path === "/capabilities") return json(envelope(capabilities));
    if (path === "/admin/keys") return json(envelope([]));
    if (path === "/admin/users" && method === "GET") return json(envelope(users));
    if (path === "/admin/users" && method === "POST") {
      const u = user("c".repeat(32), String(body.username), String(body.role));
      users.push(u);
      return json(envelope(body.password ? u : { ...u, password: ONE_TIME, warning: "share this one-time password securely; it is shown only once" }), 201);
    }
    if (path === `/admin/users/${BOB_ID}` && method === "PATCH") {
      if (body.role === "readonly") return json(errorEnvelope("conflict", "this would leave the workspace without an active admin"), 409);
      if (body.disabled === true) users[1] = { ...users[1]!, disabled_at: "2026-11-26T00:00:00Z", active: false };
      return json(envelope(users[1]));
    }
    if (path === `/admin/users/${BOB_ID}/password`) {
      return json(envelope({ ...users[1], sessions_revoked: 1, password: "R3set-0neTime-Pw_abc", warning: "share this one-time password securely; it is shown only once" }));
    }
    return json(errorEnvelope("not_found", "not found"), 404);
  });
  return f;
}

function renderSettings(f: typeof fetch) {
  return render(
    <AuthProvider fetchImpl={f}>
      <MemoryRouter initialEntries={["/settings"]} future={{ v7_startTransition: true, v7_relativeSplatPath: true }}>
        <AppRoutes />
      </MemoryRouter>
    </AuthProvider>,
  );
}

describe("users management", () => {
  it("creates a user and shows the generated one-time password exactly once with a copy button", async () => {
    const f = adminServer();
    renderSettings(f as unknown as typeof fetch);
    const form = await screen.findByRole("form", { name: "Create user" });
    await userEvent.type(within(form).getByLabelText("Username"), "Carol");
    await userEvent.selectOptions(within(form).getByLabelText("Role"), "reviewer");
    await userEvent.click(within(form).getByRole("button", { name: "Create user" }));

    const panel = await screen.findByText(/one-time password shown once/);
    const alert = panel.closest("[role=alert]") as HTMLElement;
    expect(alert).toHaveTextContent("“carol” created");
    expect(alert).toHaveTextContent("shown only once");
    expect(within(alert).getByLabelText("One-time password")).toHaveValue(ONE_TIME);
    expect(within(alert).getByRole("button", { name: "Copy" })).toBeInTheDocument();

    const post = f.mock.calls.find((c) => String(c[0]) === "/api/v1/admin/users" && (c[1] as RequestInit).method === "POST")!;
    expect(JSON.parse(String((post[1] as RequestInit).body))).toEqual({ username: "carol", role: "reviewer" });
    expect(headersOf(post)["X-CSRF-Token"]).toBe(CSRF);
    // never persisted
    expect(JSON.stringify({ ...window.sessionStorage, ...window.localStorage })).not.toContain(ONE_TIME);
    expect(await screen.findAllByRole("cell", { name: "carol" })).toHaveLength(2); // username + display name

    await userEvent.click(within(alert).getByRole("button", { name: "I have shared it — hide" }));
    expect(screen.queryByDisplayValue(ONE_TIME)).toBeNull();
    expect(screen.queryByText(ONE_TIME)).toBeNull();
  });

  it("validates the username client-side and clears an entered initial password", async () => {
    const f = adminServer();
    renderSettings(f as unknown as typeof fetch);
    const form = await screen.findByRole("form", { name: "Create user" });
    await userEvent.type(within(form).getByLabelText("Username"), "x");
    await userEvent.type(within(form).getByLabelText("Initial password (optional)"), "short");
    await userEvent.click(within(form).getByRole("button", { name: "Create user" }));
    expect(await screen.findByText(/Username: 2–64 characters/)).toBeInTheDocument();
    expect(within(form).getByLabelText("Initial password (optional)")).toHaveValue("");
    expect(f.mock.calls.some((c) => (c[1] as RequestInit | undefined)?.method === "POST")).toBe(false);
  });

  it("confirms role changes and shows the server's last-admin conflict message", async () => {
    const f = adminServer();
    renderSettings(f as unknown as typeof fetch);
    const select = await screen.findByLabelText("Role for bob");
    // your own role cannot be changed from the UI
    expect(screen.getByLabelText("Role for root")).toBeDisabled();
    expect(screen.queryByRole("button", { name: "Disable user root" })).toBeNull();

    await userEvent.selectOptions(select, "readonly");
    const dialog = await screen.findByRole("alertdialog", { name: "Change role?" });
    expect(f.mock.calls.some((c) => (c[1] as RequestInit | undefined)?.method === "PATCH")).toBe(false);
    await userEvent.click(within(dialog).getByRole("button", { name: "Change role" }));
    expect(await within(dialog).findByText(/without an active admin/)).toBeInTheDocument();
    expect(within(dialog).getByText(/code: conflict · HTTP 409/)).toBeInTheDocument();
    await userEvent.click(within(dialog).getByRole("button", { name: "Cancel" }));
    expect(screen.getByLabelText("Role for bob")).toHaveValue("operator");
  });

  it("disables a user after confirmation and resets a password with a one-time password", async () => {
    const f = adminServer();
    renderSettings(f as unknown as typeof fetch);
    await userEvent.click(await screen.findByRole("button", { name: "Disable user bob" }));
    const dialog = screen.getByRole("alertdialog", { name: "Disable user?" });
    await userEvent.click(within(dialog).getByRole("button", { name: "Disable" }));
    expect(await screen.findByText(/bob disabled/)).toBeInTheDocument();
    const patch = f.mock.calls.find((c) => (c[1] as RequestInit | undefined)?.method === "PATCH")!;
    expect(JSON.parse(String((patch[1] as RequestInit).body))).toEqual({ disabled: true });
    expect(await screen.findByRole("button", { name: "Enable user bob" })).toBeInTheDocument();

    await userEvent.click(screen.getByRole("button", { name: "Reset password for bob" }));
    const reset = screen.getByRole("alertdialog", { name: "Reset password?" });
    await userEvent.click(within(reset).getByRole("button", { name: "Reset password" }));
    expect(await screen.findByDisplayValue("R3set-0neTime-Pw_abc")).toBeInTheDocument();
    expect(screen.getByText(/1 session\(s\) signed out/)).toBeInTheDocument();
  });

  it("hides user management without users:manage", async () => {
    const f = vi.fn(async (input: RequestInfo | URL) => {
      const path = String(input);
      if (path === "/api/v1/auth/session") return json(envelope({ user: user(BOB_ID, "bob", "operator"), csrf_token: CSRF, expires_at: "x", idle_timeout_s: 60 }));
      if (path === "/api/v1/me") return json(envelope({ key_id: null, user_id: BOB_ID, name: "bob", role: "operator", auth: "session", permissions: ["capabilities:read"] }));
      if (path === "/api/v1/capabilities") return json(envelope(capabilities));
      return json(errorEnvelope("forbidden", "role 'operator' is not allowed to perform this action"), 403);
    });
    renderSettings(f as unknown as typeof fetch);
    expect(await screen.findByRole("heading", { name: "Your account" })).toBeInTheDocument();
    expect(screen.queryByRole("form", { name: "Create user" })).toBeNull();
    expect(screen.queryByRole("link", { name: "Audit log" })).toBeNull();
  });
});
