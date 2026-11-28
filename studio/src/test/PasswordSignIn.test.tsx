import { describe, expect, it, vi } from "vitest";
import { act, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { AuthProvider, SESSION_KEY } from "../lib/auth";
import { AppRoutes } from "../App";
import { envelope, errorEnvelope, headersOf } from "./fetchMock";

const CSRF = "csrf-AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA";
const PASSWORD = "correct horse battery staple";
const USER = {
  id: "a".repeat(32), username: "alice", display_name: "Alice", role: "operator", created_at: "2026-11-01T00:00:00Z",
  password_changed_at: null, disabled_at: null, last_login_at: null, locked_until: null, active: true,
};
const capabilities = {
  api_version: "v1", export_formats: ["json"], input_mime_types: ["image/png"],
  limits: {
    max_upload_bytes: 1, max_pixels: 1, max_side: 1, min_side: 1, max_pdf_pages: 1, pdf_dpi: 1,
    preview_max_bytes: 1, preview_max_pages: 1, max_queue: 1, job_timeout_s: 1, rate_limit_per_minute: 1,
  },
  languages: [], backend: { requested: "cpu", selected: "cpu", reason: "t" }, features: {},
};

function json(body: unknown, status = 200, headers: Record<string, string> = {}) {
  return new Response(JSON.stringify(body), { status, headers: { "content-type": "application/json", ...headers } });
}

/** A tiny in-memory server: a "cookie" flag stands in for the HttpOnly session cookie. */
function server(opts: { signedIn?: boolean; loginStatus?: number; retryAfter?: string } = {}) {
  const st = { cookie: opts.signedIn ?? false, expired: false };
  const f = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const path = new URL(String(input), "http://studio.test").pathname.replace(/^\/api\/v1/, "");
    const method = (init?.method ?? "GET").toUpperCase();
    const h = (init?.headers ?? {}) as Record<string, string>;
    const session = { user: USER, csrf_token: CSRF, expires_at: "2026-11-27T00:00:00Z", idle_timeout_s: 1800 };
    if (method === "POST" && path === "/auth/login") {
      if (opts.loginStatus === 429) {
        return json(errorEnvelope("rate_limited", "too many failed authentication attempts"), 429, { "retry-after": opts.retryAfter ?? "9" });
      }
      const body = JSON.parse(String(init?.body)) as { username: string; password: string };
      if (body.username !== "alice" || body.password !== PASSWORD) return json(errorEnvelope("unauthorized", "invalid username or password", "rid-login"), 401);
      st.cookie = true;
      return json(envelope(session));
    }
    if (!st.cookie || st.expired) return json(errorEnvelope("unauthorized", "session expired or signed out; sign in again"), 401);
    if (method !== "GET" && h["X-CSRF-Token"] !== CSRF) return json(errorEnvelope("csrf_failed", "missing or invalid CSRF token"), 403);
    if (path === "/auth/session") return json(envelope(session));
    if (path === "/auth/logout") {
      st.cookie = false;
      return json(envelope({ signed_out: true }));
    }
    if (path === "/me") {
      return json(envelope({ key_id: null, user_id: USER.id, name: "Alice", role: "operator", auth: "session", permissions: ["capabilities:read", "documents:read"] }));
    }
    if (path === "/capabilities") return json(envelope(capabilities));
    if (path === "/health/live") return json(envelope({ status: "live", version: "0" }));
    return json(errorEnvelope("not_found", "not found"), 404);
  });
  return { f, st };
}

function renderApp(f: typeof fetch) {
  return render(
    <AuthProvider fetchImpl={f}>
      <MemoryRouter initialEntries={["/settings"]} future={{ v7_startTransition: true, v7_relativeSplatPath: true }}>
        <AppRoutes />
      </MemoryRouter>
    </AuthProvider>,
  );
}

async function fillAndSubmit(username: string, password: string) {
  await userEvent.type(await screen.findByLabelText("Username"), username);
  await userEvent.type(screen.getByLabelText("Password"), password);
  await userEvent.click(screen.getByRole("button", { name: "Sign in" }));
}

describe("password sign-in", () => {
  it("is the default method and shows no expiry banner when there is no session", async () => {
    const { f } = server();
    renderApp(f as unknown as typeof fetch);
    expect(await screen.findByLabelText("Username")).toBeInTheDocument();
    expect(screen.getByLabelText("Password")).toHaveAttribute("type", "password");
    expect(screen.getByRole("button", { name: "Use an API key instead" })).toBeInTheDocument();
    expect(screen.queryByText(/session ended/i)).toBeNull();
    expect(f.mock.calls.map((c) => String(c[0]))).toEqual(["/api/v1/auth/session"]);
  });

  it("shows the generic error, clears the password and stores nothing on failure", async () => {
    const { f } = server();
    renderApp(f as unknown as typeof fetch);
    await fillAndSubmit("alice", "wrong password!!");
    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent("invalid username or password");
    expect(alert).toHaveTextContent("code: unauthorized");
    expect(screen.getByLabelText("Password")).toHaveValue("");
    expect(screen.queryByText(/session ended/i)).toBeNull();
    expect(window.sessionStorage.length).toBe(0);
    expect(window.localStorage.length).toBe(0);
  });

  it("signs in with a cookie session, sends no Authorization header, and logs out with the CSRF token", async () => {
    const { f, st } = server();
    renderApp(f as unknown as typeof fetch);
    await fillAndSubmit("alice", PASSWORD);
    expect(await screen.findByRole("heading", { name: "Settings" })).toBeInTheDocument();
    expect(screen.getByText("password session")).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: "Your account" })).toBeInTheDocument();
    // The CSRF token and password never reach storage
    expect(window.sessionStorage.getItem(SESSION_KEY)).toBeNull();
    expect(JSON.stringify({ ...window.sessionStorage, ...window.localStorage })).not.toContain(CSRF);
    for (const call of f.mock.calls) {
      expect(headersOf(call).Authorization).toBeUndefined();
      expect(String(call[0])).not.toContain(CSRF);
      expect((call[1] as RequestInit).credentials).toBe("same-origin");
    }
    const getMe = f.mock.calls.find((c) => String(c[0]) === "/api/v1/me")!;
    expect(headersOf(getMe)["X-CSRF-Token"]).toBeUndefined();

    await userEvent.click(screen.getAllByRole("button", { name: "Sign out" })[0]!);
    expect(await screen.findByLabelText("Username")).toBeInTheDocument();
    const logout = f.mock.calls.find((c) => String(c[0]) === "/api/v1/auth/logout")!;
    expect((logout[1] as RequestInit).method).toBe("POST");
    expect(headersOf(logout)["X-CSRF-Token"]).toBe(CSRF);
    expect(st.cookie).toBe(false);
  });

  it("restores an existing cookie session after a reload via GET /auth/session", async () => {
    const { f } = server({ signedIn: true });
    renderApp(f as unknown as typeof fetch);
    expect(await screen.findByRole("heading", { name: "Settings" })).toBeInTheDocument();
    expect(screen.getByText("password session")).toBeInTheDocument();
  });

  it("shows the session-expired banner when a 401 arrives during use", async () => {
    const { f, st } = server({ signedIn: true });
    renderApp(f as unknown as typeof fetch);
    await screen.findByRole("heading", { name: "Settings" });
    st.expired = true;
    await userEvent.click(screen.getAllByRole("link", { name: /Dashboard/ })[0]!);
    expect(await screen.findByText(/Your session ended \(expired/)).toBeInTheDocument();
    expect(screen.getByLabelText("Username")).toBeInTheDocument();
  });

  it("handles 429 with Retry-After by disabling sign-in and counting down", async () => {
    const { f } = server({ loginStatus: 429, retryAfter: "2" });
    renderApp(f as unknown as typeof fetch);
    await fillAndSubmit("alice", PASSWORD);
    expect(await screen.findByText(/Too many sign-in attempts\. Try again in [12] s\./)).toBeInTheDocument();
    expect(screen.getByRole("alert")).toHaveTextContent("retry after 2s");
    await userEvent.type(screen.getByLabelText("Password"), "x");
    expect(screen.getByRole("button", { name: "Sign in" })).toBeDisabled();
    await act(async () => {
      await new Promise((r) => setTimeout(r, 2100));
    });
    expect(screen.queryByText(/Too many sign-in attempts/)).toBeNull();
    expect(screen.getByRole("button", { name: "Sign in" })).toBeEnabled();
  });

  it("changes the password, clears the fields and adopts the new CSRF token", async () => {
    const NEW_CSRF = "csrf-BBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBB";
    const { f: base } = server({ signedIn: true });
    const f = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const path = String(input);
      if (path === "/api/v1/auth/password") {
        const h = (init?.headers ?? {}) as Record<string, string>;
        if (h["X-CSRF-Token"] !== CSRF) return json(errorEnvelope("csrf_failed", "bad csrf"), 403);
        const b = JSON.parse(String(init?.body)) as { current_password: string; new_password: string };
        if (b.current_password !== PASSWORD) return json(errorEnvelope("forbidden", "current password is incorrect"), 403);
        return json(envelope({ user: USER, csrf_token: NEW_CSRF, expires_at: "2026-11-27T00:00:00Z", idle_timeout_s: 1800 }));
      }
      if (path === "/api/v1/auth/logout") return json(envelope({ signed_out: true }));
      return base(input, init);
    });
    renderApp(f as unknown as typeof fetch);
    await screen.findByRole("heading", { name: "Your account" });

    // client-side checks first: mismatch
    await userEvent.type(screen.getByLabelText("Current password"), PASSWORD);
    await userEvent.type(screen.getByLabelText("New password"), "a brand new passphrase");
    await userEvent.type(screen.getByLabelText("Confirm new password"), "something else entirely");
    await userEvent.click(screen.getByRole("button", { name: "Change password" }));
    expect(await screen.findByText("The new passwords do not match.")).toBeInTheDocument();
    expect(screen.getByLabelText("Current password")).toHaveValue("");
    expect(f.mock.calls.some((c) => String(c[0]) === "/api/v1/auth/password")).toBe(false);

    // wrong current password: server error shown
    await userEvent.type(screen.getByLabelText("Current password"), "not my password");
    await userEvent.type(screen.getByLabelText("New password"), "a brand new passphrase");
    await userEvent.type(screen.getByLabelText("Confirm new password"), "a brand new passphrase");
    await userEvent.click(screen.getByRole("button", { name: "Change password" }));
    expect(await screen.findByText(/current password is incorrect/)).toBeInTheDocument();

    await userEvent.type(screen.getByLabelText("Current password"), PASSWORD);
    await userEvent.type(screen.getByLabelText("New password"), "a brand new passphrase");
    await userEvent.type(screen.getByLabelText("Confirm new password"), "a brand new passphrase");
    await userEvent.click(screen.getByRole("button", { name: "Change password" }));
    expect(await screen.findByText(/Password changed\. Your other sessions were signed out\./)).toBeInTheDocument();
    for (const label of ["Current password", "New password", "Confirm new password"]) expect(screen.getByLabelText(label)).toHaveValue("");

    // The next unsafe request uses the NEW token
    await userEvent.click(screen.getAllByRole("button", { name: "Sign out" })[0]!);
    const logout = f.mock.calls.find((c) => String(c[0]) === "/api/v1/auth/logout")!;
    expect(headersOf(logout)["X-CSRF-Token"]).toBe(NEW_CSRF);
  });
});
