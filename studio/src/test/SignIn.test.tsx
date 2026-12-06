import { describe, expect, it } from "vitest";
import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { AuthProvider, SESSION_KEY } from "../lib/auth";
import { AppRoutes } from "../App";
import { envelope, errorEnvelope, headersOf, mockFetch, type MockRoute } from "./fetchMock";

const GOOD = "sk_strata_GOODKEY_0000000000000000000000000000000000";

const capabilities = {
  api_version: "v1",
  export_formats: ["json", "txt", "md", "csv"],
  input_mime_types: ["application/pdf", "image/png"],
  limits: {
    max_upload_bytes: 52428800, max_pixels: 40000000, max_side: 12000, min_side: 8, max_pdf_pages: 50, pdf_dpi: 200,
    preview_max_bytes: 10485760, preview_max_pages: 1, max_queue: 16, job_timeout_s: 300, rate_limit_per_minute: 120,
  },
  languages: [{ code: "en", script: "Latin", status: "experimental: synthetic-only evaluation" }],
  backend: { requested: "cpu", selected: "cpu", reason: "test" },
  features: { async_jobs: true },
};

function routes(role: string): MockRoute[] {
  return [
    { path: "/me", body: envelope({ key_id: "k1", name: "ops", role, permissions: ["capabilities:read", "documents:read", "jobs:read", "models:read"] }) },
    { path: "/capabilities", body: envelope(capabilities) },
    { path: "/auth/session", status: 401, body: errorEnvelope("unauthorized", "missing API key") },
    { path: "/health/live", body: envelope({ status: "live", version: "0.1.0" }) },
    { path: "/health/ready", status: 503, body: errorEnvelope("model_unavailable", "no active model resolves for: x") },
    { path: "/models", body: envelope([{ family: "strataocr-recognition-ctc", task: "recognition", active_version: "0.1.0+x", active_status: "experimental", version_count: 1 }]) },
    { path: "/documents", body: envelope([], { pagination: { limit: 1, offset: 0, total: 3 } }) },
    { path: "/ocr/jobs", body: envelope([], { pagination: { limit: 5, offset: 0, total: 9 } }) },
  ];
}

/** A fetch that rejects every key except GOOD with a 401 envelope. */
function authFetch(role: string) {
  const inner = mockFetch(routes(role));
  const f = async (input: RequestInfo | URL, init?: RequestInit) => {
    const auth = ((init?.headers ?? {}) as Record<string, string>).Authorization;
    if (auth && auth !== `Bearer ${GOOD}`) {
      return new Response(JSON.stringify(errorEnvelope("unauthorized", "invalid or revoked API key", "rid-401")), { status: 401 });
    }
    return inner(input, init);
  };
  return { f: f as typeof fetch, inner };
}

/** The sign-in screen defaults to username/password; switch to the API-key form. */
async function chooseApiKey() {
  await userEvent.click(await screen.findByRole("button", { name: "Use an API key instead" }));
}

function renderApp(f: typeof fetch) {
  return render(
    <AuthProvider fetchImpl={f}>
      <MemoryRouter initialEntries={["/signin"]} future={{ v7_startTransition: true, v7_relativeSplatPath: true }}>
        <AppRoutes />
      </MemoryRouter>
    </AuthProvider>,
  );
}

describe("sign-in flow", () => {
  it("rejects an invalid key with the API error code and stores nothing", async () => {
    const { f } = authFetch("operator");
    renderApp(f);
    await chooseApiKey();
    await userEvent.type(screen.getByLabelText("API key"), "sk_strata_wrong");
    await userEvent.click(screen.getByRole("button", { name: "Sign in" }));
    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent("invalid or revoked API key");
    expect(alert).toHaveTextContent("code: unauthorized");
    expect(alert).toHaveTextContent("rid-401");
    expect(window.sessionStorage.getItem(SESSION_KEY)).toBeNull();
    expect(screen.queryByText(/session ended/)).toBeNull();
  });

  it("validates the key, shows the role and the honest model banner, and signs out", async () => {
    const { f, inner } = authFetch("operator");
    renderApp(f);
    await chooseApiKey();
    await userEvent.type(screen.getByLabelText("API key"), GOOD);
    await userEvent.click(screen.getByRole("button", { name: "Sign in" }));

    await screen.findByRole("heading", { name: "Dashboard" });
    expect(window.sessionStorage.getItem(SESSION_KEY)).toBe(GOOD);
    expect(screen.getByText("operator")).toBeInTheDocument();
    // /me was called with the Bearer header
    const meCall = inner.mock.calls.find((c) => String(c[0]) === "/api/v1/me")!;
    expect(headersOf(meCall).Authorization).toBe(`Bearer ${GOOD}`);

    // model is experimental -> banner; readiness 503 surfaces its error code; counts from pagination
    expect(await screen.findByText(/accuracy on real documents is unmeasured/i)).toBeInTheDocument();
    expect(await screen.findByText(/model_unavailable: no active model resolves/)).toBeInTheDocument();
    await waitFor(() => expect(screen.getByText("3")).toBeInTheDocument());
    expect(screen.getByText("9")).toBeInTheDocument();
    // System info is admin-only and hidden gracefully
    expect(screen.getByText(/visible to admin keys only/)).toBeInTheDocument();

    await userEvent.click(screen.getAllByRole("button", { name: "Sign out" })[0]!);
    expect(await screen.findByLabelText("Username")).toBeInTheDocument();
    // API-key sign-out never calls the session logout endpoint
    expect(inner.mock.calls.some((c) => String(c[0]) === "/api/v1/auth/logout")).toBe(false);
    expect(window.sessionStorage.getItem(SESSION_KEY)).toBeNull();
  });

  it("restores a session from sessionStorage", async () => {
    window.sessionStorage.setItem(SESSION_KEY, GOOD);
    const { f } = authFetch("readonly");
    renderApp(f);
    await screen.findByRole("heading", { name: "Dashboard" });
    expect(screen.getByText("readonly")).toBeInTheDocument();
  });

  it("drops a stored key the server rejects", async () => {
    window.sessionStorage.setItem(SESSION_KEY, "sk_strata_revoked");
    const { f } = authFetch("readonly");
    renderApp(f);
    expect(await screen.findByLabelText("Username")).toBeInTheDocument();
    expect(window.sessionStorage.getItem(SESSION_KEY)).toBeNull();
  });
});
