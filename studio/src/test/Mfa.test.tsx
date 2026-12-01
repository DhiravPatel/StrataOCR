import { afterEach, describe, expect, it, vi } from "vitest";
import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { AuthProvider } from "../lib/auth";
import { AppRoutes } from "../App";
import { groupSecret } from "../components/Mfa";
import { envelope, errorEnvelope, headersOf } from "./fetchMock";

const PASSWORD = "correct horse battery staple";
const GOOD_CODE = "123456";
const RECOVERY = "abcd-efgh-ijkl-mnop";
const SECRET = "JBSWY3DPEHPK3PXPJBSWY3DPEHPK3PXP";
const CHALLENGE = "challenge-token-secret-0000000000";
const CODES = Array.from({ length: 10 }, (_, i) => `code-${String(i).padStart(4, "0")}-aaaa-bbbb`);
const ALICE_ID = "a".repeat(32);
const BOB_ID = "b".repeat(32);

const capabilities = {
  api_version: "v1", export_formats: ["json"], input_mime_types: ["image/png"],
  limits: {
    max_upload_bytes: 1, max_pixels: 1, max_side: 1, min_side: 1, max_pdf_pages: 1, pdf_dpi: 1,
    preview_max_bytes: 1, preview_max_pages: 1, max_queue: 1, job_timeout_s: 1, rate_limit_per_minute: 1,
  },
  languages: [], backend: { requested: "cpu", selected: "cpu", reason: "t" }, features: {},
};

function user(id: string, username: string, role: string, mfa_enabled: boolean) {
  return {
    id, username, display_name: username, role, created_at: "2026-11-01T00:00:00Z", password_changed_at: null,
    disabled_at: null, last_login_at: null, locked_until: null, active: true, mfa_enabled,
  };
}

function json(body: unknown, status = 200) {
  return new Response(JSON.stringify(body), { status, headers: { "content-type": "application/json" } });
}

interface ServerOpts {
  signedIn?: boolean;
  mfaEnabled?: boolean;
  /** Workspace policy requires MFA for alice's role. */
  required?: boolean;
  role?: "operator" | "admin";
  seedUnreadable?: boolean;
}

/**
 * In-memory API: `csrf` stands in for the HttpOnly cookie (null = no session); every new session gets a new token.
 * Codes: GOOD_CODE is the authenticator's current code, RECOVERY a recovery code.
 */
function server(opts: ServerOpts = {}) {
  const role = opts.role ?? "operator";
  let n = 0;
  const st = {
    csrf: opts.signedIn ? "csrf-0" : (null as string | null),
    mfaEnabled: opts.mfaEnabled ?? false,
    required: opts.required ?? false,
    pending: false,
    challenge: null as null | "verify" | "enroll",
    policy: "none" as string,
    users: [user(ALICE_ID, "alice", role, opts.mfaEnabled ?? false), user(BOB_ID, "bob", "operator", true)],
  };
  const newSession = (extra: Record<string, unknown> = {}) => {
    n += 1;
    st.csrf = `csrf-${n}`;
    st.users[0] = { ...st.users[0]!, mfa_enabled: st.mfaEnabled };
    return json(envelope({ user: st.users[0], csrf_token: st.csrf, expires_at: "2026-12-01T00:00:00Z", idle_timeout_s: 1800, ...extra }));
  };
  const badCode = () => json(errorEnvelope("unauthorized", "invalid authentication code"), 401);
  const f = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const path = new URL(String(input), "http://studio.test").pathname.replace(/^\/api\/v1/, "");
    const method = (init?.method ?? "GET").toUpperCase();
    const h = (init?.headers ?? {}) as Record<string, string>;
    const body = init?.body ? (JSON.parse(String(init.body)) as Record<string, string>) : {};

    // ---- anonymous steps
    if (method === "POST" && path === "/auth/login") {
      if (body.password !== PASSWORD) return json(errorEnvelope("unauthorized", "invalid username or password"), 401);
      if (st.mfaEnabled || st.required) {
        st.challenge = st.mfaEnabled ? "verify" : "enroll";
        return json(envelope({ mfa_required: true, next: st.mfaEnabled ? "mfa_verify" : "mfa_enroll", challenge: CHALLENGE, expires_at: "2026-11-30T12:05:00Z" }));
      }
      return newSession();
    }
    if (body.challenge !== undefined) {
      if (h["X-CSRF-Token"] !== undefined) return json(errorEnvelope("validation_failed", "challenge steps carry no CSRF token"), 422);
      if (body.challenge !== CHALLENGE || st.challenge === null) return json(errorEnvelope("unauthorized", "sign-in challenge is invalid or expired; sign in again"), 401);
      if (path === "/auth/mfa/verify" && st.challenge === "verify") {
        if (opts.seedUnreadable) return json(errorEnvelope("mfa_unavailable", "MFA cannot be verified on this server (secret key missing or changed); an admin must restore the key or reset this user's MFA"), 503);
        if (body.code !== GOOD_CODE && body.code !== RECOVERY) return badCode();
        st.challenge = null;
        return newSession();
      }
      if (path === "/auth/mfa/enroll/start" && st.challenge === "enroll") {
        st.pending = true;
        return json(envelope({ secret: SECRET, otpauth_uri: `otpauth://totp/StrataOCR:alice?secret=${SECRET}&issuer=StrataOCR`, digits: 6, period: 30, warning: "shown once; add it to an authenticator app, then confirm with a code" }));
      }
      if (path === "/auth/mfa/enroll/confirm" && st.challenge === "enroll" && st.pending) {
        if (body.code !== GOOD_CODE) return badCode();
        st.challenge = null;
        st.mfaEnabled = true;
        return newSession({ recovery_codes: CODES, warning: "store these recovery codes safely; they are shown only once" });
      }
      return json(errorEnvelope("unauthorized", "sign-in challenge is invalid or expired; sign in again"), 401);
    }

    // ---- session
    if (st.csrf === null) return json(errorEnvelope("unauthorized", "session expired or signed out; sign in again"), 401);
    if (method !== "GET" && h["X-CSRF-Token"] !== st.csrf) return json(errorEnvelope("csrf_failed", "missing or invalid CSRF token"), 403);
    if (path === "/auth/session") return json(envelope({ user: st.users[0], csrf_token: st.csrf, expires_at: "2026-12-01T00:00:00Z", idle_timeout_s: 1800 }));
    if (path === "/auth/logout") {
      st.csrf = null;
      return json(envelope({ signed_out: true }));
    }
    if (path === "/me") {
      const perms = role === "admin" ? ["capabilities:read", "users:manage", "keys:manage", "audit:read"] : ["capabilities:read"];
      return json(envelope({ key_id: null, user_id: ALICE_ID, name: "alice", role, auth: "session", permissions: perms }));
    }
    if (path === "/capabilities") return json(envelope(capabilities));
    if (path === "/admin/keys") return json(envelope([]));
    if (path === "/auth/mfa" && method === "GET") {
      return json(envelope({ enabled: st.mfaEnabled, enabled_at: st.mfaEnabled ? "2026-11-29T10:00:00Z" : null, recovery_codes_left: st.mfaEnabled ? 10 : 0, required_by_policy: st.required }));
    }
    if (path === "/auth/mfa/enroll/start") {
      st.pending = true;
      return json(envelope({ secret: SECRET, otpauth_uri: `otpauth://totp/StrataOCR:alice?secret=${SECRET}`, digits: 6, period: 30, warning: "shown once; add it to an authenticator app, then confirm with a code" }));
    }
    if (path === "/auth/mfa/enroll/confirm") {
      if (!st.pending || body.code !== GOOD_CODE) return badCode();
      st.mfaEnabled = true;
      return newSession({ recovery_codes: CODES, warning: "store these recovery codes safely; they are shown only once" });
    }
    if (path === "/auth/mfa/recovery-codes") {
      if (body.code !== GOOD_CODE) return badCode();
      return json(envelope({ recovery_codes: CODES.slice().reverse(), warning: "the previous codes no longer work; these are shown only once" }));
    }
    if (path === "/auth/mfa/disable") {
      if (st.required) return json(errorEnvelope("forbidden", "the workspace policy requires MFA for your role"), 403);
      if (body.current_password !== PASSWORD || (body.code !== GOOD_CODE && body.code !== RECOVERY)) return badCode();
      st.mfaEnabled = false;
      return newSession();
    }
    if (path === "/admin/users" && method === "GET") return json(envelope(st.users));
    if (path === `/admin/users/${BOB_ID}/mfa/reset` && method === "POST") {
      st.users[1] = { ...st.users[1]!, mfa_enabled: false };
      return json(envelope({ ...st.users[1], sessions_revoked: 2 }));
    }
    if (path === "/admin/security/mfa-policy") {
      if (method === "PUT") st.policy = body.require_mfa_for!;
      return json(envelope({ require_mfa_for: st.policy, choices: ["none", "admin", "all"] }));
    }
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

async function signInWithPassword() {
  await userEvent.type(await screen.findByLabelText("Username"), "alice");
  await userEvent.type(screen.getByLabelText("Password"), PASSWORD);
  await userEvent.click(screen.getByRole("button", { name: "Sign in" }));
}

function calls(f: ReturnType<typeof server>["f"], path: string) {
  return f.mock.calls.filter((c) => String(c[0]) === `/api/v1${path}`);
}

function storageText(): string {
  return JSON.stringify({ ...window.sessionStorage, ...window.localStorage });
}

afterEach(() => {
  vi.restoreAllMocks();
});

describe("sign-in with two-factor authentication", () => {
  it("asks for a code after the password, shows a wrong-code error, and signs in with a valid code", async () => {
    const { f } = server({ mfaEnabled: true });
    renderApp(f as unknown as typeof fetch);
    await signInWithPassword();

    const form = await screen.findByRole("form", { name: "Two-factor authentication" });
    const input = within(form).getByLabelText("Authentication code");
    expect(input).toHaveAttribute("autocomplete", "one-time-code");
    expect(screen.queryByLabelText("Password")).toBeNull();
    expect(screen.queryByRole("button", { name: "Use an API key instead" })).toBeNull();
    // the password step issued no session
    expect(calls(f, "/me")).toHaveLength(0);

    await userEvent.type(input, "000000");
    await userEvent.click(within(form).getByRole("button", { name: "Verify" }));
    const alert = await within(form).findByRole("alert");
    expect(alert).toHaveTextContent("Verification failed");
    expect(alert).toHaveTextContent("invalid authentication code");
    expect(alert).not.toHaveTextContent("Sign-in credentials are missing");
    expect(within(form).getByLabelText("Authentication code")).toHaveValue("");
    expect(screen.queryByText(/session ended/i)).toBeNull();

    await userEvent.type(within(form).getByLabelText("Authentication code"), GOOD_CODE);
    await userEvent.click(within(form).getByRole("button", { name: "Verify" }));
    expect(await screen.findByRole("heading", { name: "Settings" })).toBeInTheDocument();

    const verify = calls(f, "/auth/mfa/verify");
    expect(verify).toHaveLength(2);
    expect(JSON.parse(String((verify[1]![1] as RequestInit).body))).toEqual({ challenge: CHALLENGE, code: GOOD_CODE });
    for (const c of verify) {
      expect(headersOf(c)["X-CSRF-Token"]).toBeUndefined();
      expect(headersOf(c).Authorization).toBeUndefined();
      expect(String(c[0])).not.toContain(CHALLENGE);
    }
    expect(storageText()).not.toContain(CHALLENGE);
  });

  it("accepts a recovery code in the same field and can go back to the password step", async () => {
    const { f } = server({ mfaEnabled: true });
    renderApp(f as unknown as typeof fetch);
    await signInWithPassword();
    const form = await screen.findByRole("form", { name: "Two-factor authentication" });
    await userEvent.click(within(form).getByRole("button", { name: "Use a recovery code" }));
    const input = within(form).getByLabelText("Recovery code");
    expect(input).toHaveAttribute("inputmode", "text");
    await userEvent.click(within(form).getByRole("button", { name: "Back to sign-in" }));
    expect(await screen.findByLabelText("Password")).toHaveValue("");

    await signInWithPassword();
    const again = await screen.findByRole("form", { name: "Two-factor authentication" });
    await userEvent.click(within(again).getByRole("button", { name: "Use a recovery code" }));
    await userEvent.type(within(again).getByLabelText("Recovery code"), RECOVERY);
    await userEvent.click(within(again).getByRole("button", { name: "Verify" }));
    expect(await screen.findByRole("heading", { name: "Settings" })).toBeInTheDocument();
  });

  it("tells the user to ask an admin when the server cannot check MFA (503 mfa_unavailable)", async () => {
    const { f } = server({ mfaEnabled: true, seedUnreadable: true });
    renderApp(f as unknown as typeof fetch);
    await signInWithPassword();
    const form = await screen.findByRole("form", { name: "Two-factor authentication" });
    await userEvent.type(within(form).getByLabelText("Authentication code"), GOOD_CODE);
    await userEvent.click(within(form).getByRole("button", { name: "Verify" }));
    const alert = await within(form).findByRole("alert");
    expect(alert).toHaveTextContent("Ask an admin to reset your MFA");
    expect(alert).toHaveTextContent("code: mfa_unavailable · HTTP 503");
  });

  it("enrolls at sign-in when the workspace requires MFA and shows the recovery codes once", async () => {
    const created: Blob[] = [];
    URL.createObjectURL = vi.fn((b: Blob) => {
      created.push(b);
      return "blob:recovery";
    }) as typeof URL.createObjectURL;
    URL.revokeObjectURL = vi.fn();
    const click = vi.spyOn(HTMLAnchorElement.prototype, "click").mockImplementation(() => undefined);

    const { f, st } = server({ required: true });
    renderApp(f as unknown as typeof fetch);
    await signInWithPassword();

    expect(await screen.findByText(/Your workspace requires two-factor authentication/)).toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: "Begin setup" }));

    const form = await screen.findByRole("form", { name: "Confirm authenticator" });
    expect(within(form).getByText(groupSecret(SECRET))).toBeInTheDocument();
    expect(groupSecret(SECRET)).toBe("JBSW Y3DP EHPK 3PXP JBSW Y3DP EHPK 3PXP");
    expect(within(form).getByRole("button", { name: "Copy setup key" })).toBeInTheDocument();
    const link = within(form).getByRole("link");
    expect(link.getAttribute("href")).toMatch(/^otpauth:\/\/totp\//);
    expect(within(form).getByText(/Shown once; add it to an authenticator app/)).toBeInTheDocument();

    // a wrong code keeps the form
    await userEvent.type(within(form).getByLabelText("6-digit code from the app"), "999999");
    await userEvent.click(within(form).getByRole("button", { name: "Verify and turn on" }));
    expect(await within(form).findByText(/invalid authentication code/)).toBeInTheDocument();

    await userEvent.type(within(form).getByLabelText("6-digit code from the app"), GOOD_CODE);
    await userEvent.click(within(form).getByRole("button", { name: "Verify and turn on" }));

    const codes = await screen.findByRole("list", { name: "Recovery codes" });
    expect(within(codes).getAllByRole("listitem").map((li) => li.textContent)).toEqual(CODES);
    expect(screen.queryByText(groupSecret(SECRET))).toBeNull();
    // the session is not adopted (no /me) until the user confirms the codes are saved
    expect(calls(f, "/me")).toHaveLength(0);
    const cont = screen.getByRole("button", { name: "Continue to Studio" });
    expect(cont).toBeDisabled();

    await userEvent.click(screen.getByRole("button", { name: "Download .txt" }));
    expect(click).toHaveBeenCalled();
    expect(created).toHaveLength(1);
    expect(created[0]!.type).toBe("text/plain;charset=utf-8");
    expect(await screen.findByText("Downloaded strataocr-recovery-codes.txt")).toBeInTheDocument();

    await userEvent.click(screen.getByLabelText("I have saved these codes"));
    await userEvent.click(cont);
    expect(await screen.findByRole("heading", { name: "Settings" })).toBeInTheDocument();

    for (const c of [...calls(f, "/auth/mfa/enroll/start"), ...calls(f, "/auth/mfa/enroll/confirm")]) {
      expect(JSON.parse(String((c[1] as RequestInit).body)).challenge).toBe(CHALLENGE);
      expect(headersOf(c)["X-CSRF-Token"]).toBeUndefined();
    }
    const text = storageText();
    for (const secret of [SECRET, CHALLENGE, CODES[0]!, st.csrf!]) expect(text).not.toContain(secret);

    // the session issued by the enrollment (its CSRF token) is the one in use
    await userEvent.click(screen.getAllByRole("button", { name: "Sign out" })[0]!);
    expect(headersOf(calls(f, "/auth/logout")[0]!)["X-CSRF-Token"]).toBe("csrf-1");
  });
});

describe("two-factor authentication in Settings", () => {
  it("turns MFA on for a signed-in user, adopts the new session and shows the recovery codes", async () => {
    const { f } = server({ signedIn: true });
    renderApp(f as unknown as typeof fetch);
    const card = (await screen.findByRole("heading", { name: "Two-factor authentication" })).closest("section") as HTMLElement;
    expect(await within(card).findByText("off")).toBeInTheDocument();
    await userEvent.click(within(card).getByRole("button", { name: "Turn on two-factor authentication" }));
    await userEvent.click(within(card).getByRole("button", { name: "Set up authenticator" }));
    const form = await within(card).findByRole("form", { name: "Confirm authenticator" });

    // wrong code: error shown, still signed in (the session is re-checked, not dropped)
    await userEvent.type(within(form).getByLabelText("6-digit code from the app"), "111111");
    await userEvent.click(within(form).getByRole("button", { name: "Verify and turn on" }));
    expect(await within(form).findByText(/invalid authentication code/)).toBeInTheDocument();
    await waitFor(() => expect(calls(f, "/auth/session").length).toBeGreaterThanOrEqual(2));
    expect(screen.getByRole("heading", { name: "Settings" })).toBeInTheDocument();

    await userEvent.type(within(form).getByLabelText("6-digit code from the app"), GOOD_CODE);
    await userEvent.click(within(form).getByRole("button", { name: "Verify and turn on" }));
    expect(await within(card).findByRole("list", { name: "Recovery codes" })).toBeInTheDocument();
    expect(within(card).getByText(/Two-factor authentication is on/)).toBeInTheDocument();
    const confirm = calls(f, "/auth/mfa/enroll/confirm").at(-1)!;
    expect(headersOf(confirm)["X-CSRF-Token"]).toBe("csrf-0");
    expect(JSON.parse(String((confirm[1] as RequestInit).body))).toEqual({ code: GOOD_CODE });

    await userEvent.click(within(card).getByLabelText("I have saved these codes"));
    await userEvent.click(within(card).getByRole("button", { name: "Done" }));
    expect(await within(card).findByText("on")).toBeInTheDocument();
    expect(within(card).queryByRole("list", { name: "Recovery codes" })).toBeNull();
    expect(storageText()).not.toContain(CODES[0]!);

    // the next unsafe request uses the NEW CSRF token
    await userEvent.click(screen.getAllByRole("button", { name: "Sign out" })[0]!);
    expect(headersOf(calls(f, "/auth/logout")[0]!)["X-CSRF-Token"]).toBe("csrf-1");
  });

  it("regenerates recovery codes and turns MFA off with password and code", async () => {
    const { f } = server({ signedIn: true, mfaEnabled: true });
    renderApp(f as unknown as typeof fetch);
    const card = (await screen.findByRole("heading", { name: "Two-factor authentication" })).closest("section") as HTMLElement;
    expect(await within(card).findByText("on")).toBeInTheDocument();

    await userEvent.click(within(card).getByRole("button", { name: "Regenerate recovery codes" }));
    const regen = within(card).getByRole("form", { name: "Regenerate recovery codes" });
    await userEvent.type(within(regen).getByLabelText("Authentication code"), GOOD_CODE);
    await userEvent.click(within(regen).getByRole("button", { name: "Generate new codes" }));
    const list = await within(card).findByRole("list", { name: "Recovery codes" });
    expect(within(list).getAllByRole("listitem")[0]).toHaveTextContent(CODES[9]!);
    expect(within(card).getByText(/The previous codes no longer work/)).toBeInTheDocument();
    await userEvent.click(within(card).getByLabelText("I have saved these codes"));
    await userEvent.click(within(card).getByRole("button", { name: "Done" }));

    await userEvent.click(await within(card).findByRole("button", { name: "Turn off…" }));
    const off = within(card).getByRole("form", { name: "Turn off two-factor authentication" });
    await userEvent.type(within(off).getByLabelText("Current password"), PASSWORD);
    await userEvent.type(within(off).getByLabelText("Authentication code"), "000000");
    await userEvent.click(within(off).getByRole("button", { name: "Turn off two-factor authentication" }));
    expect(await within(off).findByText(/invalid authentication code/)).toBeInTheDocument();
    expect(within(off).getByLabelText("Current password")).toHaveValue("");
    expect(screen.getByRole("heading", { name: "Settings" })).toBeInTheDocument();

    await userEvent.type(within(off).getByLabelText("Current password"), PASSWORD);
    await userEvent.type(within(off).getByLabelText("Authentication code"), GOOD_CODE);
    await userEvent.click(within(off).getByRole("button", { name: "Turn off two-factor authentication" }));
    expect(await within(card).findByText(/Two-factor authentication is off/)).toBeInTheDocument();
    expect(await within(card).findByText("off")).toBeInTheDocument();
    const disable = calls(f, "/auth/mfa/disable").at(-1)!;
    expect(JSON.parse(String((disable[1] as RequestInit).body))).toEqual({ current_password: PASSWORD, code: GOOD_CODE });
    expect(storageText()).not.toContain(PASSWORD);

    // disabling started a new session: its CSRF token is used next
    await userEvent.click(screen.getAllByRole("button", { name: "Sign out" })[0]!);
    expect(headersOf(calls(f, "/auth/logout")[0]!)["X-CSRF-Token"]).toBe("csrf-1");
  });

  it("does not offer turning MFA off when the workspace policy requires it", async () => {
    const { f } = server({ signedIn: true, mfaEnabled: true, required: true });
    renderApp(f as unknown as typeof fetch);
    const card = (await screen.findByRole("heading", { name: "Two-factor authentication" })).closest("section") as HTMLElement;
    expect(await within(card).findByText(/cannot be turned off/)).toBeInTheDocument();
    expect(within(card).queryByRole("button", { name: "Turn off…" })).toBeNull();
    expect(within(card).getByRole("button", { name: "Regenerate recovery codes" })).toBeInTheDocument();
  });
});

describe("two-factor authentication for admins (Users)", () => {
  it("shows the MFA column, resets another user's MFA after confirmation, and changes the policy", async () => {
    const { f, st } = server({ signedIn: true, role: "admin" });
    renderApp(f as unknown as typeof fetch);
    const table = await screen.findByRole("table", { name: "Users" });
    expect(within(table).getByRole("columnheader", { name: "MFA" })).toBeInTheDocument();
    const bobRow = within(table).getAllByRole("cell", { name: /^bob/ })[0]!.closest("tr") as HTMLElement;
    expect(within(bobRow).getByText("enabled")).toBeInTheDocument();
    const aliceRow = within(table).getAllByRole("cell", { name: /^alice/ })[0]!.closest("tr") as HTMLElement;
    expect(within(aliceRow).getByText("not enabled")).toBeInTheDocument();
    // no reset for yourself
    expect(screen.queryByRole("button", { name: "Reset MFA for alice" })).toBeNull();

    await userEvent.click(within(bobRow).getByRole("button", { name: "Reset MFA for bob" }));
    const dialog = screen.getByRole("alertdialog", { name: "Reset two-factor authentication?" });
    expect(calls(f, `/admin/users/${BOB_ID}/mfa/reset`)).toHaveLength(0);
    await userEvent.click(within(dialog).getByRole("button", { name: "Reset MFA" }));
    expect(await screen.findByText(/Two-factor authentication reset for bob; 2 session\(s\) signed out\./)).toBeInTheDocument();
    const reset = calls(f, `/admin/users/${BOB_ID}/mfa/reset`)[0]!;
    expect((reset[1] as RequestInit).method).toBe("POST");
    expect(headersOf(reset)["X-CSRF-Token"]).toBe("csrf-0");
    await waitFor(() => expect(screen.queryByRole("button", { name: "Reset MFA for bob" })).toBeNull());

    const policy = screen.getByRole("form", { name: "Two-factor policy" });
    const select = within(policy).getByLabelText("Require two-factor authentication for");
    expect(select).toHaveValue("none");
    const save = within(policy).getByRole("button", { name: "Save policy" });
    expect(save).toBeDisabled();
    await userEvent.selectOptions(select, "admin");
    await userEvent.click(save);
    expect(await within(policy).findByText(/now required for: Admins/)).toBeInTheDocument();
    expect(st.policy).toBe("admin");
    const put = f.mock.calls.find((c) => String(c[0]) === "/api/v1/admin/security/mfa-policy" && (c[1] as RequestInit).method === "PUT")!;
    expect(JSON.parse(String((put[1] as RequestInit).body))).toEqual({ require_mfa_for: "admin" });
    expect(headersOf(put)["X-CSRF-Token"]).toBe("csrf-0");
  });
});
