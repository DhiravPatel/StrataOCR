import { describe, expect, it, vi } from "vitest";
import { ApiClient, ApiError, CSRF_HEADER, describeError, isMfaChallenge } from "../api/client";
import { envelope, errorEnvelope, headersOf, mockFetch } from "./fetchMock";

const KEY = "sk_strata_TESTKEY_abcdefghijklmnopqrstuvwxyz0123456789ABC";

function client(fetchImpl: typeof fetch, onUnauthorized?: () => void) {
  return new ApiClient({ getKey: () => KEY, fetchImpl, onUnauthorized });
}

describe("ApiClient", () => {
  it("unwraps the envelope and sends the key only as a Bearer header", async () => {
    const f = mockFetch([{ path: "/me", body: envelope({ key_id: "k1", name: "me", role: "admin", permissions: [] }) }]);
    const me = await client(f).me();
    expect(me.role).toBe("admin");
    const [url] = f.mock.calls[0]!;
    expect(String(url)).toBe("/api/v1/me");
    expect(String(url)).not.toContain(KEY);
    expect(headersOf(f.mock.calls[0]!).Authorization).toBe(`Bearer ${KEY}`);
  });

  it("does not send credentials to health endpoints", async () => {
    const f = mockFetch([{ path: "/health/live", body: envelope({ status: "live", version: "0.1.0" }) }]);
    await client(f).healthLive();
    expect(headersOf(f.mock.calls[0]!).Authorization).toBeUndefined();
  });

  it("maps error envelopes to ApiError with code, status and request id", async () => {
    const f = mockFetch([{ path: "/documents/abc", status: 404, body: errorEnvelope("not_found", "document not found", "rid-42") }]);
    const err = await client(f).getDocument("abc").catch((e: unknown) => e);
    expect(err).toBeInstanceOf(ApiError);
    const e = err as ApiError;
    expect(e.code).toBe("not_found");
    expect(e.status).toBe(404);
    expect(e.requestId).toBe("rid-42");
    expect(e.message).toBe("document not found");
    expect(describeError(e)).toContain("document not found");
  });

  it("reads Retry-After on rate limiting", async () => {
    const f = mockFetch([{ path: "/ocr/jobs", status: 429, headers: { "retry-after": "7" }, body: errorEnvelope("rate_limited", "slow down") }]);
    const e = (await client(f).listJobs().catch((x: unknown) => x)) as ApiError;
    expect(e.code).toBe("rate_limited");
    expect(e.retryAfter).toBe(7);
  });

  it("handles non-JSON error bodies (e.g. a proxy 502 page)", async () => {
    const f = vi.fn(async () => new Response("<html>Bad Gateway</html>", { status: 502, headers: { "x-request-id": "proxy-1" } }));
    const e = (await client(f).capabilities().catch((x: unknown) => x)) as ApiError;
    expect(e).toBeInstanceOf(ApiError);
    expect(e.code).toBe("upstream_error");
    expect(e.status).toBe(502);
    expect(e.requestId).toBe("proxy-1");
  });

  it("reports network failures as network_error", async () => {
    const f = vi.fn(async () => {
      throw new TypeError("Failed to fetch");
    });
    const e = (await client(f).models().catch((x: unknown) => x)) as ApiError;
    expect(e.code).toBe("network_error");
    expect(e.status).toBe(0);
  });

  it("rejects 200 responses that are not envelopes", async () => {
    const f = vi.fn(async () => new Response(JSON.stringify({ hello: "world" }), { status: 200 }));
    const e = (await client(f).models().catch((x: unknown) => x)) as ApiError;
    expect(e.code).toBe("invalid_response");
  });

  it("calls onUnauthorized on 401", async () => {
    const onUnauth = vi.fn();
    const f = mockFetch([{ path: "/me", status: 401, body: errorEnvelope("unauthorized", "invalid or revoked API key") }]);
    const e = (await client(f, onUnauth).me().catch((x: unknown) => x)) as ApiError;
    expect(e.code).toBe("unauthorized");
    expect(onUnauth).toHaveBeenCalledOnce();
  });

  it("returns pagination totals for list endpoints and passes filters as query", async () => {
    const f = mockFetch([{ path: "/documents", body: envelope([{ id: "d1" }], { pagination: { limit: 25, offset: 50, total: 77 } }) }]);
    const page = await client(f).listDocuments({ limit: 25, offset: 50, status: "succeeded" });
    expect(page.total).toBe(77);
    expect(page.items).toHaveLength(1);
    expect(String(f.mock.calls[0]![0])).toBe("/api/v1/documents?limit=25&offset=50&status=succeeded");
  });

  it("creates jobs with a JSON body and an Idempotency-Key", async () => {
    const f = mockFetch([{ method: "POST", path: "/ocr/jobs", status: 202, body: envelope({ id: "j1", status: "queued" }) }]);
    await client(f).createJob("doc-1", "studio-fixed-key");
    const init = f.mock.calls[0]![1] as RequestInit;
    expect(init.method).toBe("POST");
    expect(init.body).toBe(JSON.stringify({ document_id: "doc-1" }));
    const h = headersOf(f.mock.calls[0]!);
    expect(h["Idempotency-Key"]).toBe("studio-fixed-key");
    expect(h["Content-Type"]).toBe("application/json");
  });

  it("uploads as multipart without forcing a Content-Type", async () => {
    const f = mockFetch([{ method: "POST", path: "/documents", status: 201, body: envelope({ id: "d1" }) }]);
    await client(f).uploadDocument(new File([new Uint8Array([1, 2, 3])], "page.png", { type: "image/png" }));
    const init = f.mock.calls[0]![1] as RequestInit;
    expect(init.body).toBeInstanceOf(FormData);
    expect(headersOf(f.mock.calls[0]!)["Content-Type"]).toBeUndefined();
  });

  it("downloads exports as blobs and sanitizes the filename", async () => {
    const f = vi.fn(
      async (_input: RequestInfo | URL, _init?: RequestInit) =>
        new Response("hello", {
          status: 200,
          headers: { "content-type": "text/plain", "content-disposition": 'attachment; filename="../evil name.txt"' },
        }),
    );
    const { blob, filename } = await client(f).exportDocument("d1", "txt");
    expect(await blob.text()).toBe("hello");
    expect(filename).toBe(".._evil_name.txt");
    expect(String(f.mock.calls[0]![0])).toBe("/api/v1/documents/d1/export?format=txt");
  });

  it("surfaces export errors (result_not_ready) from the envelope", async () => {
    const f = mockFetch([{ path: "/documents/d1/export", status: 409, body: errorEnvelope("result_not_ready", "document has no succeeded OCR job") }]);
    const e = (await client(f).exportDocument("d1", "md").catch((x: unknown) => x)) as ApiError;
    expect(e.code).toBe("result_not_ready");
    expect(e.status).toBe(409);
  });

  it("URL-encodes path parameters", async () => {
    const f = mockFetch([]);
    await client(f).modelVersion("fam", "0.1.0+rec/x").catch(() => undefined);
    expect(String(f.mock.calls[0]![0])).toBe("/api/v1/models/fam/versions/0.1.0%2Brec%2Fx");
  });

  it("uses same-origin credentials for every request", async () => {
    const f = mockFetch([{ path: "/me", body: envelope({}) }, { path: "/health/live", body: envelope({}) }]);
    await client(f).me();
    await client(f).healthLive();
    for (const call of f.mock.calls) expect((call[1] as RequestInit).credentials).toBe("same-origin");
  });
});

describe("ApiClient CSRF handling", () => {
  const CSRF = "csrf-token-in-memory-0123456789";
  const ok = { body: envelope({ id: "u1" }) };

  function sessionClient(f: typeof fetch) {
    return new ApiClient({ getKey: () => null, getCsrfToken: () => CSRF, fetchImpl: f });
  }

  it("sends X-CSRF-Token on POST, PATCH and DELETE in session mode, never in the URL", async () => {
    const f = mockFetch([
      { method: "POST", path: "/admin/users", ...ok },
      { method: "PATCH", path: "/admin/users/u1", ...ok },
      { method: "DELETE", path: "/documents/d1", ...ok },
      { method: "POST", path: "/auth/logout", ...ok },
      { method: "POST", path: "/ocr/jobs", ...ok },
    ]);
    const c = sessionClient(f);
    await c.createUser({ username: "bob", role: "readonly" });
    await c.updateUser("u1", { disabled: true });
    await c.deleteDocument("d1");
    await c.logout();
    await c.createJob("d1", "studio-idem");
    expect(f.mock.calls).toHaveLength(5);
    for (const call of f.mock.calls) {
      const h = headersOf(call);
      expect(h[CSRF_HEADER]).toBe(CSRF);
      expect(h.Authorization).toBeUndefined();
      expect(String(call[0])).not.toContain(CSRF);
    }
    expect((f.mock.calls[1]![1] as RequestInit).method).toBe("PATCH");
    expect((f.mock.calls[2]![1] as RequestInit).method).toBe("DELETE");
  });

  it("does not send the CSRF token on GET requests", async () => {
    const f = mockFetch([{ path: "/me", body: envelope({}) }, { path: "/audit", body: envelope([], { pagination: { limit: 50, offset: 0, total: 0 } }) }]);
    const c = sessionClient(f);
    await c.me();
    await c.listAudit({ action: "user" });
    for (const call of f.mock.calls) expect(headersOf(call)[CSRF_HEADER]).toBeUndefined();
  });

  it("never sends the CSRF token with an API key, even if one is available", async () => {
    const f = mockFetch([{ method: "POST", path: "/admin/users", ...ok }, { method: "DELETE", path: "/admin/keys/k1", ...ok }]);
    const c = new ApiClient({ getKey: () => KEY, getCsrfToken: () => CSRF, fetchImpl: f });
    await c.createUser({ username: "bob", role: "readonly" });
    await c.revokeKey("k1");
    for (const call of f.mock.calls) {
      expect(headersOf(call)[CSRF_HEADER]).toBeUndefined();
      expect(headersOf(call).Authorization).toBe(`Bearer ${KEY}`);
    }
  });

  it("login sends credentials only in the JSON body and no auth headers", async () => {
    const f = mockFetch([{ method: "POST", path: "/auth/login", body: envelope({ csrf_token: "new", user: {} }) }]);
    const s = await sessionClient(f).login("alice", "correct horse battery");
    expect(isMfaChallenge(s)).toBe(false);
    expect(s).toMatchObject({ csrf_token: "new" });
    const [url, init] = f.mock.calls[0]!;
    expect(String(url)).toBe("/api/v1/auth/login");
    expect((init as RequestInit).body).toBe(JSON.stringify({ username: "alice", password: "correct horse battery" }));
    expect(headersOf(f.mock.calls[0]!)[CSRF_HEADER]).toBeUndefined();
    expect(headersOf(f.mock.calls[0]!).Authorization).toBeUndefined();
  });

  it("encodes audit filters as query parameters", async () => {
    const f = mockFetch([{ path: "/audit", body: envelope([], { pagination: { limit: 50, offset: 50, total: 120 } }) }]);
    const page = await sessionClient(f).listAudit({ limit: 50, offset: 50, action: "auth", actor: "a".repeat(32), since: "2026-11-01T00:00:00.000Z" });
    expect(page.total).toBe(120);
    expect(String(f.mock.calls[0]![0])).toBe(
      `/api/v1/audit?limit=50&offset=50&action=auth&actor=${"a".repeat(32)}&since=2026-11-01T00%3A00%3A00.000Z`,
    );
  });

  it("resets a password with an empty body to get a generated one", async () => {
    const f = mockFetch([{ method: "POST", path: "/admin/users/u%201/password", body: envelope({ id: "u 1", sessions_revoked: 2, password: "x" }) }]);
    await sessionClient(f).resetUserPassword("u 1").catch(() => undefined);
    expect(String(f.mock.calls[0]![0])).toBe("/api/v1/admin/users/u%201/password");
    expect((f.mock.calls[0]![1] as RequestInit).body).toBe("{}");
  });
  it("lists held-out evaluations with the family and version path-encoded", async () => {
    const f = mockFetch([{ path: "/models/fam%2Fx/versions/0.1.0%2Brc%201/evaluations", body: envelope([]) }]);
    const items = await client(f).modelEvaluations("fam/x", "0.1.0+rc 1");
    expect(items).toEqual([]);
    expect(String(f.mock.calls[0]![0])).toBe("/api/v1/models/fam%2Fx/versions/0.1.0%2Brc%201/evaluations");
    expect(headersOf(f.mock.calls[0]!).Authorization).toBe(`Bearer ${KEY}`);
  });

  it("compares versions with a and b as encoded query parameters (never in the path)", async () => {
    const data = { family: "fam", a: "0.1.0+a&b=x", b: "0.2.0 b", comparisons: [], only_a: [], only_b: [], methodology: "m" };
    const f = mockFetch([{ path: "/models/fam%20x/compare", body: envelope(data) }]);
    const out = await client(f).compareVersions("fam x", "0.1.0+a&b=x", "0.2.0 b");
    expect(out.methodology).toBe("m");
    const url = String(f.mock.calls[0]![0]);
    expect(url).toBe("/api/v1/models/fam%20x/compare?a=0.1.0%2Ba%26b%3Dx&b=0.2.0+b");
    const q = new URL(url, "http://studio.test").searchParams;
    expect(q.get("a")).toBe("0.1.0+a&b=x");
    expect(q.get("b")).toBe("0.2.0 b");
  });

  it("surfaces the 422 for identical versions as an ApiError", async () => {
    const f = mockFetch([{ path: "/models/fam/compare", status: 422, body: errorEnvelope("validation_failed", "choose two different versions") }]);
    const e = (await client(f).compareVersions("fam", "v", "v").catch((x: unknown) => x)) as ApiError;
    expect(e).toBeInstanceOf(ApiError);
    expect(e.status).toBe(422);
    expect(e.code).toBe("validation_failed");
  });
});

describe("ApiClient MFA", () => {
  const CSRF = "csrf-token-in-memory-0123456789";

  function sessionClient(f: typeof fetch, onUnauthorized?: () => void) {
    return new ApiClient({ getKey: () => null, getCsrfToken: () => CSRF, fetchImpl: f, onUnauthorized });
  }

  it("recognizes a login MFA challenge", async () => {
    const challenge = { mfa_required: true, next: "mfa_verify", challenge: "ch-1", expires_at: "2026-11-30T00:05:00Z" };
    const f = mockFetch([{ method: "POST", path: "/auth/login", body: envelope(challenge) }]);
    const r = await sessionClient(f).login("alice", "pw");
    expect(isMfaChallenge(r)).toBe(true);
  });

  it("sends the challenge steps anonymously and signed-in steps with the CSRF token", async () => {
    const f = mockFetch([
      { method: "POST", path: "/auth/mfa/verify", body: envelope({ csrf_token: "x" }) },
      { method: "POST", path: "/auth/mfa/enroll/start", body: envelope({ secret: "S" }) },
      { method: "POST", path: "/auth/mfa/enroll/confirm", body: envelope({ csrf_token: "y", recovery_codes: [] }) },
    ]);
    const c = sessionClient(f);
    await c.mfaVerify("ch-1", "123456");
    await c.mfaEnrollStart("ch-2");
    await c.mfaEnrollConfirm("123456", "ch-2");
    await c.mfaEnrollStart();
    await c.mfaEnrollConfirm("654321");
    const calls = f.mock.calls;
    expect(JSON.parse(String((calls[0]![1] as RequestInit).body))).toEqual({ challenge: "ch-1", code: "123456" });
    for (const call of calls.slice(0, 3)) expect(headersOf(call)[CSRF_HEADER]).toBeUndefined();
    expect(JSON.parse(String((calls[3]![1] as RequestInit).body))).toEqual({});
    expect(JSON.parse(String((calls[4]![1] as RequestInit).body))).toEqual({ code: "654321" });
    for (const call of calls.slice(3)) expect(headersOf(call)[CSRF_HEADER]).toBe(CSRF);
  });

  it("does not end the session on a wrong second-factor code (401) but does elsewhere", async () => {
    const bad = { status: 401, body: errorEnvelope("unauthorized", "invalid authentication code") };
    const f = mockFetch([
      { method: "POST", path: "/auth/mfa/disable", ...bad },
      { method: "POST", path: "/auth/mfa/recovery-codes", ...bad },
      { method: "POST", path: "/auth/mfa/enroll/confirm", ...bad },
      { method: "GET", path: "/auth/mfa", ...bad },
    ]);
    const onUnauthorized = vi.fn();
    const c = sessionClient(f, onUnauthorized);
    const e = (await c.mfaDisable("pw", "000000").catch((x: unknown) => x)) as ApiError;
    await c.mfaRegenerateRecoveryCodes("000000").catch(() => undefined);
    await c.mfaEnrollConfirm("000000").catch(() => undefined);
    expect(onUnauthorized).not.toHaveBeenCalled();
    expect(e.status).toBe(401);
    expect(describeError(e)).toBe("invalid authentication code");
    await c.mfaStatus().catch(() => undefined);
    expect(onUnauthorized).toHaveBeenCalledTimes(1);
  });

  it("explains mfa_unavailable", () => {
    const e = new ApiError({ code: "mfa_unavailable", message: "MFA cannot be verified on this server", status: 503 });
    expect(describeError(e)).toContain("Ask an admin to reset your MFA");
  });
});
