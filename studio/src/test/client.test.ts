import { describe, expect, it, vi } from "vitest";
import { ApiClient, ApiError, describeError } from "../api/client";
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
});
