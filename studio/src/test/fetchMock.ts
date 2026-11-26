import { vi } from "vitest";

export interface MockRoute {
  method?: string;
  /** Path after /api/v1, without query string. */
  path: string;
  status?: number;
  body?: unknown;
  headers?: Record<string, string>;
}

export function envelope(data: unknown, meta: Record<string, unknown> = {}) {
  return { data, meta: { request_id: "req-test", api_version: "v1", ...meta }, error: null };
}

export function errorEnvelope(code: string, message: string, requestId = "req-err") {
  return { data: null, meta: { request_id: requestId, api_version: "v1" }, error: { code, message } };
}

/** fetch mock that routes by method + path and records calls. */
export function mockFetch(routes: MockRoute[]) {
  const fn = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = new URL(String(input), "http://studio.test");
    const method = (init?.method ?? "GET").toUpperCase();
    const path = url.pathname.replace(/^\/api\/v1/, "");
    const route = routes.find((r) => (r.method ?? "GET") === method && r.path === path);
    if (!route) {
      return new Response(JSON.stringify(errorEnvelope("not_found", "not found")), { status: 404, headers: { "content-type": "application/json" } });
    }
    const body = typeof route.body === "string" ? route.body : JSON.stringify(route.body ?? envelope(null));
    return new Response(body, { status: route.status ?? 200, headers: { "content-type": "application/json", ...(route.headers ?? {}) } });
  });
  return fn;
}

export function headersOf(call: unknown[]): Record<string, string> {
  const init = call[1] as RequestInit | undefined;
  return (init?.headers ?? {}) as Record<string, string>;
}
