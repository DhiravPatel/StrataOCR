// Typed client for the StrataOCR REST API v1. Studio talks to nothing else.
//
// Security notes:
// - The API key is supplied by a getter on every request and is only ever placed in the
//   Authorization header. It is never logged, never put in a URL, and never stored here.
// - Only relative paths under /api/v1 are requested (same origin; the dev/preview server or
//   a reverse proxy forwards them to the API).

import type {
  ApiKeyInfo,
  Capabilities,
  CreatedApiKey,
  DatasetInfo,
  DocumentInfo,
  DocumentStatus,
  Envelope,
  ExperimentRun,
  ExportFormat,
  HealthLive,
  HealthReady,
  Identity,
  Job,
  JobStatus,
  Meta,
  MetricPoint,
  ModelFamily,
  ModelVersion,
  ModelVersionDetail,
  OCRResult,
  Role,
  SystemInfo,
} from "./types";

export const API_PREFIX = "/api/v1";

/** Error raised for every non-2xx response, network failure or malformed envelope. */
export class ApiError extends Error {
  readonly code: string;
  readonly status: number;
  readonly requestId: string | null;
  readonly retryAfter: number | null;

  constructor(opts: { code: string; message: string; status: number; requestId?: string | null; retryAfter?: number | null }) {
    super(opts.message);
    this.name = "ApiError";
    this.code = opts.code;
    this.status = opts.status;
    this.requestId = opts.requestId ?? null;
    this.retryAfter = opts.retryAfter ?? null;
  }
}

export interface ApiResponse<T> {
  data: T;
  meta: Meta;
}

export interface RequestOptions {
  query?: Record<string, string | number | undefined | null>;
  json?: unknown;
  form?: FormData;
  headers?: Record<string, string>;
  signal?: AbortSignal;
  /** Send without credentials (health endpoints). */
  anonymous?: boolean;
}

export interface ApiClientOptions {
  getKey: () => string | null;
  fetchImpl?: typeof fetch;
  baseUrl?: string;
  /** Called on any 401 so the app can drop the stored key. */
  onUnauthorized?: () => void;
}

export interface Paged<T> {
  items: T[];
  total: number;
  limit: number;
  offset: number;
}

function isEnvelope(x: unknown): x is Envelope<unknown> {
  return typeof x === "object" && x !== null && "meta" in x && ("data" in x || "error" in x);
}

function parseRetryAfter(h: string | null): number | null {
  if (!h) return null;
  const n = Number(h);
  return Number.isFinite(n) && n >= 0 ? n : null;
}

export function newIdempotencyKey(): string {
  const c = globalThis.crypto;
  if (c && typeof c.randomUUID === "function") return `studio-${c.randomUUID()}`;
  const bytes = new Uint8Array(16);
  c.getRandomValues(bytes);
  return `studio-${Array.from(bytes, (b) => b.toString(16).padStart(2, "0")).join("")}`;
}

export class ApiClient {
  private readonly getKey: () => string | null;
  private readonly fetchImpl: typeof fetch;
  private readonly baseUrl: string;
  private readonly onUnauthorized?: () => void;

  constructor(opts: ApiClientOptions) {
    this.getKey = opts.getKey;
    // Bind so that window.fetch is not called with a foreign `this`.
    const f = opts.fetchImpl ?? globalThis.fetch;
    this.fetchImpl = (...args: Parameters<typeof fetch>) => f(...args);
    this.baseUrl = opts.baseUrl ?? API_PREFIX;
    this.onUnauthorized = opts.onUnauthorized;
  }

  private url(path: string, query?: RequestOptions["query"]): string {
    if (!path.startsWith("/")) throw new Error("API paths must start with '/'");
    const qs = new URLSearchParams();
    for (const [k, v] of Object.entries(query ?? {})) {
      if (v !== undefined && v !== null && v !== "") qs.set(k, String(v));
    }
    const s = qs.toString();
    return `${this.baseUrl}${path}${s ? `?${s}` : ""}`;
  }

  private async send(method: string, path: string, opts: RequestOptions = {}): Promise<Response> {
    const headers: Record<string, string> = { Accept: "application/json", ...(opts.headers ?? {}) };
    if (!opts.anonymous) {
      const key = this.getKey();
      if (key) headers.Authorization = `Bearer ${key}`;
    }
    let body: BodyInit | undefined;
    if (opts.form) {
      body = opts.form; // browser sets the multipart boundary
    } else if (opts.json !== undefined) {
      headers["Content-Type"] = "application/json";
      body = JSON.stringify(opts.json);
    }
    try {
      return await this.fetchImpl(this.url(path, opts.query), {
        method,
        headers,
        body,
        signal: opts.signal,
        credentials: "omit",
        cache: "no-store",
        referrerPolicy: "no-referrer",
      });
    } catch (e) {
      if (e instanceof DOMException && e.name === "AbortError") throw e;
      throw new ApiError({
        code: "network_error",
        message: "Could not reach the StrataOCR API. Is the server running and the proxy configured?",
        status: 0,
      });
    }
  }

  private async toError(res: Response): Promise<ApiError> {
    const headerRid = res.headers.get("x-request-id");
    const retryAfter = parseRetryAfter(res.headers.get("retry-after"));
    let parsed: unknown = null;
    try {
      parsed = await res.json();
    } catch {
      parsed = null;
    }
    if (res.status === 401) this.onUnauthorized?.();
    if (isEnvelope(parsed) && parsed.error) {
      return new ApiError({
        code: parsed.error.code,
        message: parsed.error.message,
        status: res.status,
        requestId: parsed.meta?.request_id ?? headerRid,
        retryAfter,
      });
    }
    return new ApiError({
      code: res.status >= 500 ? "upstream_error" : "http_error",
      message: `Unexpected response from server (HTTP ${res.status})`,
      status: res.status,
      requestId: headerRid,
      retryAfter,
    });
  }

  /** Perform a request and unwrap the {data, meta, error} envelope. */
  async request<T>(method: string, path: string, opts: RequestOptions = {}): Promise<ApiResponse<T>> {
    const res = await this.send(method, path, opts);
    if (!res.ok) throw await this.toError(res);
    let parsed: unknown;
    try {
      parsed = await res.json();
    } catch {
      throw new ApiError({
        code: "invalid_response",
        message: "Server returned a response that is not JSON",
        status: res.status,
        requestId: res.headers.get("x-request-id"),
      });
    }
    if (!isEnvelope(parsed)) {
      throw new ApiError({
        code: "invalid_response",
        message: "Server response is not a StrataOCR envelope",
        status: res.status,
        requestId: res.headers.get("x-request-id"),
      });
    }
    if (parsed.error) {
      throw new ApiError({ code: parsed.error.code, message: parsed.error.message, status: res.status, requestId: parsed.meta.request_id });
    }
    return { data: parsed.data as T, meta: parsed.meta };
  }

  private async get<T>(path: string, query?: RequestOptions["query"], signal?: AbortSignal): Promise<T> {
    return (await this.request<T>("GET", path, { query, signal })).data;
  }

  private async page<T>(path: string, query: RequestOptions["query"], signal?: AbortSignal): Promise<Paged<T>> {
    const r = await this.request<T[]>("GET", path, { query, signal });
    const p = r.meta.pagination;
    return { items: r.data, total: p?.total ?? r.data.length, limit: p?.limit ?? r.data.length, offset: p?.offset ?? 0 };
  }

  // ------------------------------------------------------------ health / identity
  healthLive(signal?: AbortSignal) {
    return this.request<HealthLive>("GET", "/health/live", { anonymous: true, signal }).then((r) => r.data);
  }
  healthReady(signal?: AbortSignal) {
    return this.request<HealthReady>("GET", "/health/ready", { anonymous: true, signal }).then((r) => r.data);
  }
  me(signal?: AbortSignal) {
    return this.get<Identity>("/me", undefined, signal);
  }
  capabilities(signal?: AbortSignal) {
    return this.get<Capabilities>("/capabilities", undefined, signal);
  }
  system(signal?: AbortSignal) {
    return this.get<SystemInfo>("/system", undefined, signal);
  }

  // ------------------------------------------------------------ models
  models(signal?: AbortSignal) {
    return this.get<ModelFamily[]>("/models", undefined, signal);
  }
  modelVersions(family: string, signal?: AbortSignal) {
    return this.get<ModelVersion[]>(`/models/${encodeURIComponent(family)}/versions`, undefined, signal);
  }
  modelVersion(family: string, version: string, signal?: AbortSignal) {
    return this.get<ModelVersionDetail>(
      `/models/${encodeURIComponent(family)}/versions/${encodeURIComponent(version)}`,
      undefined,
      signal,
    );
  }

  // ------------------------------------------------------------ documents
  listDocuments(q: { limit?: number; offset?: number; status?: DocumentStatus | "" } = {}, signal?: AbortSignal) {
    return this.page<DocumentInfo>("/documents", q, signal);
  }
  getDocument(id: string, signal?: AbortSignal) {
    return this.get<DocumentInfo>(`/documents/${encodeURIComponent(id)}`, undefined, signal);
  }
  async uploadDocument(file: File, signal?: AbortSignal): Promise<DocumentInfo> {
    const form = new FormData();
    form.append("file", file, file.name);
    return (await this.request<DocumentInfo>("POST", "/documents", { form, signal })).data;
  }
  async deleteDocument(id: string): Promise<{ id: string; deleted: boolean }> {
    return (await this.request<{ id: string; deleted: boolean }>("DELETE", `/documents/${encodeURIComponent(id)}`)).data;
  }
  /** Rendered page image (PNG) for a stored document; geometry matches the OCR result page. */
  async pageImage(id: string, pageIndex: number): Promise<Blob> {
    const res = await this.send("GET", `/documents/${encodeURIComponent(id)}/pages/${pageIndex}/image`, {
      headers: { Accept: "image/png" },
    });
    if (!res.ok) throw await this.toError(res);
    return res.blob();
  }
  /** File export (not enveloped). Returns the body as a Blob plus a suggested filename. */
  async exportDocument(id: string, format: ExportFormat, opts: { table?: number } = {}): Promise<{ blob: Blob; filename: string }> {
    const res = await this.send("GET", `/documents/${encodeURIComponent(id)}/export`, {
      query: { format, table: opts.table },
      headers: { Accept: "*/*" },
    });
    if (!res.ok) throw await this.toError(res);
    const blob = await res.blob();
    const cd = res.headers.get("content-disposition") ?? "";
    const m = /filename="([^"]+)"/.exec(cd);
    const fallback = format === "table_csv" ? `${id}.table${opts.table ?? 0}.csv` : `${id}.${format}`;
    const filename = (m?.[1] ?? fallback).replace(/[^A-Za-z0-9._-]/g, "_");
    return { blob, filename };
  }
  /**
   * CSV export of one table. `tableIndex` counts table blocks across the whole document in page
   * order, then block order. The server answers 422 validation_failed when the table has merged
   * cells (csv_valid=false); that ApiError is propagated for display.
   */
  exportTable(id: string, tableIndex: number) {
    return this.exportDocument(id, "table_csv", { table: tableIndex });
  }

  // ------------------------------------------------------------ jobs
  async createJob(documentId: string, idempotencyKey: string = newIdempotencyKey()): Promise<Job> {
    return (
      await this.request<Job>("POST", "/ocr/jobs", {
        json: { document_id: documentId },
        headers: { "Idempotency-Key": idempotencyKey },
      })
    ).data;
  }
  listJobs(q: { limit?: number; offset?: number; status?: JobStatus | ""; document_id?: string } = {}, signal?: AbortSignal) {
    return this.page<Job>("/ocr/jobs", q, signal);
  }
  getJob(id: string, signal?: AbortSignal) {
    return this.get<Job>(`/ocr/jobs/${encodeURIComponent(id)}`, undefined, signal);
  }
  async cancelJob(id: string): Promise<Job> {
    return (await this.request<Job>("POST", `/ocr/jobs/${encodeURIComponent(id)}/cancel`)).data;
  }
  jobResult(id: string, signal?: AbortSignal) {
    return this.get<OCRResult>(`/ocr/jobs/${encodeURIComponent(id)}/result`, undefined, signal);
  }

  // ------------------------------------------------------------ admin
  experiments(signal?: AbortSignal) {
    return this.get<ExperimentRun[]>("/experiments", undefined, signal);
  }
  experimentMetrics(runId: string, signal?: AbortSignal) {
    return this.get<MetricPoint[]>(`/experiments/${encodeURIComponent(runId)}/metrics`, undefined, signal);
  }
  datasets(signal?: AbortSignal) {
    return this.get<DatasetInfo[]>("/datasets", undefined, signal);
  }
  listKeys(signal?: AbortSignal) {
    return this.get<ApiKeyInfo[]>("/admin/keys", undefined, signal);
  }
  async createKey(name: string, role: Role): Promise<CreatedApiKey> {
    return (await this.request<CreatedApiKey>("POST", "/admin/keys", { json: { name, role } })).data;
  }
  async revokeKey(id: string): Promise<ApiKeyInfo> {
    return (await this.request<ApiKeyInfo>("DELETE", `/admin/keys/${encodeURIComponent(id)}`)).data;
  }
}

/** Human-readable explanation for well-known error codes (docs/api/README.md). */
export function describeError(e: unknown): string {
  if (e instanceof ApiError) {
    const hints: Record<string, string> = {
      unauthorized: "The API key is missing, invalid or revoked.",
      forbidden: "Your role is not allowed to do this.",
      not_found: "Not found (it may have been deleted or belong to another workspace).",
      rate_limited: "Rate limit reached; wait a moment and retry.",
      queue_full: "The job queue is full; retry later.",
      model_unavailable: "No active detector/recognizer model is available on the server.",
      result_not_ready: "No succeeded OCR result exists yet.",
      limit_exceeded: "The file exceeds a server limit.",
      input_rejected: "The server rejected the input (unsupported or empty file).",
    };
    const hint = hints[e.code];
    return hint && hint !== e.message ? `${e.message} — ${hint}` : e.message;
  }
  if (e instanceof Error) return e.message;
  return "Unknown error";
}
