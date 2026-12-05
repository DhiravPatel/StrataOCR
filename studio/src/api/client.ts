// Typed client for the StrataOCR REST API v1. Studio talks to nothing else.
//
// Security notes:
// - The API key is supplied by a getter on every request and is only ever placed in the
//   Authorization header. It is never logged, never put in a URL, and never stored here.
// - Browser sessions (password sign-in) use an HttpOnly cookie the page cannot read. In that mode the
//   CSRF token (kept in memory by lib/auth.tsx, never persisted) is sent as X-CSRF-Token on every
//   state-changing request. API-key requests never carry it: the server ignores cookies when an
//   Authorization header is present.
// - Only relative paths under /api/v1 are requested (same origin; the dev/preview server or
//   a reverse proxy forwards them to the API).

import type {
  AnnotationContent,
  AnnotationExport,
  AnnotationRevision,
  AnnotationStatus,
  AnnotationSummary,
  AnnotationView,
  ExportCreate,
  ApiKeyInfo,
  AuditEvent,
  AuditQuery,
  CreatedUser,
  PasswordResetResult,
  LoginResponse,
  MfaChallenge,
  MfaEnrolledSession,
  MfaEnrollment,
  MfaPolicy,
  MfaPolicyValue,
  MfaResetResult,
  MfaStatus,
  RecoveryCodes,
  SessionInfo,
  UserInfo,
  Capabilities,
  CreatedApiKey,
  DatasetInfo,
  DocumentInfo,
  DocumentStatus,
  Envelope,
  EvaluationSummary,
  ExperimentRun,
  ExportFormat,
  HealthLive,
  HealthReady,
  Identity,
  Job,
  JobStatus,
  ProfileName,
  Meta,
  MetricPoint,
  ModelFamily,
  ModelVersion,
  ModelVersionDetail,
  OCRResult,
  Role,
  SystemInfo,
  VersionComparison,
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
  /** Send no Authorization / CSRF header (health endpoints, login, session probe). */
  anonymous?: boolean;
  /**
   * Do not treat a 401 as "the session ended". Used where the server answers 401 for a wrong second-factor code
   * while the session itself stays valid (the caller re-checks the session; see lib/auth.tsx).
   */
  keepSessionOn401?: boolean;
}

export interface ApiClientOptions {
  getKey: () => string | null;
  /** CSRF token of the current browser session (null in API-key mode or when signed out). */
  getCsrfToken?: () => string | null;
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

export const CSRF_HEADER = "X-CSRF-Token";
const SAFE_METHODS = new Set(["GET", "HEAD", "OPTIONS"]);

export function newIdempotencyKey(): string {
  const c = globalThis.crypto;
  if (c && typeof c.randomUUID === "function") return `studio-${c.randomUUID()}`;
  const bytes = new Uint8Array(16);
  c.getRandomValues(bytes);
  return `studio-${Array.from(bytes, (b) => b.toString(16).padStart(2, "0")).join("")}`;
}

export class ApiClient {
  private readonly getKey: () => string | null;
  private readonly getCsrfToken: () => string | null;
  private readonly fetchImpl: typeof fetch;
  private readonly baseUrl: string;
  private readonly onUnauthorized?: () => void;

  constructor(opts: ApiClientOptions) {
    this.getKey = opts.getKey;
    this.getCsrfToken = opts.getCsrfToken ?? (() => null);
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
    const m = method.toUpperCase();
    const key = opts.anonymous ? null : this.getKey();
    if (key) {
      headers.Authorization = `Bearer ${key}`;
    } else if (!opts.anonymous && !SAFE_METHODS.has(m)) {
      // Cookie-session mode: the synchronizer token must accompany every unsafe request.
      const csrf = this.getCsrfToken();
      if (csrf) headers[CSRF_HEADER] = csrf;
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
        method: m,
        headers,
        body,
        signal: opts.signal,
        // The session cookie is HttpOnly + SameSite=Strict + Path=/api/v1 and only ever sent same-origin.
        credentials: "same-origin",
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

  private async toError(res: Response, keepSessionOn401 = false): Promise<ApiError> {
    const headerRid = res.headers.get("x-request-id");
    const retryAfter = parseRetryAfter(res.headers.get("retry-after"));
    let parsed: unknown = null;
    try {
      parsed = await res.json();
    } catch {
      parsed = null;
    }
    if (res.status === 401 && !keepSessionOn401) this.onUnauthorized?.();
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
    if (!res.ok) throw await this.toError(res, opts.keepSessionOn401);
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

  // ------------------------------------------------------------ browser sessions
  /**
   * Password sign-in. Either sets the HttpOnly session cookie and returns the page's CSRF token, or (no cookie)
   * returns an MFA challenge for the second step: see isMfaChallenge().
   */
  async login(username: string, password: string): Promise<LoginResponse> {
    return (await this.request<LoginResponse>("POST", "/auth/login", { json: { username, password }, anonymous: true })).data;
  }
  /** Current cookie session (after a page reload). 401 when there is none. */
  session(signal?: AbortSignal) {
    return this.request<SessionInfo>("GET", "/auth/session", { anonymous: true, signal }).then((r) => r.data);
  }
  async logout(): Promise<void> {
    await this.request<{ signed_out: boolean }>("POST", "/auth/logout");
  }
  /** Change your own password. Other sessions are signed out; the returned CSRF token replaces the old one. */
  async changePassword(currentPassword: string, newPassword: string): Promise<SessionInfo> {
    return (
      await this.request<SessionInfo>("POST", "/auth/password", {
        json: { current_password: currentPassword, new_password: newPassword },
      })
    ).data;
  }

  // ------------------------------------------------------------ two-factor authentication (TOTP)
  /** Second sign-in step: a 6-digit authenticator code or a recovery code. Sets the session cookie. */
  async mfaVerify(challenge: string, code: string): Promise<SessionInfo> {
    return (await this.request<SessionInfo>("POST", "/auth/mfa/verify", { json: { challenge, code }, anonymous: true })).data;
  }
  /**
   * Start enrolling an authenticator. With `challenge` (from a login that answered next=mfa_enroll) the request is
   * anonymous; without it, it belongs to the signed-in session (CSRF header).
   */
  async mfaEnrollStart(challenge?: string): Promise<MfaEnrollment> {
    const opts: RequestOptions = challenge ? { json: { challenge }, anonymous: true } : { json: {} };
    return (await this.request<MfaEnrollment>("POST", "/auth/mfa/enroll/start", opts)).data;
  }
  /** Activate the pending authenticator. Returns a NEW session (new CSRF token) and recovery codes shown once. */
  async mfaEnrollConfirm(code: string, challenge?: string): Promise<MfaEnrolledSession> {
    const opts: RequestOptions = challenge
      ? { json: { challenge, code }, anonymous: true }
      : { json: { code }, keepSessionOn401: true };
    return (await this.request<MfaEnrolledSession>("POST", "/auth/mfa/enroll/confirm", opts)).data;
  }
  mfaStatus(signal?: AbortSignal) {
    return this.get<MfaStatus>("/auth/mfa", undefined, signal);
  }
  /** Replace all recovery codes; needs a current 6-digit authenticator code. */
  async mfaRegenerateRecoveryCodes(code: string): Promise<RecoveryCodes> {
    return (await this.request<RecoveryCodes>("POST", "/auth/mfa/recovery-codes", { json: { code }, keepSessionOn401: true })).data;
  }
  /** Turn off your own MFA. Every session is signed out and a new one (new CSRF token) is returned. */
  async mfaDisable(currentPassword: string, code: string): Promise<SessionInfo> {
    return (
      await this.request<SessionInfo>("POST", "/auth/mfa/disable", {
        json: { current_password: currentPassword, code },
        keepSessionOn401: true,
      })
    ).data;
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
  /** Held-out evaluation reports (summaries) of one version; `models:read`. */
  modelEvaluations(family: string, version: string, signal?: AbortSignal) {
    return this.get<EvaluationSummary[]>(
      `/models/${encodeURIComponent(family)}/versions/${encodeURIComponent(version)}/evaluations`,
      undefined,
      signal,
    );
  }
  /**
   * Compare version `b` against `a` on every held-out split both were evaluated on (byte-identical annotations).
   * 422 when a == b; 404 for an unknown version or when neither version has a report.
   */
  compareVersions(family: string, a: string, b: string, signal?: AbortSignal) {
    return this.get<VersionComparison>(`/models/${encodeURIComponent(family)}/compare`, { a, b }, signal);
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
  async createJob(documentId: string, idempotencyKey: string = newIdempotencyKey(), profile?: ProfileName): Promise<Job> {
    return (
      await this.request<Job>("POST", "/ocr/jobs", {
        json: profile ? { document_id: documentId, profile } : { document_id: documentId },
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
  /** Run a failed, cancelled or partial job again (same document and profile). 409 at the server's attempt limit. */
  async retryJob(id: string): Promise<Job> {
    return (await this.request<Job>("POST", `/ocr/jobs/${encodeURIComponent(id)}/retry`)).data;
  }
  jobResult(id: string, signal?: AbortSignal) {
    return this.get<OCRResult>(`/ocr/jobs/${encodeURIComponent(id)}/result`, undefined, signal);
  }

  // ------------------------------------------------------------ annotations (T-035)
  listAnnotations(
    q: { limit?: number; offset?: number; status?: AnnotationStatus | ""; document_id?: string } = {},
    signal?: AbortSignal,
  ) {
    return this.page<AnnotationSummary>("/annotations", q, signal);
  }
  /** Start annotating one page. 409 `conflict` if it already has one; 409 `result_not_ready` for prefill=result without a succeeded job. */
  async createAnnotation(documentId: string, pageIndex: number, prefill: "result" | "empty" = "result"): Promise<AnnotationView> {
    return (
      await this.request<AnnotationView>("POST", "/annotations", { json: { document_id: documentId, page_index: pageIndex, prefill } })
    ).data;
  }
  getAnnotation(id: string, revision?: number, signal?: AbortSignal) {
    return this.get<AnnotationView>(`/annotations/${encodeURIComponent(id)}`, { revision }, signal);
  }
  annotationRevisions(id: string, signal?: AbortSignal) {
    return this.get<AnnotationRevision[]>(`/annotations/${encodeURIComponent(id)}/revisions`, undefined, signal);
  }
  /** Save a new revision (optimistic concurrency: 409 when `baseRevision` is not the current revision). */
  async saveAnnotation(id: string, baseRevision: number, content: AnnotationContent, comment?: string): Promise<AnnotationView> {
    const json: Record<string, unknown> = { base_revision: baseRevision, content };
    if (comment && comment.trim()) json.comment = comment.trim();
    return (await this.request<AnnotationView>("PUT", `/annotations/${encodeURIComponent(id)}`, { json })).data;
  }
  async submitAnnotation(id: string, revision: number): Promise<AnnotationSummary> {
    return (await this.request<AnnotationSummary>("POST", `/annotations/${encodeURIComponent(id)}/submit`, { json: { revision } })).data;
  }
  async approveAnnotation(id: string, revision: number, comment?: string): Promise<AnnotationSummary> {
    const json: Record<string, unknown> = { revision };
    if (comment && comment.trim()) json.comment = comment.trim();
    return (await this.request<AnnotationSummary>("POST", `/annotations/${encodeURIComponent(id)}/approve`, { json })).data;
  }
  async rejectAnnotation(id: string, revision: number, comment: string): Promise<AnnotationSummary> {
    return (
      await this.request<AnnotationSummary>("POST", `/annotations/${encodeURIComponent(id)}/reject`, { json: { revision, comment } })
    ).data;
  }
  /** Restore an earlier revision as a new revision. */
  async revertAnnotation(id: string, baseRevision: number, restoreRevision: number): Promise<AnnotationView> {
    return (
      await this.request<AnnotationView>("POST", `/annotations/${encodeURIComponent(id)}/revert`, {
        json: { base_revision: baseRevision, restore_revision: restoreRevision },
      })
    ).data;
  }
  listAnnotationExports(signal?: AbortSignal) {
    return this.get<AnnotationExport[]>("/annotations/exports", undefined, signal);
  }
  async createAnnotationExport(body: ExportCreate): Promise<AnnotationExport> {
    return (await this.request<AnnotationExport>("POST", "/annotations/exports", { json: body })).data;
  }
  getAnnotationExport(id: string, signal?: AbortSignal) {
    return this.get<AnnotationExport>(`/annotations/exports/${encodeURIComponent(id)}`, undefined, signal);
  }
  async deleteAnnotationExport(id: string): Promise<AnnotationExport> {
    return (await this.request<AnnotationExport>("DELETE", `/annotations/exports/${encodeURIComponent(id)}`)).data;
  }
  /** Dataset archive (application/gzip, not enveloped), fetched with the normal auth headers. */
  async downloadAnnotationExport(id: string): Promise<{ blob: Blob; filename: string; sha256: string | null }> {
    const res = await this.send("GET", `/annotations/exports/${encodeURIComponent(id)}/download`, { headers: { Accept: "application/gzip" } });
    if (!res.ok) throw await this.toError(res);
    const blob = await res.blob();
    const m = /filename="([^"]+)"/.exec(res.headers.get("content-disposition") ?? "");
    const filename = (m?.[1] ?? `annotations-${id}.tar.gz`).replace(/[^A-Za-z0-9._-]/g, "_");
    return { blob, filename, sha256: res.headers.get("x-content-sha256") };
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
  listUsers(signal?: AbortSignal) {
    return this.get<UserInfo[]>("/admin/users", undefined, signal);
  }
  /** Omit `password` to have the server generate a one-time password (returned once in the response). */
  async createUser(body: { username: string; role: Role; display_name?: string; password?: string }): Promise<CreatedUser> {
    return (await this.request<CreatedUser>("POST", "/admin/users", { json: body })).data;
  }
  async updateUser(id: string, body: { role?: Role; disabled?: boolean; display_name?: string }): Promise<UserInfo> {
    return (await this.request<UserInfo>("PATCH", `/admin/users/${encodeURIComponent(id)}`, { json: body })).data;
  }
  async resetUserPassword(id: string, password?: string): Promise<PasswordResetResult> {
    const json = password === undefined ? {} : { password };
    return (await this.request<PasswordResetResult>("POST", `/admin/users/${encodeURIComponent(id)}/password`, { json })).data;
  }
  /** Remove another user's MFA (lost device); signs them out. 403 for yourself. */
  async resetUserMfa(id: string): Promise<MfaResetResult> {
    return (await this.request<MfaResetResult>("POST", `/admin/users/${encodeURIComponent(id)}/mfa/reset`)).data;
  }
  mfaPolicy(signal?: AbortSignal) {
    return this.get<MfaPolicy>("/admin/security/mfa-policy", undefined, signal);
  }
  async setMfaPolicy(requireMfaFor: MfaPolicyValue): Promise<MfaPolicy> {
    return (await this.request<MfaPolicy>("PUT", "/admin/security/mfa-policy", { json: { require_mfa_for: requireMfaFor } })).data;
  }
  listAudit(q: AuditQuery = {}, signal?: AbortSignal) {
    return this.page<AuditEvent>("/audit", { ...q }, signal);
  }
}

/** True when POST /auth/login answered with a second-factor challenge instead of a session. */
export function isMfaChallenge(r: LoginResponse): r is MfaChallenge {
  return (r as Partial<MfaChallenge>).mfa_required === true;
}

/** Human-readable explanation for well-known error codes (docs/api/README.md). */
export function describeError(e: unknown): string {
  if (e instanceof ApiError) {
    const hints: Record<string, string> = {
      unauthorized: "Sign-in credentials are missing, invalid, revoked or expired.",
      csrf_failed: "The request was refused as a possible cross-site request; reload the page and try again.",
      forbidden: "Your role is not allowed to do this.",
      not_found: "Not found (it may have been deleted or belong to another workspace).",
      rate_limited: "Rate limit reached; wait a moment and retry.",
      queue_full: "The job queue is full; retry later.",
      model_unavailable: "No active detector/recognizer model is available on the server.",
      result_not_ready: "No succeeded OCR result exists yet.",
      limit_exceeded: "The file exceeds a server limit.",
      input_rejected: "The server rejected the input (unsupported or empty file).",
      mfa_unavailable: "Two-factor authentication cannot be checked on this server. Ask an admin to reset your MFA.",
    };
    // "forbidden" is also used for a wrong current password or acting on yourself: only add the role hint
    // when the server message is about the role.
    // A wrong authentication code or an expired sign-in step is also "unauthorized"; the server message says enough.
    const hint =
      (e.code === "forbidden" && !/^role '/.test(e.message)) || (e.code === "unauthorized" && /authentication code|challenge/.test(e.message))
        ? undefined
        : hints[e.code];
    return hint && hint !== e.message ? `${e.message} — ${hint}` : e.message;
  }
  if (e instanceof Error) return e.message;
  return "Unknown error";
}
