import { useEffect, useId, useRef, useState, type ChangeEvent } from "react";
import { useSearchParams } from "react-router-dom";
import { ApiError, newIdempotencyKey } from "../api/client";
import type { DocumentInfo, Job, Limits, OCRResult, ProfileName } from "../api/types";
import { useApi, useAuth } from "../lib/auth";
import { formatBytes, formatTime } from "../lib/format";
import { ResultViewer } from "../components/ResultViewer";
import { Button, Card, ErrorNotice, ExperimentalBanner, KeyValue, LiveStatus, PageHeader, StatusBadge } from "../components/ui";

const TERMINAL = new Set(["succeeded", "partial", "failed", "cancelled"]);
/** Statuses with a stored result; a partial result has pages that carry an error. */
const WITH_RESULT = new Set(["succeeded", "partial"]);
const RETRYABLE = new Set(["failed", "cancelled", "partial"]);
const POLL_MS = 1000;

/** Client-side mirror of the server's upload limits (the server still enforces them). */
export function checkFile(file: File, limits: Limits | undefined, mimeTypes: string[] | undefined): { error?: string; warning?: string } {
  if (file.size === 0) return { error: "The file is empty." };
  if (limits && file.size > limits.max_upload_bytes) {
    return { error: `File is ${formatBytes(file.size)}; the server limit is ${formatBytes(limits.max_upload_bytes)}.` };
  }
  if (mimeTypes && file.type && !mimeTypes.includes(file.type)) {
    return { warning: `Browser reports type "${file.type}", which is not in the server's accepted list (${mimeTypes.join(", ")}). The server sniffs the content and may reject it.` };
  }
  return {};
}

export function Workspace() {
  const api = useApi();
  const { capabilities, can } = useAuth();
  const [params, setParams] = useSearchParams();
  const fileInputId = useId();
  const profileId = useId();
  const [profile, setProfile] = useState<ProfileName>("balanced");

  const [file, setFile] = useState<File | null>(null);
  const [objectUrl, setObjectUrl] = useState<string | null>(null);
  const [fileCheck, setFileCheck] = useState<{ error?: string; warning?: string }>({});
  const [doc, setDoc] = useState<DocumentInfo | null>(null);
  const [job, setJob] = useState<Job | null>(null);
  const [result, setResult] = useState<OCRResult | null>(null);
  const [status, setStatus] = useState("");
  const [error, setError] = useState<unknown>(null);
  const [busy, setBusy] = useState(false);
  const pollRef = useRef<number | null>(null);

  const canWrite = can("documents:write") && can("jobs:write");
  const docParam = params.get("document");

  // Revoke object URLs we created.
  useEffect(() => () => {
    if (objectUrl) URL.revokeObjectURL(objectUrl);
  }, [objectUrl]);

  useEffect(() => () => {
    if (pollRef.current) window.clearTimeout(pollRef.current);
  }, []);

  // Open an existing document (from Documents / Jobs): show its latest succeeded result.
  useEffect(() => {
    if (!docParam || (doc && doc.id === docParam)) return;
    const ctrl = new AbortController();
    setFile(null);
    setObjectUrl(null);
    setResult(null);
    setJob(null);
    setError(null);
    setStatus("Loading document…");
    (async () => {
      const d = await api.getDocument(docParam, ctrl.signal);
      setDoc(d);
      const ok = await api.listJobs({ document_id: docParam, status: "succeeded", limit: 1 }, ctrl.signal);
      const latest = ok.items[0] ?? (await api.listJobs({ document_id: docParam, limit: 1 }, ctrl.signal)).items[0];
      if (!latest) {
        setStatus("This document has no OCR jobs yet.");
        return;
      }
      setJob(latest);
      if (WITH_RESULT.has(latest.status)) {
        setResult(await api.jobResult(latest.id, ctrl.signal));
        setStatus(latest.status === "partial" ? "Loaded latest result (partial: some pages failed)." : "Loaded latest succeeded result.");
      } else if (!TERMINAL.has(latest.status)) {
        setStatus(`Latest job is ${latest.status}; polling…`);
        poll(latest.id);
      } else {
        setStatus(`Latest job ${latest.status}${latest.error ? ` (${latest.error.code})` : ""}; no succeeded result.`);
      }
    })().catch((e: unknown) => {
      if (!ctrl.signal.aborted) {
        setError(e);
        setStatus("");
      }
    });
    return () => ctrl.abort();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [docParam, api]);

  function onPick(e: ChangeEvent<HTMLInputElement>) {
    const f = e.target.files?.[0] ?? null;
    setFile(f);
    setError(null);
    setResult(null);
    setJob(null);
    setDoc(null);
    setStatus("");
    if (objectUrl) URL.revokeObjectURL(objectUrl);
    setObjectUrl(f && f.type !== "application/pdf" && f.type.startsWith("image/") ? URL.createObjectURL(f) : null);
    setFileCheck(f ? checkFile(f, capabilities?.limits, capabilities?.input_mime_types) : {});
    if (docParam) setParams({}, { replace: true });
  }

  function poll(jobId: string) {
    if (pollRef.current) window.clearTimeout(pollRef.current);
    const tick = async () => {
      try {
        const j = await api.getJob(jobId);
        setJob(j);
        if (WITH_RESULT.has(j.status)) {
          setStatus(`Job ${j.status}. Fetching result…`);
          setResult(await api.jobResult(j.id));
          setStatus(j.status === "partial" ? "Result loaded. Some pages failed; their errors are shown on those pages." : "Result loaded.");
          return;
        }
        if (TERMINAL.has(j.status)) {
          setStatus(`Job ${j.status}${j.error ? `: ${j.error.code} — ${j.error.message}` : ""}.`);
          return;
        }
        setStatus(`Job ${j.status}${j.cancel_requested ? " (cancel requested)" : ""}…`);
        pollRef.current = window.setTimeout(() => void tick(), POLL_MS);
      } catch (e) {
        setError(e);
        // Back off on rate limiting instead of failing outright.
        if (e instanceof ApiError && e.code === "rate_limited") {
          pollRef.current = window.setTimeout(() => void tick(), (e.retryAfter ?? 5) * 1000);
        }
      }
    };
    void tick();
  }

  async function runOcr() {
    if (!file || fileCheck.error) return;
    setBusy(true);
    setError(null);
    setResult(null);
    try {
      setStatus(`Uploading ${file.name}…`);
      const d = await api.uploadDocument(file);
      setDoc(d);
      setStatus("Uploaded. Creating OCR job…");
      const j = await api.createJob(d.id, newIdempotencyKey(), profile);
      setJob(j);
      setStatus(`Job ${j.status}…`);
      poll(j.id);
    } catch (e) {
      setError(e);
      setStatus("");
    } finally {
      setBusy(false);
    }
  }

  async function retry() {
    if (!job) return;
    setError(null);
    try {
      const j = await api.retryJob(job.id);
      setJob(j);
      setResult(null);
      setStatus(`Retry queued (attempt ${j.attempts ?? "?"}).`);
      poll(j.id);
    } catch (e) {
      setError(e);
    }
  }

  async function cancel() {
    if (!job) return;
    try {
      const j = await api.cancelJob(job.id);
      setJob(j);
      setStatus(`Cancel requested; job is ${j.status}.`);
    } catch (e) {
      setError(e);
    }
  }

  const isPdf = (doc?.mime ?? file?.type) === "application/pdf";
  // Shown only when the server-rendered page image (GET /documents/{id}/pages/{n}/image) could not be loaded.
  const noImageReason = isPdf || !file
    ? "The page image could not be loaded from the server (it may still be rendering, the document may have been deleted, or rendering failed). Polygons are drawn on a blank page of the same size."
    : undefined;
  const nonStableModels = result ? Object.values(result.models).filter((m) => m.status !== "stable" || m.smoke_test) : [];

  return (
    <>
      <PageHeader
        title="OCR Workspace"
        description="Upload an image or PDF, run an OCR job on the server, then inspect polygons, text, scores and warnings."
      />
      {nonStableModels.length > 0 ? <ExperimentalBanner /> : null}

      <div className="grid gap-4 lg:grid-cols-2">
        <Card title="1. Choose a file">
          {!canWrite ? (
            <p className="text-sm text-slate-700">Uploading and creating jobs requires the operator or admin role. You can still open existing documents from Documents.</p>
          ) : (
            <>
              <label htmlFor={fileInputId} className="block text-sm font-medium">
                Image or PDF
              </label>
              <input
                id={fileInputId}
                type="file"
                accept={(capabilities?.input_mime_types ?? ["image/*", "application/pdf"]).join(",")}
                onChange={onPick}
                className="mt-1 block w-full text-sm file:mr-3 file:rounded file:border file:border-slate-300 file:bg-white file:px-3 file:py-1.5"
              />
              {capabilities ? (
                <p className="mt-1 text-xs text-slate-600">
                  Server limits: {formatBytes(capabilities.limits.max_upload_bytes)} per file, ≤{capabilities.limits.max_pdf_pages} PDF pages, ≤
                  {capabilities.limits.max_side}px per side, ≤{(capabilities.limits.max_pixels / 1e6).toFixed(0)} MP.
                </p>
              ) : null}
              {file ? (
                <p className="mt-2 text-sm">
                  Selected: <span className="font-medium">{file.name}</span> ({formatBytes(file.size)})
                </p>
              ) : null}
              {fileCheck.error ? (
                <p role="alert" className="mt-2 text-sm font-medium text-red-800">
                  {fileCheck.error}
                </p>
              ) : null}
              {fileCheck.warning ? <p className="mt-2 text-sm text-amber-900">{fileCheck.warning}</p> : null}
              {capabilities?.profiles?.length ? (
                <div className="mt-3">
                  <label htmlFor={profileId} className="block text-sm font-medium">
                    Profile
                  </label>
                  <select
                    id={profileId}
                    value={profile}
                    onChange={(e) => setProfile(e.target.value as ProfileName)}
                    className="mt-1 rounded border border-slate-400 px-2 py-1 text-sm"
                    aria-describedby={`${profileId}-help`}
                  >
                    {capabilities.profiles.map((p) => (
                      <option key={p.name} value={p.name}>
                        {p.name}
                        {p.default ? " (default)" : ""}
                      </option>
                    ))}
                  </select>
                  <p id={`${profileId}-help`} className="mt-1 text-xs text-slate-600">
                    {capabilities.profiles.find((p) => p.name === profile)?.description}
                  </p>
                </div>
              ) : null}
              <div className="mt-3">
                <Button variant="primary" onClick={() => void runOcr()} disabled={!file || !!fileCheck.error || busy || (!!job && !TERMINAL.has(job.status))}>
                  Upload and run OCR
                </Button>
              </div>
            </>
          )}
        </Card>

        <Card title="2. Job status">
          <LiveStatus>{status || "Idle."}</LiveStatus>
          <ErrorNotice error={error} />
          {doc ? (
            <div className="mt-2">
              <KeyValue
                items={[
                  ["Document", <span className="font-mono text-xs">{doc.id}</span>],
                  ["File", `${doc.filename} · ${doc.mime} · ${formatBytes(doc.bytes)}`],
                  ["Pages", doc.pages === null ? "unknown until processed" : String(doc.pages)],
                ]}
              />
            </div>
          ) : null}
          {job ? (
            <div className="mt-2">
              <KeyValue
                items={[
                  ["Job", <span className="font-mono text-xs">{job.id}</span>],
                  ["Status", <StatusBadge status={job.status} />],
                  ["Profile", job.profile ?? "balanced"],
                  ["Attempts", String(job.attempts ?? 1)],
                  ["Progress", job.progress.fraction === null ? `${job.progress.stage} (per-page progress not reported by the API)` : `${Math.round(job.progress.fraction * 100)}%`],
                  ["Error", job.error ? `${job.error.code}: ${job.error.message}` : "—"],
                  ["Created", formatTime(job.created_at)],
                  ["Finished", formatTime(job.finished_at)],
                ]}
              />
              {!TERMINAL.has(job.status) && can("jobs:write") ? (
                <Button className="mt-2" variant="danger" onClick={() => void cancel()} disabled={job.cancel_requested}>
                  {job.cancel_requested ? "Cancel requested" : "Cancel job"}
                </Button>
              ) : null}
              {RETRYABLE.has(job.status) && can("jobs:write") ? (
                <Button className="mt-2" onClick={() => void retry()}>
                  Retry job
                </Button>
              ) : null}
            </div>
          ) : null}
        </Card>
      </div>

      {result ? (
        <div className="mt-6">
          <h2 className="mb-3 text-lg font-semibold">3. Result</h2>
          <ResultViewer
            result={result}
            imageUrl={isPdf ? null : objectUrl}
            noImageReason={noImageReason}
            documentId={doc?.id ?? result.document_id}
            exportFormats={capabilities?.export_formats ?? ["json", "txt", "md", "csv", "html"]}
            canExport={can("results:export")}
          />
        </div>
      ) : null}
    </>
  );
}
