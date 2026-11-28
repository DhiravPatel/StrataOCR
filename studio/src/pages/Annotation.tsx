import { useId, useState, type FormEvent } from "react";
import { Link, useNavigate } from "react-router-dom";
import { ApiError } from "../api/client";
import type { AnnotationStatus } from "../api/types";
import { AnnotationExports } from "../components/AnnotationExports";
import { Button, Card, ErrorNotice, Loading, PageHeader, Pagination, StatusBadge } from "../components/ui";
import { useApi, useAuth } from "../lib/auth";
import { useAsync } from "../lib/hooks";
import { formatTime, shortHash } from "../lib/format";

const STATUSES: (AnnotationStatus | "")[] = ["", "draft", "submitted", "approved", "rejected"];
const LIMIT = 25;

/** Annotation list, "start annotating a page", and (admin) dataset exports. */
export function Annotation() {
  const api = useApi();
  const { can } = useAuth();
  const [status, setStatus] = useState<AnnotationStatus | "">("");
  const [offset, setOffset] = useState(0);
  const statusId = useId();
  const list = useAsync((s) => api.listAnnotations({ status, limit: LIMIT, offset }, s), [api, status, offset]);

  return (
    <>
      <PageHeader
        title="Annotation"
        description="Persistent, versioned corrections of OCR pages (text, geometry, attributes) with a four-eyes review workflow. Approved annotations can be exported by an admin as a dataset; they are never used for training automatically."
      />
      <div className="grid gap-4 xl:grid-cols-[minmax(0,3fr)_minmax(20rem,1fr)]">
        <Card title="Annotations">
          <div className="mb-3">
            <label htmlFor={statusId} className="block text-sm font-medium">
              Status
            </label>
            <select
              id={statusId}
              value={status}
              onChange={(e) => {
                setStatus(e.target.value as AnnotationStatus | "");
                setOffset(0);
              }}
              className="mt-1 rounded border border-slate-300 px-2 py-1 text-sm"
            >
              {STATUSES.map((s) => (
                <option key={s} value={s}>
                  {s || "all"}
                </option>
              ))}
            </select>
          </div>
          <ErrorNotice error={list.error} />
          {list.loading && !list.data ? <Loading /> : null}
          {list.data && list.data.items.length === 0 ? <p className="text-sm text-slate-600">No annotations{status ? ` with status ${status}` : ""}.</p> : null}
          {list.data && list.data.items.length > 0 ? (
            <div className="overflow-x-auto">
              <table className="w-full text-left text-sm" aria-label="Annotations">
                <thead className="border-b border-slate-200 text-xs uppercase text-slate-600">
                  <tr>
                    <th className="py-2 pr-3">Document</th>
                    <th className="py-2 pr-3">Page</th>
                    <th className="py-2 pr-3">Status</th>
                    <th className="py-2 pr-3">Revision</th>
                    <th className="py-2 pr-3">Updated</th>
                    <th className="py-2 pr-3">Review comment</th>
                  </tr>
                </thead>
                <tbody>
                  {list.data.items.map((a) => (
                    <tr key={a.id} className="border-b border-slate-100">
                      <td className="py-2 pr-3">
                        <Link className="text-blue-800 underline" to={`/annotation/${encodeURIComponent(a.id)}`} aria-label={`Open annotation of ${a.filename ?? a.document_id} page ${a.page_index + 1}`}>
                          {a.filename ?? shortHash(a.document_id)}
                        </Link>
                      </td>
                      <td className="py-2 pr-3">{a.page_index + 1}</td>
                      <td className="py-2 pr-3">
                        <StatusBadge status={a.status} />
                      </td>
                      <td className="py-2 pr-3">{a.current_revision}</td>
                      <td className="py-2 pr-3">{formatTime(a.updated_at)}</td>
                      <td className="max-w-xs truncate py-2 pr-3">{a.review_comment ?? "—"}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
              <Pagination offset={offset} limit={LIMIT} total={list.data.total} onChange={setOffset} />
            </div>
          ) : null}
        </Card>
        {can("annotations:write") ? <NewAnnotation /> : <Card title="New annotation"><p className="text-sm text-slate-700">Creating annotations requires the operator, reviewer or admin role.</p></Card>}
      </div>
      {can("annotations:export") ? (
        <div className="mt-4">
          <AnnotationExports />
        </div>
      ) : null}
    </>
  );
}

function NewAnnotation() {
  const api = useApi();
  const navigate = useNavigate();
  const docs = useAsync((s) => api.listDocuments({ limit: 100 }, s), [api]);
  const [docId, setDocId] = useState("");
  const [page, setPage] = useState(1);
  const [prefill, setPrefill] = useState<"result" | "empty">("result");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>(null);
  const [notReady, setNotReady] = useState(false);
  const [existing, setExisting] = useState<string | null>(null);
  const fid = { doc: useId(), page: useId(), prefill: useId() };

  const doc = docs.data?.items.find((d) => d.id === docId);
  const maxPage = doc?.pages ?? undefined;

  async function start(mode: "result" | "empty") {
    if (!docId) return;
    setBusy(true);
    setError(null);
    setNotReady(false);
    setExisting(null);
    try {
      const a = await api.createAnnotation(docId, page - 1, mode);
      navigate(`/annotation/${encodeURIComponent(a.id)}`);
    } catch (e) {
      if (e instanceof ApiError && e.code === "result_not_ready") {
        setNotReady(true);
      } else if (e instanceof ApiError && e.code === "conflict") {
        setError(e);
        try {
          const found = await api.listAnnotations({ document_id: docId, limit: 200 });
          setExisting(found.items.find((x) => x.page_index === page - 1)?.id ?? null);
        } catch {
          /* the error above is still shown */
        }
      } else {
        setError(e);
      }
    } finally {
      setBusy(false);
    }
  }

  function onSubmit(e: FormEvent) {
    e.preventDefault();
    void start(prefill);
  }

  return (
    <Card title="New annotation">
      <form aria-label="New annotation" onSubmit={onSubmit} className="space-y-3 text-sm">
        <ErrorNotice error={docs.error} title="Could not load documents" />
        <div>
          <label htmlFor={fid.doc} className="block font-medium">
            Document
          </label>
          <select id={fid.doc} value={docId} onChange={(e) => setDocId(e.target.value)} className="mt-1 w-full rounded border border-slate-300 px-2 py-1">
            <option value="">{docs.loading ? "Loading documents…" : "Choose a document"}</option>
            {(docs.data?.items ?? []).map((d) => (
              <option key={d.id} value={d.id}>
                {d.filename} · {d.status}
                {d.pages !== null ? ` · ${d.pages} page(s)` : ""}
              </option>
            ))}
          </select>
          <p className="mt-1 text-xs text-slate-600">The 100 most recent documents of this workspace.</p>
        </div>
        <div>
          <label htmlFor={fid.page} className="block font-medium">
            Page
          </label>
          <input
            id={fid.page}
            type="number"
            min={1}
            max={maxPage}
            value={page}
            onChange={(e) => setPage(Math.max(1, Math.floor(Number(e.target.value) || 1)))}
            className="mt-1 w-24 rounded border border-slate-300 px-2 py-1"
          />
        </div>
        <fieldset>
          <legend className="font-medium">Start from</legend>
          <label className="mt-1 flex items-center gap-2">
            <input type="radio" name={fid.prefill} value="result" checked={prefill === "result"} onChange={() => setPrefill("result")} />
            the latest succeeded OCR result (model output to correct)
          </label>
          <label className="flex items-center gap-2">
            <input type="radio" name={fid.prefill} value="empty" checked={prefill === "empty"} onChange={() => setPrefill("empty")} />
            an empty page
          </label>
        </fieldset>
        <Button type="submit" variant="primary" disabled={!docId || busy}>
          {busy ? "Starting…" : "Start annotation"}
        </Button>
      </form>
      {notReady ? (
        <div role="alert" className="mt-3 rounded-md border border-amber-400 bg-amber-50 p-3 text-sm text-amber-950">
          <p>This document has no succeeded OCR job to start from.</p>
          <Button className="mt-2" onClick={() => void start("empty")} disabled={busy}>
            Start with an empty page instead
          </Button>
        </div>
      ) : null}
      <div className="mt-3">
        <ErrorNotice error={error} title="Could not start the annotation" />
        {existing ? (
          <p className="mt-2 text-sm">
            <Link className="text-blue-800 underline" to={`/annotation/${encodeURIComponent(existing)}`}>
              Open the existing annotation of this page
            </Link>
          </p>
        ) : null}
      </div>
    </Card>
  );
}
