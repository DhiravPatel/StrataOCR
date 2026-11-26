import { useId, useState } from "react";
import { Link } from "react-router-dom";
import type { DocumentInfo, DocumentStatus } from "../api/types";
import { useApi, useAuth } from "../lib/auth";
import { useAsync } from "../lib/hooks";
import { formatBytes, formatTime, shortHash } from "../lib/format";
import { Button, Card, ConfirmDialog, ErrorNotice, KeyValue, Loading, PageHeader, Pagination, StatusBadge } from "../components/ui";

const STATUSES: (DocumentStatus | "")[] = ["", "uploaded", "queued", "running", "succeeded", "failed", "cancelled"];
const LIMIT = 25;

export function Documents() {
  const api = useApi();
  const { can } = useAuth();
  const [offset, setOffset] = useState(0);
  const [status, setStatus] = useState<DocumentStatus | "">("");
  const [query, setQuery] = useState("");
  const [selected, setSelected] = useState<DocumentInfo | null>(null);
  const [toDelete, setToDelete] = useState<DocumentInfo | null>(null);
  const [deleting, setDeleting] = useState(false);
  const [deleteError, setDeleteError] = useState<unknown>(null);
  const [notice, setNotice] = useState("");
  const searchId = useId();
  const statusId = useId();

  const list = useAsync((s) => api.listDocuments({ limit: LIMIT, offset, status }, s), [api, offset, status]);
  const jobs = useAsync(
    (s) => api.listJobs({ document_id: selected?.id ?? "", limit: 20 }, s),
    [api, selected?.id],
    !!selected,
  );

  const q = query.trim().toLowerCase();
  const items = (list.data?.items ?? []).filter((d) => !q || d.filename.toLowerCase().includes(q));

  async function confirmDelete() {
    if (!toDelete) return;
    setDeleting(true);
    setDeleteError(null);
    try {
      await api.deleteDocument(toDelete.id);
      setNotice(`Deleted ${toDelete.filename}.`);
      if (selected?.id === toDelete.id) setSelected(null);
      setToDelete(null);
      list.reload();
    } catch (e) {
      setDeleteError(e);
    } finally {
      setDeleting(false);
    }
  }

  return (
    <>
      <PageHeader title="Documents" description="Documents uploaded to this workspace. Filename search filters the currently loaded page only (the API has no server-side search)." />
      <div className="mb-3 flex flex-wrap items-end gap-3">
        <div>
          <label htmlFor={searchId} className="block text-sm font-medium">
            Filter by filename (this page)
          </label>
          <input
            id={searchId}
            type="search"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            className="mt-1 rounded border border-slate-400 px-2 py-1 text-sm"
          />
        </div>
        <div>
          <label htmlFor={statusId} className="block text-sm font-medium">
            Status
          </label>
          <select
            id={statusId}
            value={status}
            onChange={(e) => {
              setStatus(e.target.value as DocumentStatus | "");
              setOffset(0);
            }}
            className="mt-1 rounded border border-slate-400 px-2 py-1 text-sm"
          >
            {STATUSES.map((s) => (
              <option key={s} value={s}>
                {s || "any"}
              </option>
            ))}
          </select>
        </div>
        <Button onClick={list.reload}>Refresh</Button>
      </div>
      <p role="status" aria-live="polite" className="mb-2 text-sm text-green-900">
        {notice}
      </p>
      <div className="grid gap-4 xl:grid-cols-[minmax(0,3fr)_minmax(0,2fr)]">
        <Card>
          {list.loading ? <Loading /> : null}
          <ErrorNotice error={list.error} />
          {list.data ? (
            <>
              <table className="w-full text-left text-sm">
                <caption className="sr-only">Documents</caption>
                <thead className="text-slate-600">
                  <tr>
                    <th scope="col" className="py-1 pr-2">Filename</th>
                    <th scope="col" className="py-1 pr-2">Type</th>
                    <th scope="col" className="py-1 pr-2">Size</th>
                    <th scope="col" className="py-1 pr-2">Status</th>
                    <th scope="col" className="py-1 pr-2">Created</th>
                    <th scope="col" className="py-1"><span className="sr-only">Actions</span></th>
                  </tr>
                </thead>
                <tbody>
                  {items.map((d) => (
                    <tr key={d.id} className={`border-t border-slate-100 ${selected?.id === d.id ? "bg-blue-50" : ""}`}>
                      <td className="py-1 pr-2">
                        <button type="button" className="text-left text-blue-800 underline" onClick={() => setSelected(d)}>
                          {d.filename}
                        </button>
                      </td>
                      <td className="py-1 pr-2">{d.mime}</td>
                      <td className="py-1 pr-2">{formatBytes(d.bytes)}</td>
                      <td className="py-1 pr-2"><StatusBadge status={d.status} /></td>
                      <td className="py-1 pr-2">{formatTime(d.created_at)}</td>
                      <td className="py-1">
                        {can("documents:delete") ? (
                          <Button variant="ghost" onClick={() => setToDelete(d)} aria-label={`Delete ${d.filename}`}>
                            Delete
                          </Button>
                        ) : null}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
              {items.length === 0 ? <p className="mt-2 text-sm text-slate-600">No documents match.</p> : null}
              <Pagination offset={offset} limit={LIMIT} total={list.data.total} onChange={setOffset} />
            </>
          ) : null}
        </Card>

        <Card title="Detail">
          {!selected ? (
            <p className="text-sm text-slate-600">Select a document to see its details and jobs.</p>
          ) : (
            <>
              <KeyValue
                items={[
                  ["ID", <span className="font-mono text-xs">{selected.id}</span>],
                  ["Filename", selected.filename],
                  ["MIME", selected.mime],
                  ["Size", formatBytes(selected.bytes)],
                  ["Pages", selected.pages === null ? "—" : String(selected.pages)],
                  ["SHA-256", <span className="font-mono text-xs" title={selected.sha256}>{shortHash(selected.sha256, 16)}</span>],
                  ["Created", formatTime(selected.created_at)],
                  ["Status", <StatusBadge status={selected.status} />],
                ]}
              />
              <div className="mt-3 flex gap-2">
                <Link className="rounded-md bg-blue-700 px-3 py-1.5 text-sm font-medium text-white hover:bg-blue-800" to={`/workspace?document=${encodeURIComponent(selected.id)}`}>
                  Open result in workspace
                </Link>
              </div>
              <h3 className="mt-4 text-sm font-semibold">Jobs</h3>
              {jobs.loading ? <Loading /> : null}
              <ErrorNotice error={jobs.error} />
              <ul className="mt-1 space-y-1 text-sm">
                {(jobs.data?.items ?? []).map((j) => (
                  <li key={j.id} className="flex flex-wrap items-center gap-2">
                    <span className="font-mono text-xs">{j.id}</span>
                    <StatusBadge status={j.status} />
                    {j.error ? <span className="font-mono text-xs">{j.error.code}</span> : null}
                    <span className="text-xs text-slate-600">{formatTime(j.created_at)}</span>
                  </li>
                ))}
                {jobs.data && jobs.data.items.length === 0 ? <li className="text-slate-600">No jobs.</li> : null}
              </ul>
            </>
          )}
        </Card>
      </div>

      <ConfirmDialog
        open={!!toDelete}
        title="Delete document?"
        confirmLabel="Delete permanently"
        busy={deleting}
        onConfirm={() => void confirmDelete()}
        onCancel={() => {
          setToDelete(null);
          setDeleteError(null);
        }}
      >
        <p>
          This deletes <strong>{toDelete?.filename}</strong>, its upload and all OCR results on the server, and cancels its queued jobs. This
          cannot be undone.
        </p>
        <div className="mt-2">
          <ErrorNotice error={deleteError} title="Delete failed" />
        </div>
      </ConfirmDialog>
    </>
  );
}
