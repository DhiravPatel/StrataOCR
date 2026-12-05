import { useId, useState } from "react";
import { Link } from "react-router-dom";
import type { JobStatus } from "../api/types";
import { useApi, useAuth } from "../lib/auth";
import { useAsync, useInterval } from "../lib/hooks";
import { formatTime } from "../lib/format";
import { Button, Card, ErrorNotice, Loading, PageHeader, Pagination, StatusBadge } from "../components/ui";

const STATUSES: (JobStatus | "")[] = ["", "queued", "running", "succeeded", "partial", "failed", "cancelled"];
const RETRYABLE = new Set<JobStatus>(["failed", "cancelled", "partial"]);
const LIMIT = 25;
const REFRESH_MS = 5000;

function duration(start: string | null, end: string | null): string {
  if (!start) return "—";
  const a = new Date(start).getTime();
  const b = end ? new Date(end).getTime() : Date.now();
  if (!Number.isFinite(a) || !Number.isFinite(b)) return "—";
  const s = Math.max(0, (b - a) / 1000);
  return s < 60 ? `${s.toFixed(1)} s` : `${Math.floor(s / 60)} min ${Math.round(s % 60)} s`;
}

export function Jobs() {
  const api = useApi();
  const { can } = useAuth();
  const [offset, setOffset] = useState(0);
  const [status, setStatus] = useState<JobStatus | "">("");
  const [auto, setAuto] = useState(true);
  const [actionError, setActionError] = useState<unknown>(null);
  const [notice, setNotice] = useState("");
  const statusId = useId();
  const autoId = useId();

  const list = useAsync((s) => api.listJobs({ limit: LIMIT, offset, status }, s), [api, offset, status]);
  useInterval(list.reload, REFRESH_MS, auto);

  async function retry(id: string) {
    setActionError(null);
    try {
      const j = await api.retryJob(id);
      setNotice(`Job ${id} queued again (attempt ${j.attempts ?? "?"}).`);
      list.reload();
    } catch (e) {
      setActionError(e);
    }
  }

  async function cancel(id: string) {
    setActionError(null);
    try {
      const j = await api.cancelJob(id);
      setNotice(`Cancel requested for job ${id}; status ${j.status}.`);
      list.reload();
    } catch (e) {
      setActionError(e);
    }
  }

  return (
    <>
      <PageHeader
        title="Batch Jobs"
        description="OCR jobs in this workspace. Progress is reported per stage; the API does not report per-page progress for running jobs."
      />
      <div className="mb-3 flex flex-wrap items-end gap-4">
        <div>
          <label htmlFor={statusId} className="block text-sm font-medium">
            Status
          </label>
          <select
            id={statusId}
            value={status}
            onChange={(e) => {
              setStatus(e.target.value as JobStatus | "");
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
        <label htmlFor={autoId} className="flex items-center gap-2 text-sm">
          <input id={autoId} type="checkbox" checked={auto} onChange={(e) => setAuto(e.target.checked)} />
          Auto-refresh every {REFRESH_MS / 1000}s
        </label>
        <Button onClick={list.reload}>Refresh now</Button>
      </div>
      <p role="status" aria-live="polite" className="mb-2 text-sm text-slate-800">
        {notice}
      </p>
      <ErrorNotice error={actionError} title="Action failed" />
      <Card>
        {list.loading && !list.data ? <Loading /> : null}
        <ErrorNotice error={list.error} />
        {list.data ? (
          <>
            <table className="w-full text-left text-sm">
              <caption className="sr-only">OCR jobs</caption>
              <thead className="text-slate-600">
                <tr>
                  <th scope="col" className="py-1 pr-2">Job</th>
                  <th scope="col" className="py-1 pr-2">Document</th>
                  <th scope="col" className="py-1 pr-2">Status</th>
                  <th scope="col" className="py-1 pr-2">Profile</th>
                  <th scope="col" className="py-1 pr-2">Progress</th>
                  <th scope="col" className="py-1 pr-2">Error</th>
                  <th scope="col" className="py-1 pr-2">Created</th>
                  <th scope="col" className="py-1 pr-2">Duration</th>
                  <th scope="col" className="py-1"><span className="sr-only">Actions</span></th>
                </tr>
              </thead>
              <tbody>
                {list.data.items.map((j) => {
                  const active = j.status === "queued" || j.status === "running";
                  return (
                    <tr key={j.id} className="border-t border-slate-100 align-top">
                      <td className="py-1 pr-2 font-mono text-xs">{j.id}</td>
                      <td className="py-1 pr-2 font-mono text-xs">
                        <Link className="text-blue-800 underline" to={`/workspace?document=${encodeURIComponent(j.document_id)}`}>
                          {j.document_id.slice(0, 12)}…
                        </Link>
                      </td>
                      <td className="py-1 pr-2">
                        <StatusBadge status={j.status} />
                        {j.cancel_requested && j.status !== "cancelled" ? <span className="ml-1 text-xs">(cancel requested)</span> : null}
                        {(j.attempts ?? 1) > 1 ? <span className="ml-1 text-xs">(attempt {j.attempts})</span> : null}
                      </td>
                      <td className="py-1 pr-2 text-xs">{j.profile ?? "balanced"}</td>
                      <td className="py-1 pr-2">
                        {j.progress.fraction === null ? (
                          <span className="text-xs">{j.progress.stage} (unknown %)</span>
                        ) : (
                          <progress className="w-24" max={1} value={j.progress.fraction} aria-label={`Job ${j.id} progress`}>
                            {Math.round(j.progress.fraction * 100)}%
                          </progress>
                        )}
                      </td>
                      <td className="py-1 pr-2 text-xs">
                        {j.error ? (
                          <span title={j.error.message}>
                            <span className="font-mono font-semibold">{j.error.code}</span>: {j.error.message}
                          </span>
                        ) : (
                          "—"
                        )}
                      </td>
                      <td className="py-1 pr-2 text-xs">{formatTime(j.created_at)}</td>
                      <td className="py-1 pr-2 text-xs">{duration(j.started_at, j.finished_at)}</td>
                      <td className="py-1">
                        {active && can("jobs:write") ? (
                          <Button variant="ghost" onClick={() => void cancel(j.id)} disabled={j.cancel_requested} aria-label={`Cancel job ${j.id}`}>
                            Cancel
                          </Button>
                        ) : null}
                        {RETRYABLE.has(j.status) && can("jobs:write") ? (
                          <Button variant="ghost" onClick={() => void retry(j.id)} aria-label={`Retry job ${j.id}`}>
                            Retry
                          </Button>
                        ) : null}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
            {list.data.items.length === 0 ? <p className="mt-2 text-sm text-slate-600">No jobs.</p> : null}
            <Pagination offset={offset} limit={LIMIT} total={list.data.total} onChange={setOffset} />
          </>
        ) : null}
      </Card>
    </>
  );
}
