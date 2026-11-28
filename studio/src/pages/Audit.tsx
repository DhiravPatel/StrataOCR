import { useId, useState, type FormEvent } from "react";
import type { AuditEvent, AuditQuery } from "../api/types";
import { useApi, useAuth } from "../lib/auth";
import { useAsync } from "../lib/hooks";
import { formatTime } from "../lib/format";
import { Button, ErrorNotice, Loading, PageHeader, Pagination, PermissionNotice } from "../components/ui";

const LIMIT = 50;

/** Action filter values. Categories match by prefix server-side (`user` -> `user.*`). */
export const ACTION_FILTERS: { value: string; label: string }[] = [
  { value: "", label: "All actions" },
  { value: "auth", label: "Sign-in and passwords (auth.*)" },
  { value: "user", label: "User management (user.*)" },
  { value: "key", label: "API keys (key.*)" },
  { value: "document", label: "Documents (document.*)" },
  { value: "job", label: "OCR jobs (job.*)" },
  { value: "auth.login_failed", label: "Failed sign-ins only" },
];

const ACTOR_RE = /^[0-9a-f]{32}$/;

interface Filters {
  action: string;
  actor: string;
  since: string; // datetime-local value (local time)
  until: string;
}

const EMPTY: Filters = { action: "", actor: "", since: "", until: "" };

/** datetime-local value (browser local time) -> ISO-8601 UTC, or undefined when empty/invalid. */
export function localToIso(v: string): string | undefined {
  if (!v) return undefined;
  const d = new Date(v);
  return Number.isNaN(d.getTime()) ? undefined : d.toISOString();
}

function actorLabel(e: AuditEvent): string {
  if (e.username) return e.username;
  if (e.key_name) return `key ${e.key_name}`;
  if (e.user_id || e.key_id) return "(deleted)";
  return "system / CLI";
}

function compactDetail(d: AuditEvent["detail"]): string {
  if (!d || Object.keys(d).length === 0) return "—";
  try {
    return JSON.stringify(d);
  } catch {
    return "—";
  }
}

export function Audit() {
  const api = useApi();
  const { can } = useAuth();
  const allowed = can("audit:read");
  const [draft, setDraft] = useState<Filters>(EMPTY);
  const [applied, setApplied] = useState<Filters>(EMPTY);
  const [offset, setOffset] = useState(0);
  const [formError, setFormError] = useState<string | null>(null);
  const actionId = useId();
  const actorId = useId();
  const actorHelpId = useId();
  const sinceId = useId();
  const untilId = useId();

  const query: AuditQuery = {
    limit: LIMIT,
    offset,
    action: applied.action || undefined,
    actor: applied.actor || undefined,
    since: localToIso(applied.since),
    until: localToIso(applied.until),
  };
  const list = useAsync((s) => api.listAudit(query, s), [api, offset, applied], allowed);

  if (!allowed) {
    return (
      <>
        <PageHeader title="Audit log" />
        <PermissionNotice what="The audit log" />
      </>
    );
  }

  function onApply(e: FormEvent) {
    e.preventDefault();
    const actor = draft.actor.trim().toLowerCase();
    if (actor && !ACTOR_RE.test(actor)) {
      setFormError("Actor must be a 32-character hexadecimal key id or user id.");
      return;
    }
    if (draft.since && draft.until && localToIso(draft.since)! >= localToIso(draft.until)!) {
      setFormError("“From” must be earlier than “To”.");
      return;
    }
    setFormError(null);
    setOffset(0);
    setApplied({ ...draft, actor });
  }

  function onReset() {
    setDraft(EMPTY);
    setApplied(EMPTY);
    setOffset(0);
    setFormError(null);
  }

  const set = (k: keyof Filters) => (e: { target: { value: string } }) => setDraft((d) => ({ ...d, [k]: e.target.value }));

  return (
    <>
      <PageHeader
        title="Audit log"
        description="Security-relevant events in this workspace, newest first: sign-ins, password changes, user and key management, uploads, jobs and deletions."
      />
      <form onSubmit={onApply} aria-label="Audit filters" className="mb-4 flex flex-wrap items-end gap-3">
        <div>
          <label htmlFor={actionId} className="block text-sm font-medium">
            Action
          </label>
          <select id={actionId} value={draft.action} onChange={set("action")} className="mt-1 rounded border border-slate-400 px-2 py-1 text-sm">
            {ACTION_FILTERS.map((a) => (
              <option key={a.value} value={a.value}>
                {a.label}
              </option>
            ))}
          </select>
        </div>
        <div>
          <label htmlFor={actorId} className="block text-sm font-medium">
            Actor id
          </label>
          <input
            id={actorId}
            value={draft.actor}
            onChange={set("actor")}
            aria-describedby={actorHelpId}
            spellCheck={false}
            maxLength={32}
            placeholder="key id or user id"
            className="mt-1 w-72 rounded border border-slate-400 px-2 py-1 font-mono text-xs"
          />
          <p id={actorHelpId} className="sr-only">
            32-character hexadecimal key id or user id
          </p>
        </div>
        <div>
          <label htmlFor={sinceId} className="block text-sm font-medium">
            From (local time)
          </label>
          <input id={sinceId} type="datetime-local" value={draft.since} onChange={set("since")} className="mt-1 rounded border border-slate-400 px-2 py-1 text-sm" />
        </div>
        <div>
          <label htmlFor={untilId} className="block text-sm font-medium">
            To (local time)
          </label>
          <input id={untilId} type="datetime-local" value={draft.until} onChange={set("until")} className="mt-1 rounded border border-slate-400 px-2 py-1 text-sm" />
        </div>
        <Button type="submit" variant="primary">
          Apply filters
        </Button>
        <Button onClick={onReset}>Reset</Button>
        <Button onClick={list.reload} disabled={list.loading}>
          Refresh
        </Button>
      </form>
      {formError ? (
        <p role="alert" className="mb-3 rounded-md border border-red-300 bg-red-50 p-2 text-sm text-red-900">
          {formError}
        </p>
      ) : null}
      {list.loading && !list.data ? <Loading /> : null}
      <ErrorNotice error={list.error} title="Could not load the audit log" />
      {list.data ? (
        <>
          {list.data.items.length === 0 ? (
            <p className="text-sm text-slate-700">No events match these filters.</p>
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full text-left text-sm">
                <caption className="sr-only">Audit events</caption>
                <thead className="text-slate-600">
                  <tr>
                    <th scope="col" className="py-1 pr-3">Time</th>
                    <th scope="col" className="py-1 pr-3">Actor</th>
                    <th scope="col" className="py-1 pr-3">Action</th>
                    <th scope="col" className="py-1 pr-3">Target</th>
                    <th scope="col" className="py-1 pr-3">Detail</th>
                    <th scope="col" className="py-1">Request id</th>
                  </tr>
                </thead>
                <tbody>
                  {list.data.items.map((e) => (
                    <tr key={e.id} className="border-t border-slate-100 align-top">
                      <td className="whitespace-nowrap py-1 pr-3 text-xs">
                        <time dateTime={e.ts}>{formatTime(e.ts)}</time>
                      </td>
                      <td className="py-1 pr-3">
                        <span>{actorLabel(e)}</span>
                        {e.user_id || e.key_id ? (
                          <span className="block font-mono text-[11px] text-slate-600">{e.user_id ?? e.key_id}</span>
                        ) : null}
                      </td>
                      <td className="py-1 pr-3 font-mono text-xs">{e.action}</td>
                      <td className="max-w-[16rem] break-all py-1 pr-3 font-mono text-xs">{e.target ?? "—"}</td>
                      <td className="max-w-md py-1 pr-3">
                        <code className="block break-all font-mono text-[11px] text-slate-800">{compactDetail(e.detail)}</code>
                      </td>
                      <td className="break-all py-1 font-mono text-[11px] text-slate-600">{e.request_id ?? "—"}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
          <Pagination offset={offset} limit={LIMIT} total={list.data.total} onChange={setOffset} />
        </>
      ) : null}
    </>
  );
}
