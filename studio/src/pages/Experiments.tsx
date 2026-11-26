import { useMemo, useState } from "react";
import type { MetricPoint } from "../api/types";
import { useApi, useAuth } from "../lib/auth";
import { useAsync } from "../lib/hooks";
import { formatNumber, formatTime } from "../lib/format";
import { MetricChart } from "../components/MetricChart";
import { Card, ErrorNotice, KeyValue, Loading, PageHeader, PermissionNotice, StatusBadge } from "../components/ui";

/** Metrics charted by default when present (exact keys logged by the trainers). */
export const DEFAULT_METRICS = ["train/loss", "val/loss", "val/cer", "val/wer", "val/f_score"];

export function groupMetrics(points: MetricPoint[]): Map<string, { step: number; value: number }[]> {
  const m = new Map<string, { step: number; value: number }[]>();
  for (const p of points) {
    const arr = m.get(p.key) ?? [];
    arr.push({ step: p.step, value: p.value });
    m.set(p.key, arr);
  }
  return m;
}

export function Experiments() {
  const api = useApi();
  const { identity } = useAuth();
  const isAdmin = identity?.role === "admin";
  const runs = useAsync((s) => api.experiments(s), [api], isAdmin);
  const [runId, setRunId] = useState<string | null>(null);
  const [extra, setExtra] = useState<string[]>([]);
  const metrics = useAsync((s) => api.experimentMetrics(runId!, s), [api, runId], isAdmin && !!runId);
  const grouped = useMemo(() => groupMetrics(metrics.data ?? []), [metrics.data]);
  const run = runs.data?.find((r) => r.run_id === runId);
  const shown = [...DEFAULT_METRICS.filter((k) => grouped.has(k)), ...extra.filter((k) => grouped.has(k) && !DEFAULT_METRICS.includes(k))];

  if (!isAdmin) {
    return (
      <>
        <PageHeader title="Experiments" />
        <PermissionNotice what="Experiment tracking" />
      </>
    );
  }

  return (
    <>
      <PageHeader title="Experiments" description="Training runs recorded in the server's experiment tracker. Training itself is CLI-only (strataocr train)." />
      <div className="grid gap-4 xl:grid-cols-[minmax(0,2fr)_minmax(0,3fr)]">
        <Card title="Runs">
          {runs.loading ? <Loading /> : null}
          <ErrorNotice error={runs.error} />
          {runs.data && runs.data.length === 0 ? <p className="text-sm text-slate-600">No runs recorded.</p> : null}
          <ul className="space-y-1">
            {(runs.data ?? []).map((r) => (
              <li key={r.run_id}>
                <button
                  type="button"
                  onClick={() => {
                    setRunId(r.run_id);
                    setExtra([]);
                  }}
                  aria-pressed={runId === r.run_id}
                  className={`w-full rounded border px-3 py-2 text-left text-sm focus:outline-none focus-visible:ring-2 focus-visible:ring-blue-700 ${
                    runId === r.run_id ? "border-blue-700 bg-blue-50" : "border-slate-200 hover:bg-slate-50"
                  }`}
                >
                  <span className="font-mono text-xs">{r.run_id}</span>
                  <span className="mt-0.5 flex flex-wrap items-center gap-2 text-xs text-slate-700">
                    <StatusBadge status={r.status} /> {r.task} · {r.device ?? "?"} · {formatTime(r.created_at)}
                  </span>
                </button>
              </li>
            ))}
          </ul>
        </Card>
        <div className="space-y-4">
          {!runId ? (
            <Card>
              <p className="text-sm text-slate-600">Select a run to chart its metrics.</p>
            </Card>
          ) : (
            <>
              {run ? (
                <Card title={run.name}>
                  <KeyValue
                    items={[
                      ["Run", run.run_id],
                      ["Task", run.task],
                      ["Status", <StatusBadge status={run.status} />],
                      ["Config SHA-256", <span className="font-mono text-xs">{run.config_sha256 ?? "—"}</span>],
                      ["Updated", formatTime(run.updated_at)],
                      ...Object.entries(run.summary ?? {}).map(([k, v]) => [`summary.${k}`, formatNumber(v)] as [string, string]),
                    ]}
                  />
                </Card>
              ) : null}
              {metrics.loading ? <Loading label="Loading metrics…" /> : null}
              <ErrorNotice error={metrics.error} />
              {metrics.data ? (
                <>
                  {shown.length === 0 ? <p className="text-sm text-slate-600">None of the default metrics were logged for this run.</p> : null}
                  <div className="grid gap-3 lg:grid-cols-2">
                    {shown.map((k) => (
                      <MetricChart key={k} title={k} points={grouped.get(k) ?? []} />
                    ))}
                  </div>
                  <Card title="Other logged metrics">
                    <div className="flex flex-wrap gap-2">
                      {[...grouped.keys()]
                        .filter((k) => !DEFAULT_METRICS.includes(k))
                        .sort()
                        .map((k) => (
                          <label key={k} className="flex items-center gap-1 text-xs">
                            <input
                              type="checkbox"
                              checked={extra.includes(k)}
                              onChange={(e) => setExtra((x) => (e.target.checked ? [...x, k] : x.filter((y) => y !== k)))}
                            />
                            <span className="font-mono">{k}</span>
                          </label>
                        ))}
                    </div>
                  </Card>
                </>
              ) : null}
            </>
          )}
        </div>
      </div>
    </>
  );
}
