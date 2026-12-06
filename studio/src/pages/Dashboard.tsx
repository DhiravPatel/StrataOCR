import type { ReactNode } from "react";
import { Link } from "react-router-dom";
import { ApiError } from "../api/client";
import type { LanguageCapability, ModelFamily, Provenance } from "../api/types";
import { useApi, useAuth } from "../lib/auth";
import { useAsync } from "../lib/hooks";
import { formatBytes, formatTime, languageSummary } from "../lib/format";
import { Card, ErrorNotice, ExperimentalBanner, Loading, PageHeader, StatusBadge } from "../components/ui";

interface ActiveModel extends ModelFamily {
  provenance?: Provenance | null;
}

const LABEL = "font-mono text-[11px] uppercase tracking-[0.1em] text-slate-600";
const TH = `${LABEL} border-b border-slate-200 py-2 pr-4 font-normal`;
const TD = "border-b border-slate-100 py-2.5 pr-4 align-middle";
const LINK = "font-medium text-slate-900 underline decoration-slate-300 underline-offset-4 hover:decoration-clay";

/** One headline number. `value` is rendered alone in its element so the figure is the API's, unformatted. */
function Stat({ label, value, hint, to, accent }: { label: string; value: ReactNode; hint: ReactNode; to?: string; accent: string }) {
  const body = (
    <>
      <span className="absolute inset-y-0 left-0 w-1" style={{ background: accent }} aria-hidden="true" />
      <p className={LABEL}>{label}</p>
      <p className="mt-3 font-serif text-[2.6rem] leading-none tracking-tight text-slate-900">{value}</p>
      <p className="mt-3 text-[13px] text-slate-600">{hint}</p>
    </>
  );
  const cls = "relative block overflow-hidden border border-slate-200 bg-card p-5 pl-6";
  return to ? (
    <Link to={to} className={`${cls} transition-[border-color,transform] hover:-translate-y-0.5 hover:border-slate-900`}>
      {body}
    </Link>
  ) : (
    <div className={cls}>{body}</div>
  );
}

/** A labelled usage bar; `fraction` is 0..1 of the resource in use. */
function Meter({ label, fraction, detail }: { label: string; fraction: number; detail: string }) {
  const pct = Math.max(0, Math.min(100, Math.round(fraction * 100)));
  return (
    <div>
      <div className="flex items-baseline justify-between gap-3 text-sm">
        <span className="text-slate-600">{label}</span>
        <span className="font-mono text-xs text-slate-900">{detail}</span>
      </div>
      <div className="mt-1.5 h-1.5 bg-slate-100" role="meter" aria-label={`${label} in use`} aria-valuemin={0} aria-valuemax={100} aria-valuenow={pct}>
        <div className={`h-full ${pct >= 90 ? "bg-clay" : "bg-slate-900"}`} style={{ width: `${pct}%` }} />
      </div>
    </div>
  );
}

function Row({ label, children }: { label: string; children: ReactNode }) {
  return (
    <div className="flex items-start justify-between gap-4 border-b border-slate-100 py-2 text-sm last:border-b-0">
      <dt className="shrink-0 text-slate-600">{label}</dt>
      <dd className="min-w-0 break-words text-right text-slate-900">{children}</dd>
    </div>
  );
}

function Chips({ items }: { items: string[] }) {
  return (
    <ul className="flex flex-wrap gap-1.5">
      {items.map((i) => (
        <li key={i} className="border border-slate-200 bg-white px-2 py-0.5 font-mono text-xs text-slate-800">
          {i}
        </li>
      ))}
    </ul>
  );
}

/** Per-language character error on real held-out pages, straight from `/capabilities`. Languages without a real
 *  test report are listed in words: no bar is drawn for a number that does not exist. */
function LanguageEvidence({ languages }: { languages: LanguageCapability[] }) {
  const measured = languages
    .filter((l) => typeof l.real_test?.page_cer === "number")
    .sort((a, b) => (a.real_test?.page_cer ?? 0) - (b.real_test?.page_cer ?? 0));
  const unmeasured = languages.filter((l) => typeof l.real_test?.page_cer !== "number");
  return (
    <>
      {measured.length > 0 ? (
        <ul className="space-y-2.5">
          {measured.map((l) => {
            const cer = l.real_test?.page_cer ?? 0;
            const ci = l.real_test?.page_cer_ci95;
            const pct = (v: number) => `${Math.max(0, Math.min(1, v)) * 100}%`;
            return (
              <li key={l.code} className="grid grid-cols-[5.5rem_minmax(0,1fr)_7.5rem] items-center gap-3 text-sm" title={languageSummary(l)}>
                <span className="truncate">
                  <span className="font-mono font-semibold text-slate-900">{l.code}</span> <span className="text-xs text-slate-600">{l.script}</span>
                </span>
                <span className="relative h-5 bg-slate-100" aria-hidden="true">
                  <span className="absolute inset-y-0 left-0 bg-ochre/80" style={{ width: pct(cer) }} />
                  {ci && ci.length === 2 ? (
                    <span className="absolute top-1/2 h-px bg-slate-900" style={{ left: pct(ci[0] ?? 0), width: pct((ci[1] ?? 0) - (ci[0] ?? 0)) }} />
                  ) : null}
                </span>
                <span className="text-right font-mono text-xs text-slate-900">
                  {cer.toFixed(3)} <span className="text-slate-600">· {l.real_test?.books ?? "?"} books</span>
                </span>
              </li>
            );
          })}
        </ul>
      ) : null}
      {measured.length > 0 ? (
        <p className="mt-4 text-xs text-slate-600">
          Bar: page character error rate (0 to 1, lower is better). Line: 95% interval over books. Every language is{" "}
          {[...new Set(measured.map((l) => l.status))].join(" / ")}; none is claimed as supported without meeting a declared target.
        </p>
      ) : null}
      {unmeasured.length > 0 ? (
        <ul className={`${measured.length > 0 ? "mt-3" : ""} space-y-1 text-sm text-slate-800`}>
          {unmeasured.map((l) => (
            <li key={l.code}>{languageSummary(l)}</li>
          ))}
        </ul>
      ) : null}
    </>
  );
}

export function Dashboard() {
  const api = useApi();
  const { identity, capabilities, can } = useAuth();
  const isAdmin = identity?.role === "admin";

  const live = useAsync((s) => api.healthLive(s), [api]);
  const ready = useAsync((s) => api.healthReady(s), [api]);
  const system = useAsync((s) => api.system(s), [api], isAdmin);
  const models = useAsync<ActiveModel[]>(
    async (s) => {
      const fams = await api.models(s);
      if (!isAdmin) return fams;
      // Provenance (smoke_test, research_only) is admin-only; fetch it for active versions.
      return Promise.all(
        fams.map(async (f) => {
          if (!f.active_version) return f;
          try {
            const d = await api.modelVersion(f.family, f.active_version, s);
            return { ...f, provenance: d.provenance };
          } catch {
            return { ...f, provenance: null };
          }
        }),
      );
    },
    [api, isAdmin],
  );
  const docs = useAsync((s) => api.listDocuments({ limit: 1 }, s), [api]);
  const jobs = useAsync((s) => api.listJobs({ limit: 5 }, s), [api]);

  const activeModels = (models.data ?? []).filter((m) => m.active_version);
  const nonStable = activeModels.filter((m) => m.active_status !== "stable" || m.provenance?.smoke_test === true);
  const sys = system.data;

  return (
    <>
      <PageHeader
        title="Dashboard"
        description="Live state of this StrataOCR server. All values come from the API."
        actions={
          <>
            <Link to="/documents" className="inline-flex items-center border border-slate-300 bg-card px-4 py-2 text-sm font-medium text-slate-900 transition-colors hover:border-slate-900">
              Documents
            </Link>
            {can("documents:write") ? (
              <Link to="/workspace" className="inline-flex items-center gap-2 bg-slate-900 px-4 py-2 text-sm font-medium text-slate-50 transition-colors hover:bg-clay-dark">
                New OCR job <span aria-hidden="true">→</span>
              </Link>
            ) : null}
          </>
        }
      />
      {nonStable.length > 0 ? (
        <ExperimentalBanner
          details={
            <ul className="list-disc pl-5">
              {nonStable.map((m) => (
                <li key={m.family}>
                  <span className="font-mono">{m.family}</span>@<span className="font-mono">{m.active_version}</span>: status{" "}
                  {m.active_status}
                  {m.provenance?.smoke_test ? ", smoke-test model" : ""}
                </li>
              ))}
            </ul>
          }
        />
      ) : null}

      <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <Stat label="Documents" accent="#dcb877" to="/documents" value={docs.error ? "error" : docs.data ? String(docs.data.total) : "…"} hint="uploaded to this workspace" />
        <Stat label="OCR jobs" accent="#c28424" to="/jobs" value={jobs.error ? "error" : jobs.data ? String(jobs.data.total) : "…"} hint="run so far, including retries" />
        <Stat
          label="Queue"
          accent="#b04a2a"
          value={ready.data ? String(ready.data.queue_depth) : "—"}
          hint={ready.data ? `of ${ready.data.max_queue} slots · ${ready.data.workers} worker${ready.data.workers === 1 ? "" : "s"}` : "server is not ready"}
        />
        <Stat
          label="Active models"
          accent="#3d5361"
          to="/models"
          value={models.data ? String(activeModels.length) : "…"}
          hint={models.data ? `${activeModels.filter((m) => m.active_status === "stable").length} promoted to stable` : "loading"}
        />
      </div>
      <ErrorNotice error={docs.error ?? jobs.error} />

      <div className="mt-4 grid gap-4 xl:grid-cols-3">
        <Card title="Error on real scanned books" className="xl:col-span-2" actions={<Link className={`text-sm ${LINK}`} to="/evaluation">Evaluation</Link>}>
          {capabilities ? <LanguageEvidence languages={capabilities.languages} /> : <Loading />}
        </Card>

        <Card title="Server">
          {live.loading || ready.loading ? <Loading /> : null}
          <dl>
            <Row label="Liveness">{live.error ? <StatusBadge status="unavailable" /> : live.data ? <StatusBadge status="live" /> : "—"}</Row>
            <Row label="Readiness">
              {ready.error ? (
                <span>
                  <StatusBadge status="unavailable" label="not ready" />{" "}
                  <span className="text-xs">{ready.error instanceof ApiError ? `${ready.error.code}: ${ready.error.message}` : ""}</span>
                </span>
              ) : ready.data ? (
                <StatusBadge status="ready" />
              ) : (
                "—"
              )}
            </Row>
            <Row label="Server version">
              <span className="font-mono text-xs">{live.data?.version ?? "—"}</span>
            </Row>
          </dl>
          <div className="mt-4 border-t border-slate-200 pt-4">
            {!isAdmin ? (
              <p className="text-sm text-slate-600">System and backend details are visible to admin keys only.</p>
            ) : system.loading ? (
              <Loading />
            ) : system.error ? (
              <ErrorNotice error={system.error} />
            ) : sys ? (
              <div className="space-y-3.5">
                <Meter label="CPU" fraction={sys.cpu.percent / 100} detail={`${sys.cpu.percent}% of ${sys.cpu.count ?? "?"} cores`} />
                <Meter
                  label="Memory"
                  fraction={1 - sys.memory.available_bytes / Math.max(1, sys.memory.total_bytes)}
                  detail={`${formatBytes(sys.memory.available_bytes)} free of ${formatBytes(sys.memory.total_bytes)}`}
                />
                <Meter
                  label="Disk (data dir)"
                  fraction={1 - sys.disk.data_dir_free_bytes / Math.max(1, sys.disk.data_dir_total_bytes)}
                  detail={`${formatBytes(sys.disk.data_dir_free_bytes)} free of ${formatBytes(sys.disk.data_dir_total_bytes)}`}
                />
                <dl className="pt-1">
                  <Row label="Compute">{`${sys.backend.selected ?? "none"} — ${sys.backend.reason}`}</Row>
                  <Row label="Job workers">{`${sys.jobs.alive_workers}/${sys.jobs.workers} alive · queue ${sys.jobs.queue_depth}/${sys.jobs.max_queue}`}</Row>
                  <Row label="Metadata schema">{String(sys.metadata_schema_version)}</Row>
                </dl>
              </div>
            ) : null}
          </div>
        </Card>

        <Card title="Active models" className="xl:col-span-2" actions={<Link className={`text-sm ${LINK}`} to="/models">Registry</Link>}>
          {models.loading ? <Loading /> : null}
          <ErrorNotice error={models.error} />
          {models.data && models.data.length === 0 ? <p className="text-sm text-slate-600">No models registered.</p> : null}
          {models.data && models.data.length > 0 ? (
            <div className="overflow-x-auto">
              <table className="w-full text-left text-sm">
                <thead>
                  <tr>
                    <th scope="col" className={TH}>Family</th>
                    <th scope="col" className={TH}>Task</th>
                    <th scope="col" className={TH}>Active version</th>
                    <th scope="col" className={TH}>Status</th>
                  </tr>
                </thead>
                <tbody>
                  {models.data.map((m) => (
                    <tr key={m.family} className="transition-colors hover:bg-slate-50">
                      <td className={`${TD} font-mono text-xs font-semibold`}>{m.family}</td>
                      <td className={TD}>{m.task}</td>
                      <td className={`${TD} font-mono text-xs`}>{m.active_version ?? "none"}</td>
                      <td className={TD}>
                        <span className="flex flex-wrap gap-1">
                          <StatusBadge status={m.active_status ?? "unavailable"} label={m.active_status ?? "no active version"} />
                          {m.provenance?.smoke_test ? <StatusBadge status="smoke_test" label="smoke test" /> : null}
                          {m.provenance?.research_only ? <StatusBadge status="experimental" label="research only" /> : null}
                        </span>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : null}
          {!isAdmin ? <p className="mt-2 text-xs text-slate-600">smoke_test / research_only flags come from provenance, which is admin-only.</p> : null}
        </Card>

        <Card title="Capabilities">
          {capabilities ? (
            <div className="space-y-4">
              <div>
                <p className={`${LABEL} mb-1.5`}>Export formats</p>
                <Chips items={capabilities.export_formats} />
              </div>
              <div>
                <p className={`${LABEL} mb-1.5`}>Input types</p>
                <Chips items={capabilities.input_mime_types} />
              </div>
              <dl>
                <Row label="API version">{capabilities.api_version}</Row>
                <Row label="Max upload">{formatBytes(capabilities.limits.max_upload_bytes)}</Row>
                <Row label="Backend">{`${capabilities.backend.selected ?? "none"} (${capabilities.backend.reason})`}</Row>
                {Object.entries(capabilities.features).map(([k, v]) => (
                  <Row key={k} label={k.replace(/_/g, " ")}>
                    {v ? "yes" : "no"}
                  </Row>
                ))}
              </dl>
            </div>
          ) : (
            <Loading />
          )}
        </Card>

        <Card title="Recent jobs" className="xl:col-span-3" actions={<Link className={`text-sm ${LINK}`} to="/jobs">All jobs</Link>}>
          {jobs.loading ? <Loading /> : null}
          {jobs.data && jobs.data.items.length === 0 ? <p className="text-sm text-slate-600">No jobs yet.</p> : null}
          {jobs.data && jobs.data.items.length > 0 ? (
            <div className="overflow-x-auto">
              <table className="w-full text-left text-sm">
                <thead>
                  <tr>
                    <th scope="col" className={TH}>Job</th>
                    <th scope="col" className={TH}>Document</th>
                    <th scope="col" className={TH}>Status</th>
                    <th scope="col" className={TH}>Profile</th>
                    <th scope="col" className={TH}>Created</th>
                  </tr>
                </thead>
                <tbody>
                  {jobs.data.items.map((j) => (
                    <tr key={j.id} className="transition-colors hover:bg-slate-50">
                      <td className={`${TD} font-mono text-xs`}>{j.id}</td>
                      <td className={`${TD} font-mono text-xs`}>
                        <Link className={LINK} to={`/workspace?document=${encodeURIComponent(j.document_id)}`}>
                          {j.document_id}
                        </Link>
                      </td>
                      <td className={TD}>
                        <StatusBadge status={j.status} /> {j.error ? <span className="font-mono text-xs">{j.error.code}</span> : null}
                      </td>
                      <td className={`${TD} font-mono text-xs`}>{j.profile ?? "balanced"}</td>
                      <td className={TD}>{formatTime(j.created_at)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : null}
        </Card>
      </div>
    </>
  );
}
