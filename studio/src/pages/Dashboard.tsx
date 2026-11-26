import { Link } from "react-router-dom";
import { ApiError } from "../api/client";
import type { ModelFamily, Provenance } from "../api/types";
import { useApi, useAuth } from "../lib/auth";
import { useAsync } from "../lib/hooks";
import { formatBytes, formatTime } from "../lib/format";
import { Card, ErrorNotice, ExperimentalBanner, KeyValue, Loading, PageHeader, StatusBadge } from "../components/ui";

interface ActiveModel extends ModelFamily {
  provenance?: Provenance | null;
}

export function Dashboard() {
  const api = useApi();
  const { identity, capabilities } = useAuth();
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

  return (
    <>
      <PageHeader title="Dashboard" description="Live state of this StrataOCR server. All values come from the API." />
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

      <div className="grid gap-4 md:grid-cols-2 xl:grid-cols-3">
        <Card title="Health">
          {live.loading || ready.loading ? <Loading /> : null}
          <KeyValue
            items={[
              ["Liveness", live.error ? <StatusBadge status="unavailable" /> : live.data ? <StatusBadge status="live" /> : "—"],
              [
                "Readiness",
                ready.error ? (
                  <span>
                    <StatusBadge status="unavailable" label="not ready" />{" "}
                    <span className="text-xs">{ready.error instanceof ApiError ? `${ready.error.code}: ${ready.error.message}` : ""}</span>
                  </span>
                ) : ready.data ? (
                  <StatusBadge status="ready" />
                ) : (
                  "—"
                ),
              ],
              ["Server version", live.data?.version ?? "—"],
              ["Workers", ready.data ? String(ready.data.workers) : "—"],
              ["Queue", ready.data ? `${ready.data.queue_depth} / ${ready.data.max_queue}` : "—"],
            ]}
          />
        </Card>

        <Card title="Capabilities">
          {capabilities ? (
            <KeyValue
              items={[
                ["API version", capabilities.api_version],
                ["Export formats", capabilities.export_formats.join(", ")],
                ["Input types", capabilities.input_mime_types.join(", ")],
                ["Max upload", formatBytes(capabilities.limits.max_upload_bytes)],
                ["Backend", `${capabilities.backend.selected ?? "none"} (${capabilities.backend.reason})`],
                [
                  "Languages",
                  `${capabilities.languages.map((l) => l.code).join(", ")} — ${capabilities.languages[0]?.status ?? ""}`,
                ],
                [
                  "Features",
                  Object.entries(capabilities.features)
                    .map(([k, v]) => `${k.replace(/_/g, " ")}: ${v ? "yes" : "no"}`)
                    .join(" · "),
                ],
              ]}
            />
          ) : (
            <Loading />
          )}
        </Card>

        <Card title="System (admin)">
          {!isAdmin ? (
            <p className="text-sm text-slate-600">System and backend details are visible to admin keys only.</p>
          ) : system.loading ? (
            <Loading />
          ) : system.error ? (
            <ErrorNotice error={system.error} />
          ) : system.data ? (
            <KeyValue
              items={[
                ["CPU", `${system.data.cpu.count ?? "?"} cores · ${system.data.cpu.percent}%`],
                ["Memory", `${formatBytes(system.data.memory.available_bytes)} free of ${formatBytes(system.data.memory.total_bytes)}`],
                ["Disk (data dir)", `${formatBytes(system.data.disk.data_dir_free_bytes)} free of ${formatBytes(system.data.disk.data_dir_total_bytes)}`],
                ["Compute", `${system.data.backend.selected ?? "none"} — ${system.data.backend.reason}`],
                ["Job workers", `${system.data.jobs.alive_workers}/${system.data.jobs.workers} alive · queue ${system.data.jobs.queue_depth}/${system.data.jobs.max_queue}`],
                ["Metadata schema", String(system.data.metadata_schema_version)],
              ]}
            />
          ) : null}
        </Card>

        <Card title="Active models" className="md:col-span-2">
          {models.loading ? <Loading /> : null}
          <ErrorNotice error={models.error} />
          {models.data && models.data.length === 0 ? <p className="text-sm text-slate-600">No models registered.</p> : null}
          {models.data && models.data.length > 0 ? (
            <table className="w-full text-left text-sm">
              <thead className="text-slate-600">
                <tr>
                  <th scope="col" className="py-1 pr-3">Family</th>
                  <th scope="col" className="py-1 pr-3">Task</th>
                  <th scope="col" className="py-1 pr-3">Active version</th>
                  <th scope="col" className="py-1">Status</th>
                </tr>
              </thead>
              <tbody>
                {models.data.map((m) => (
                  <tr key={m.family} className="border-t border-slate-100">
                    <td className="py-1 pr-3 font-mono text-xs">{m.family}</td>
                    <td className="py-1 pr-3">{m.task}</td>
                    <td className="py-1 pr-3 font-mono text-xs">{m.active_version ?? "none"}</td>
                    <td className="py-1">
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
          ) : null}
          {!isAdmin ? <p className="mt-2 text-xs text-slate-600">smoke_test / research_only flags come from provenance, which is admin-only.</p> : null}
        </Card>

        <Card title="Counts">
          <KeyValue
            items={[
              ["Documents", docs.error ? "error" : docs.data ? String(docs.data.total) : "…"],
              ["OCR jobs", jobs.error ? "error" : jobs.data ? String(jobs.data.total) : "…"],
            ]}
          />
          <ErrorNotice error={docs.error ?? jobs.error} />
        </Card>

        <Card title="Recent jobs" className="md:col-span-2 xl:col-span-3" actions={<Link className="text-sm text-blue-800 underline" to="/jobs">All jobs</Link>}>
          {jobs.loading ? <Loading /> : null}
          {jobs.data && jobs.data.items.length === 0 ? <p className="text-sm text-slate-600">No jobs yet.</p> : null}
          {jobs.data && jobs.data.items.length > 0 ? (
            <table className="w-full text-left text-sm">
              <thead className="text-slate-600">
                <tr>
                  <th scope="col" className="py-1 pr-3">Job</th>
                  <th scope="col" className="py-1 pr-3">Document</th>
                  <th scope="col" className="py-1 pr-3">Status</th>
                  <th scope="col" className="py-1">Created</th>
                </tr>
              </thead>
              <tbody>
                {jobs.data.items.map((j) => (
                  <tr key={j.id} className="border-t border-slate-100">
                    <td className="py-1 pr-3 font-mono text-xs">{j.id}</td>
                    <td className="py-1 pr-3 font-mono text-xs">
                      <Link className="text-blue-800 underline" to={`/workspace?document=${encodeURIComponent(j.document_id)}`}>
                        {j.document_id}
                      </Link>
                    </td>
                    <td className="py-1 pr-3">
                      <StatusBadge status={j.status} /> {j.error ? <span className="font-mono text-xs">{j.error.code}</span> : null}
                    </td>
                    <td className="py-1">{formatTime(j.created_at)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          ) : null}
        </Card>
      </div>
    </>
  );
}
