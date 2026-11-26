import { useState } from "react";
import type { Provenance } from "../api/types";
import { useApi, useAuth } from "../lib/auth";
import { useAsync } from "../lib/hooks";
import { formatNumber, formatTime } from "../lib/format";
import { Button, Card, CliCommand, ErrorNotice, KeyValue, Loading, PageHeader, PermissionNotice, StatusBadge } from "../components/ui";

function Bool({ v }: { v: unknown }) {
  if (v === true) return <span className="font-semibold">yes</span>;
  if (v === false) return <span>no</span>;
  return <span>—</span>;
}

export function ProvenanceView({ p }: { p: Provenance }) {
  return (
    <div className="space-y-4">
      <div className="flex flex-wrap gap-1">
        {p.smoke_test ? <StatusBadge status="smoke_test" label="smoke test" /> : null}
        {p.research_only ? <StatusBadge status="experimental" label="research only" /> : null}
        {p.pretrained_weights_used ? <StatusBadge status="candidate" label="pretrained weights used" /> : null}
      </div>
      <KeyValue
        items={[
          ["Model name", p.model_name ?? "—"],
          ["Track", p.track ?? "—"],
          ["Architecture", `${p.architecture ?? "—"} ${p.architecture_version ? `v${p.architecture_version}` : ""}`],
          ["Initialization", p.initialization_method ?? "—"],
          ["Initialization detail", p.initialization_detail ?? "—"],
          ["Pretrained weights used", <Bool v={p.pretrained_weights_used} />],
          ["External weights source", p.external_weights_source ?? "—"],
          ["Parent checkpoint", <span className="font-mono text-xs">{p.parent_checkpoint_sha256 ?? "—"}</span>],
          ["Checkpoint", <span className="font-mono text-xs">{p.checkpoint_file ?? "—"}</span>],
          ["Checkpoint SHA-256", <span className="font-mono text-xs">{p.checkpoint_sha256 ?? "—"}</span>],
          ["Tokenizer SHA-256", <span className="font-mono text-xs">{p.tokenizer_sha256 ?? "—"}</span>],
          ["Training config SHA-256", <span className="font-mono text-xs">{p.training_config_sha256 ?? "—"}</span>],
          ["Parameters", formatNumber(p.parameter_count)],
          ["Seed", formatNumber(p.seed)],
          ["Git commit", p.git_commit ?? "—"],
          ["Smoke test", <Bool v={p.smoke_test} />],
          ["Research only", <Bool v={p.research_only} />],
          ["Created", formatTime(p.created_at)],
        ]}
      />
      <div>
        <h3 className="text-sm font-semibold">Datasets</h3>
        {p.datasets && p.datasets.length > 0 ? (
          <table className="mt-1 w-full text-left text-xs">
            <thead className="text-slate-600">
              <tr>
                <th scope="col" className="pr-2">Dataset</th>
                <th scope="col" className="pr-2">Splits</th>
                <th scope="col" className="pr-2">Manifest SHA-256</th>
                <th scope="col" className="pr-2">License purpose</th>
                <th scope="col">Research only</th>
              </tr>
            </thead>
            <tbody>
              {p.datasets.map((d, i) => (
                <tr key={`${d.id}-${i}`} className="border-t border-slate-100 align-top">
                  <td className="pr-2">
                    {d.id}@{d.version}
                  </td>
                  <td className="pr-2">
                    {Object.entries(d.splits_used ?? {}).map(([split, h]) => (
                      <div key={split}>
                        {split}: <span className="font-mono">{h.slice(0, 12)}…</span>
                      </div>
                    ))}
                  </td>
                  <td className="break-all pr-2 font-mono">{d.manifest_sha256}</td>
                  <td className="pr-2">
                    {d.license_purpose ?? "—"} {d.license_allowed === false ? "(not allowed)" : ""}
                  </td>
                  <td>
                    <Bool v={d.research_only} />
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        ) : (
          <p className="text-sm text-slate-600">No datasets recorded.</p>
        )}
      </div>
      <div>
        <h3 className="text-sm font-semibold">Training summary</h3>
        {p.training_summary ? (
          <KeyValue items={Object.entries(p.training_summary).map(([k, v]) => [k, formatNumber(v)] as [string, string])} />
        ) : (
          <p className="text-sm">—</p>
        )}
      </div>
      <div>
        <h3 className="text-sm font-semibold">Evaluation (as recorded in provenance)</h3>
        {p.evaluation ? (
          <pre className="mt-1 max-h-72 overflow-auto rounded bg-slate-100 p-2 text-xs">{JSON.stringify(p.evaluation, null, 2)}</pre>
        ) : (
          <p className="text-sm">No evaluation recorded.</p>
        )}
      </div>
    </div>
  );
}

function FamilyVersions({ family, onSelect, selected }: { family: string; selected: string | null; onSelect: (v: string) => void }) {
  const api = useApi();
  const versions = useAsync((s) => api.modelVersions(family, s), [api, family]);
  if (versions.loading) return <Loading />;
  if (versions.error) return <ErrorNotice error={versions.error} />;
  return (
    <table className="w-full text-left text-sm">
      <thead className="text-slate-600">
        <tr>
          <th scope="col" className="py-1 pr-2">Version</th>
          <th scope="col" className="py-1 pr-2">Status</th>
          <th scope="col" className="py-1 pr-2">Registered</th>
          <th scope="col" className="py-1">Checkpoint</th>
        </tr>
      </thead>
      <tbody>
        {(versions.data ?? []).map((v) => (
          <tr key={v.version} className={`border-t border-slate-100 ${selected === v.version ? "bg-blue-50" : ""}`}>
            <td className="py-1 pr-2">
              <button type="button" className="text-left font-mono text-xs text-blue-800 underline" onClick={() => onSelect(v.version)}>
                {v.version}
              </button>
              {v.active ? <span className="ml-1"><StatusBadge status="succeeded" label="active" /></span> : null}
            </td>
            <td className="py-1 pr-2">
              <StatusBadge status={v.status} />
            </td>
            <td className="py-1 pr-2 text-xs">{formatTime(v.registered_at)}</td>
            <td className="py-1 font-mono text-xs">{v.checkpoint_sha256.slice(0, 12)}…</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

export function Models() {
  const api = useApi();
  const { identity } = useAuth();
  const isAdmin = identity?.role === "admin";
  const families = useAsync((s) => api.models(s), [api]);
  const [sel, setSel] = useState<{ family: string; version: string } | null>(null);
  const detail = useAsync((s) => api.modelVersion(sel!.family, sel!.version, s), [api, sel?.family, sel?.version], !!sel && isAdmin);

  return (
    <>
      <PageHeader title="Model Registry" description="Registered model families and versions (read-only over HTTP)." />
      {families.loading ? <Loading /> : null}
      <ErrorNotice error={families.error} />
      <div className="grid gap-4 xl:grid-cols-2">
        <div className="space-y-4">
          {(families.data ?? []).map((f) => (
            <Card
              key={f.family}
              title={<span className="font-mono text-sm">{f.family}</span>}
              actions={<span className="text-xs text-slate-600">{f.task} · {f.version_count} version(s)</span>}
            >
              <p className="mb-2 text-sm">
                Active: <span className="font-mono text-xs">{f.active_version ?? "none"}</span>{" "}
                {f.active_status ? <StatusBadge status={f.active_status} /> : null}
              </p>
              <FamilyVersions family={f.family} selected={sel?.family === f.family ? sel.version : null} onSelect={(v) => setSel({ family: f.family, version: v })} />
              <div className="mt-3 flex flex-wrap gap-2">
                <Button disabled aria-describedby={`cli-${f.family}`}>Promote</Button>
                <Button disabled aria-describedby={`cli-${f.family}`}>Activate</Button>
                <Button disabled aria-describedby={`cli-${f.family}`}>Roll back</Button>
              </div>
              <div id={`cli-${f.family}`} className="text-xs text-slate-700">
                <p className="mt-2">
                  Promotion, activation and rollback are <strong>CLI-only by design</strong> (the API is read-only over the registry; capabilities
                  report <code>model_promotion_api: false</code>). Run on the server:
                </p>
                <CliCommand command={`strataocr --artifacts artifacts models promote --to candidate ${sel?.family === f.family ? sel.version : "<version>"}`} />
                <CliCommand command={`strataocr --artifacts artifacts models activate ${sel?.family === f.family ? sel.version : "<version>"}`} />
                <CliCommand command={`strataocr --artifacts artifacts models rollback ${f.family}`} />
              </div>
            </Card>
          ))}
          {families.data && families.data.length === 0 ? <p className="text-sm">No models registered.</p> : null}
        </div>
        <Card title={sel ? <span>Provenance: <span className="font-mono text-sm">{sel.version}</span></span> : "Provenance"}>
          {!sel ? (
            <p className="text-sm text-slate-600">Select a version to view its provenance.</p>
          ) : !isAdmin ? (
            <PermissionNotice what="Model provenance" />
          ) : detail.loading ? (
            <Loading />
          ) : detail.error ? (
            <ErrorNotice error={detail.error} />
          ) : detail.data ? (
            <ProvenanceView p={detail.data.provenance} />
          ) : null}
        </Card>
      </div>
    </>
  );
}
