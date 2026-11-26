import { useApi, useAuth } from "../lib/auth";
import { useAsync } from "../lib/hooks";
import { formatNumber } from "../lib/format";
import { Card, CliCommand, ErrorNotice, Loading, PageHeader, PermissionNotice } from "../components/ui";

export function Datasets() {
  const api = useApi();
  const { identity } = useAuth();
  const isAdmin = identity?.role === "admin";
  const ds = useAsync((s) => api.datasets(s), [api], isAdmin);

  return (
    <>
      <PageHeader title="Datasets" description="Dataset manifests found under the server's datasets root (metadata only)." />
      {!isAdmin ? (
        <PermissionNotice what="The dataset list" />
      ) : (
        <>
          <Card>
            {ds.loading ? <Loading /> : null}
            <ErrorNotice error={ds.error} />
            {ds.data && ds.data.length === 0 ? <p className="text-sm text-slate-600">No dataset manifests found on the server.</p> : null}
            {ds.data && ds.data.length > 0 ? (
              <div className="overflow-x-auto">
                <table className="w-full text-left text-sm">
                  <caption className="sr-only">Datasets</caption>
                  <thead className="text-slate-600">
                    <tr>
                      <th scope="col" className="py-1 pr-3">ID</th>
                      <th scope="col" className="py-1 pr-3">Version</th>
                      <th scope="col" className="py-1 pr-3">Origin</th>
                      <th scope="col" className="py-1 pr-3">License</th>
                      <th scope="col" className="py-1 pr-3">Tasks</th>
                      <th scope="col" className="py-1 pr-3">Languages</th>
                      <th scope="col" className="py-1">Splits (samples)</th>
                    </tr>
                  </thead>
                  <tbody>
                    {ds.data.map((d, i) => (
                      <tr key={`${d.id ?? "unknown"}-${i}`} className="border-t border-slate-100 align-top">
                        <td className="py-1 pr-3">
                          <span className="font-mono text-xs">{d.id ?? "—"}</span>
                          {d.name ? <div className="text-xs text-slate-600">{d.name}</div> : null}
                        </td>
                        <td className="py-1 pr-3">{d.version ?? "—"}</td>
                        <td className="py-1 pr-3">{d.origin ?? "—"}</td>
                        <td className="py-1 pr-3 text-xs">
                          <div className="font-mono">{d.license.spdx ?? "—"}</div>
                          <div>commercial use: {d.license.commercial_use ?? "—"}</div>
                          <div>redistribution: {d.license.redistribution ?? "—"}</div>
                          <div>verified: {d.license.verified === null ? "—" : d.license.verified ? "yes" : "no"}</div>
                        </td>
                        <td className="py-1 pr-3">{d.tasks.join(", ") || "—"}</td>
                        <td className="py-1 pr-3">{d.languages.join(", ") || "—"}</td>
                        <td className="py-1 text-xs">
                          {Object.entries(d.splits).map(([k, v]) => (
                            <div key={k}>
                              {k}: {formatNumber(v)}
                            </div>
                          ))}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ) : null}
          </Card>
          <Card title="Import and validation (CLI only)" className="mt-4">
            <p className="text-sm text-slate-700">
              Dataset generation, import and validation are not exposed over HTTP (by design: no arbitrary server paths from the browser). Run on
              the server:
            </p>
            <CliCommand label="Validate a manifest" command="strataocr dataset validate --purpose training-commercial datasets/<path>/manifest.yaml" />
            <CliCommand label="Write a dataset card" command="strataocr dataset card datasets/<path>/manifest.yaml" />
            <CliCommand label="Generate synthetic data" command="strataocr synthetic generate --help" />
          </Card>
        </>
      )}
    </>
  );
}
