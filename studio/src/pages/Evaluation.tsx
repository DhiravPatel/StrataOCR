import type { ModelFamily, ModelVersionDetail } from "../api/types";
import { useApi, useAuth } from "../lib/auth";
import { useAsync } from "../lib/hooks";
import { formatNumber } from "../lib/format";
import { Card, CliCommand, ErrorNotice, Loading, PageHeader, PermissionNotice, StatusBadge, UnavailablePanel } from "../components/ui";

type Row = { family: ModelFamily; detail: ModelVersionDetail | null; error: unknown };

function isRecord(v: unknown): v is Record<string, unknown> {
  return typeof v === "object" && v !== null && !Array.isArray(v);
}

/** Flat numeric metrics from an evaluation split (e.g. validation.overall for recognition, validation for detection). */
function headlineMetrics(split: unknown): [string, unknown][] {
  if (!isRecord(split)) return [];
  const source = isRecord(split.normalized) && isRecord(split.normalized.overall) ? split.normalized.overall : split;
  return Object.entries(source).filter(([, v]) => typeof v === "number");
}

export function Evaluation() {
  const api = useApi();
  const { identity } = useAuth();
  const isAdmin = identity?.role === "admin";
  const rows = useAsync<Row[]>(
    async (s) => {
      const fams = await api.models(s);
      return Promise.all(
        fams
          .filter((f) => f.active_version)
          .map(async (f) => {
            try {
              return { family: f, detail: await api.modelVersion(f.family, f.active_version!, s), error: null };
            } catch (e) {
              return { family: f, detail: null, error: e };
            }
          }),
      );
    },
    [api],
    isAdmin,
  );

  return (
    <>
      <PageHeader
        title="Evaluation"
        description="Evaluation results recorded in the provenance of the active models. Evaluation runs are CLI-only (strataocr evaluate)."
      />
      {!isAdmin ? (
        <PermissionNotice what="Evaluation data (stored in model provenance)" />
      ) : (
        <div className="space-y-4">
          {rows.loading ? <Loading /> : null}
          <ErrorNotice error={rows.error} />
          {(rows.data ?? []).map(({ family, detail, error }) => {
            const ev = detail?.provenance.evaluation;
            const note = isRecord(ev) && typeof ev.note === "string" ? ev.note : null;
            const splits = isRecord(ev) ? Object.entries(ev).filter(([k, v]) => k !== "note" && isRecord(v)) : [];
            return (
              <Card
                key={family.family}
                title={
                  <span>
                    <span className="font-mono text-sm">{family.family}</span> @ <span className="font-mono text-xs">{family.active_version}</span>
                  </span>
                }
                actions={
                  <span className="flex gap-1">
                    <StatusBadge status={family.active_status} />
                    {detail?.provenance.smoke_test ? <StatusBadge status="smoke_test" label="smoke test" /> : null}
                  </span>
                }
              >
                <ErrorNotice error={error} />
                {note ? (
                  <p className="mb-2 rounded bg-amber-50 p-2 text-sm text-amber-950">
                    <strong>Note from provenance:</strong> {note}
                  </p>
                ) : null}
                {detail && splits.length === 0 ? <p className="text-sm">No evaluation recorded for this version.</p> : null}
                {splits.map(([name, split]) => (
                  <div key={name} className="mb-3">
                    <h3 className="text-sm font-semibold">Split: {name}</h3>
                    <table className="mt-1 text-sm">
                      <tbody>
                        {headlineMetrics(split).map(([k, v]) => (
                          <tr key={k}>
                            <th scope="row" className="pr-4 text-left font-normal text-slate-600">
                              {k}
                            </th>
                            <td className="font-mono">{formatNumber(v)}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                    <details className="mt-1 text-xs">
                      <summary className="cursor-pointer">Full recorded evaluation (by language/script, strict and normalized)</summary>
                      <pre className="mt-1 max-h-72 overflow-auto rounded bg-slate-100 p-2">{JSON.stringify(split, null, 2)}</pre>
                    </details>
                  </div>
                ))}
              </Card>
            );
          })}
        </div>
      )}
      <div className="mt-4 space-y-4">
        <UnavailablePanel title="Model comparison, held-out test results and real-document benchmarks">
          <p>
            The API exposes only the evaluation embedded in each model's provenance (typically a validation split of synthetic data). There is no
            endpoint for side-by-side comparisons, held-out test-set results or benchmarks on real documents, so Studio does not show any.
          </p>
          <p>To evaluate a model on a manifest split, run on the server:</p>
          <CliCommand command="strataocr --artifacts artifacts evaluate --model <version> --manifest datasets/<path>/manifest.yaml --split test" />
        </UnavailablePanel>
      </div>
    </>
  );
}
