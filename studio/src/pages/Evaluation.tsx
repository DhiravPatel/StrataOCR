import { useEffect, useId, useState } from "react";
import { ApiError } from "../api/client";
import type {
  EvaluationSummary,
  MetricChange,
  MetricComparison,
  ModelFamily,
  ModelVersion,
  ModelVersionDetail,
  SplitComparison,
  VersionComparison,
} from "../api/types";
import { useApi, useAuth } from "../lib/auth";
import { useAsync } from "../lib/hooks";
import { formatNumber, formatTime, shortHash } from "../lib/format";
import { Card, CliCommand, ErrorNotice, KeyValue, Loading, PageHeader, PermissionNotice, StatusBadge } from "../components/ui";

// ------------------------------------------------------------------ formatting

const DIGITS = 4;

/** Metric value with a fixed number of decimals (all metrics here are rates/scores in [0, 1] or close). */
export function formatMetric(v: number | null | undefined): string {
  return v === null || v === undefined || !Number.isFinite(v) ? "—" : v.toFixed(DIGITS);
}

/** Signed difference: "+0.0123", "-0.0123", "0.0000". */
export function formatDelta(v: number | null | undefined): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return "—";
  const s = Math.abs(v).toFixed(DIGITS);
  if (Number(s) === 0) return (0).toFixed(DIGITS);
  return `${v > 0 ? "+" : "-"}${s}`;
}

function formatNoise(v: number | null | undefined): string {
  return v === null || v === undefined || !Number.isFinite(v) ? "not estimable" : `±${v.toFixed(DIGITS)}`;
}

function formatN(a: number | null, b: number | null): string {
  return `${a === null ? "—" : a.toLocaleString()} / ${b === null ? "—" : b.toLocaleString()}`;
}

const CHANGE_STYLES: Record<MetricChange, string> = {
  better: "bg-green-100 text-green-900 ring-green-700/30",
  worse: "bg-red-100 text-red-900 ring-red-700/30",
  within_noise: "bg-slate-100 text-slate-800 ring-slate-600/30",
  equal: "bg-slate-100 text-slate-800 ring-slate-600/30",
  untested: "bg-white text-slate-700 ring-slate-400/40",
};
const CHANGE_LABELS: Record<MetricChange, string> = {
  better: "B better",
  worse: "B worse",
  within_noise: "within noise",
  equal: "equal",
  untested: "no test",
};

/** Change pill: always text + colour (never colour alone). */
export function ChangeBadge({ change }: { change: MetricChange | null }) {
  if (!change) return <span className="text-xs text-slate-600">—</span>;
  return (
    <span className={`inline-flex items-center rounded-full px-2 py-0.5 text-xs font-medium ring-1 ring-inset ${CHANGE_STYLES[change]}`}>
      {CHANGE_LABELS[change]}
    </span>
  );
}

export function OriginBadge({ origin }: { origin: string | null | undefined }) {
  if (origin === "synthetic") {
    return (
      <span className="inline-flex items-center rounded-full bg-amber-100 px-2 py-0.5 text-xs font-semibold text-amber-950 ring-1 ring-inset ring-amber-700/40">
        synthetic data
      </span>
    );
  }
  return <StatusBadge status={origin ?? "unknown"} label={origin ? `${origin.replace(/_/g, " ")} data` : "origin unknown"} />;
}

export function formatCi(ci: [number, number]): string {
  return `[${formatDelta(ci[0])}, ${formatDelta(ci[1])}]`;
}

function datasetLabel(id: string | null, version: string | null): string {
  return `${id ?? "unknown dataset"}@${version ?? "?"}`;
}

/** One sentence about the primary metric; never presents a verdict for non-comparable reports. */
export function primaryVerdict(c: SplitComparison): string {
  const p = c.primary;
  if (!c.comparable) return "No verdict: these reports are not comparable (see the reasons above).";
  if (!p) return "No verdict: the primary metric is not available in both reports.";
  const head = `B is at least as good as A on ${p.metric}: ${p.b_at_least_as_good ? "yes" : "no"}`;
  if (p.paired) {
    const ci = formatCi(p.paired.ci95);
    if (p.change === "within_noise")
      return `${head} — difference ${formatDelta(p.delta)} is within noise: the paired 95% CI ${ci} contains 0 (p = ${p.paired.p_value}, ${p.paired.n} samples).`;
    if (p.change === "equal") return `${head} — identical value.`;
    return `${head} — ${formatDelta(p.delta)}; the paired 95% CI ${ci} excludes 0 (p = ${p.paired.p_value}, ${p.paired.n} samples).`;
  }
  switch (p.change) {
    case "within_noise":
      return `${head} — difference within noise (${formatDelta(p.delta)}, band ${formatNoise(p.noise_95)}); not distinguishable from sampling noise at this sample size.`;
    case "equal":
      return `${head} — identical value.`;
    case "better":
    case "worse":
      return p.noise_95 === null
        ? `${head} — ${formatDelta(p.delta)}; no noise estimate is available for this metric.`
        : `${head} — ${formatDelta(p.delta)}, outside the approximate noise band ${formatNoise(p.noise_95)}.`;
    default:
      return head;
  }
}

// ------------------------------------------------------------------ tables

function MetricTable({ caption, rows, groupHeader }: { caption: string; rows: (MetricComparison & { group?: string })[]; groupHeader?: string }) {
  return (
    <div className="overflow-x-auto">
      <table className="mt-1 w-full text-left text-sm">
        <caption className="mb-1 text-left text-xs text-slate-600">{caption}</caption>
        <thead className="text-xs text-slate-600">
          <tr>
            {groupHeader ? (
              <th scope="col" className="pr-3">
                {groupHeader}
              </th>
            ) : null}
            <th scope="col" className="pr-3">Metric</th>
            <th scope="col" className="pr-3">Direction</th>
            <th scope="col" className="pr-3 text-right">A</th>
            <th scope="col" className="pr-3 text-right">B</th>
            <th scope="col" className="pr-3 text-right">Δ (B − A)</th>
            <th scope="col" className="pr-3 text-right">Uncertainty of Δ (95%)</th>
            <th scope="col" className="pr-3 text-right">n (A / B)</th>
            <th scope="col">Change</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((m, i) => (
            <tr key={`${m.group ?? ""}-${m.metric}-${i}`} className="border-t border-slate-100">
              {groupHeader ? (
                <th scope="row" className="pr-3 font-mono text-xs font-normal">
                  {m.group}
                </th>
              ) : null}
              {groupHeader ? (
                <td className="pr-3 font-mono text-xs">{m.metric}</td>
              ) : (
                <th scope="row" className="pr-3 font-mono text-xs font-normal">
                  {m.metric}
                </th>
              )}
              <td className="pr-3 text-xs text-slate-700">{m.higher_is_better ? "higher is better" : "lower is better"}</td>
              <td className="pr-3 text-right font-mono">{formatMetric(m.a)}</td>
              <td className="pr-3 text-right font-mono">{formatMetric(m.b)}</td>
              <td className="pr-3 text-right font-mono">{formatDelta(m.delta)}</td>
              <td className="pr-3 text-right font-mono text-xs">
                {m.paired ? (
                  <span title={`paired bootstrap, ${m.paired.resamples} resamples, seed ${m.paired.seed}, p = ${m.paired.p_value}`}>
                    {formatCi(m.paired.ci95)} paired
                  </span>
                ) : (
                  <span title="approximate unpaired band from aggregate counts">{formatNoise(m.noise_95)} approx.</span>
                )}
              </td>
              <td className="pr-3 text-right font-mono text-xs">{formatN(m.n_a, m.n_b)}</td>
              <td>
                <ChangeBadge change={m.change} />
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function SummaryTable({ caption, items }: { caption: string; items: EvaluationSummary[] }) {
  return (
    <div className="overflow-x-auto">
      <table className="mt-1 w-full text-left text-sm">
        <caption className="mb-1 text-left text-xs text-slate-600">{caption}</caption>
        <thead className="text-xs text-slate-600">
          <tr>
            <th scope="col" className="pr-3">Dataset</th>
            <th scope="col" className="pr-3">Split</th>
            <th scope="col" className="pr-3">Origin</th>
            <th scope="col" className="pr-3 text-right">Samples</th>
            <th scope="col" className="pr-3">Primary metric</th>
            <th scope="col" className="pr-3">Other metrics</th>
            <th scope="col">Evaluated</th>
          </tr>
        </thead>
        <tbody>
          {items.map((r, i) => {
            const primary = r.primary_metric && r.primary_metric in r.metrics ? r.primary_metric : null;
            const others = Object.entries(r.metrics).filter(([k]) => k !== primary);
            return (
              <tr key={`${r.dataset.id}-${r.dataset.version}-${r.split}-${i}`} className="border-t border-slate-100 align-top">
                <th scope="row" className="pr-3 font-mono text-xs font-normal">
                  {datasetLabel(r.dataset.id, r.dataset.version)}
                </th>
                <td className="pr-3">{r.split ?? "—"}</td>
                <td className="pr-3">
                  <OriginBadge origin={r.dataset.origin} />
                </td>
                <td className="pr-3 text-right font-mono">{formatNumber(r.samples)}</td>
                <td className="pr-3 font-mono text-xs">{primary ? `${primary} ${formatMetric(r.metrics[primary])}` : "—"}</td>
                <td className="pr-3 font-mono text-xs">
                  {others.length === 0
                    ? "—"
                    : others.map(([k, v]) => (
                        <div key={k}>
                          {k} {formatMetric(v)}
                        </div>
                      ))}
                </td>
                <td className="text-xs">{formatTime(r.created_at)}</td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

// ------------------------------------------------------------------ comparison

function ComparisonCard({ c }: { c: SplitComparison }) {
  const ds = c.dataset;
  const label = `${datasetLabel(ds.id, ds.version)} · split ${ds.split ?? "?"}`;
  return (
    <Card
      title={<span className="font-mono text-sm">{label}</span>}
      actions={
        <span className="flex flex-wrap gap-1">
          <OriginBadge origin={ds.origin} />
          {c.comparable ? <StatusBadge status="succeeded" label="comparable" /> : <StatusBadge status="failed" label="not comparable" />}
        </span>
      }
    >
      <KeyValue
        items={[
          ["Task", c.task ?? "—"],
          ["Samples", formatNumber(ds.samples)],
          ["Split annotations SHA-256", <span className="font-mono text-xs">{shortHash(ds.split_annotations_sha256, 16)}</span>],
          ["A evaluated", formatTime(c.evaluated_at.a)],
          ["B evaluated", formatTime(c.evaluated_at.b)],
        ]}
      />
      {!c.comparable ? (
        <div role="alert" className="mt-3 rounded-md border border-red-300 bg-red-50 p-3 text-sm text-red-900">
          <p className="font-semibold">Not comparable — the numbers below are shown for reference only, not as a verdict.</p>
          <ul className="mt-1 list-disc pl-5">
            {c.reasons.map((r) => (
              <li key={r}>{r}</li>
            ))}
          </ul>
        </div>
      ) : null}
      {c.statistics ? <p className="mt-2 text-xs text-slate-600">Statistics: {c.statistics}.</p> : null}
      {c.warnings.length > 0 ? (
        <div role="note" aria-label="Comparison warnings" className="mt-3 rounded-md border-l-4 border-amber-600 bg-amber-50 p-3 text-sm text-amber-950">
          <p className="font-semibold">Warnings</p>
          <ul className="mt-1 list-disc pl-5">
            {c.warnings.map((w) => (
              <li key={w}>{w}</li>
            ))}
          </ul>
        </div>
      ) : null}
      <p className="mt-3 text-sm font-semibold" data-testid="primary-verdict">
        {primaryVerdict(c)}
      </p>
      {c.primary?.rule ? <p className="text-xs text-slate-600">Rule: {c.primary.rule}</p> : null}
      {c.metrics.length > 0 ? (
        <MetricTable caption={`Held-out metrics on ${label}: A vs B`} rows={c.metrics} />
      ) : (
        <p className="mt-2 text-sm">No metrics are available for this task in these reports.</p>
      )}
      {c.breakdown && c.breakdown.rows.length > 0 ? (
        <details className="mt-3">
          <summary className="cursor-pointer text-sm font-medium">
            Breakdown {c.breakdown.by.replace(/_/g, " ")} ({c.breakdown.metric}, {c.breakdown.rows.length} groups)
          </summary>
          <MetricTable caption={`${c.breakdown.metric} ${c.breakdown.by.replace(/_/g, " ")} on ${label}`} rows={c.breakdown.rows} groupHeader="Group" />
        </details>
      ) : null}
    </Card>
  );
}

function ComparisonView({ data }: { data: VersionComparison }) {
  return (
    <div className="space-y-4">
      <p className="text-xs text-slate-700">
        <strong>A</strong> = <span className="font-mono">{data.a}</span>, <strong>B</strong> = <span className="font-mono">{data.b}</span>.{" "}
        {data.methodology}
      </p>
      {data.comparisons.length === 0 ? (
        <p className="rounded-md border border-slate-300 bg-slate-50 p-3 text-sm text-slate-800">
          No held-out split was evaluated on both versions (identical split annotations), so there is nothing to compare directly.
        </p>
      ) : (
        data.comparisons.map((c, i) => <ComparisonCard key={`${c.dataset.id}-${c.dataset.version}-${c.dataset.split}-${i}`} c={c} />)
      )}
      {data.only_a.length > 0 ? (
        <Card title={`Evaluated only on A (${data.a})`}>
          <SummaryTable caption={`Held-out reports of A (${data.a}) with no matching report for B`} items={data.only_a} />
        </Card>
      ) : null}
      {data.only_b.length > 0 ? (
        <Card title={`Evaluated only on B (${data.b})`}>
          <SummaryTable caption={`Held-out reports of B (${data.b}) with no matching report for A`} items={data.only_b} />
        </Card>
      ) : null}
    </div>
  );
}

// ------------------------------------------------------------------ selection

function byNewest(a: ModelVersion, b: ModelVersion): number {
  return b.registered_at - a.registered_at || b.version.localeCompare(a.version);
}

/** A = the active version (else the newest); B = the newest other version (null with fewer than two versions). */
export function defaultPair(versions: ModelVersion[]): { a: string; b: string | null } | null {
  if (versions.length === 0) return null;
  const sorted = [...versions].sort(byNewest);
  const a = (sorted.find((v) => v.active) ?? sorted[0]!).version;
  const b = sorted.find((v) => v.version !== a)?.version ?? null;
  return { a, b };
}

function versionLabel(v: ModelVersion): string {
  return `${v.version} (${v.status}${v.active ? ", active" : ""})`;
}

const EVALUATE_CMD =
  "strataocr --artifacts artifacts evaluate --model <version> --manifest datasets/<path>/manifest.yaml --split test";

function HeldOutComparison({ families }: { families: ModelFamily[] }) {
  const api = useApi();
  const familyId = useId();
  const aId = useId();
  const bId = useId();
  const [family, setFamily] = useState<string>(families[0]?.family ?? "");
  const [sel, setSel] = useState<{ family: string; a: string; b: string | null } | null>(null);

  const versions = useAsync(
    async (s) => ({ family, items: (await api.modelVersions(family, s)).sort(byNewest) }),
    [api, family],
    family !== "",
  );
  const current = versions.data?.family === family ? versions.data.items : null;

  useEffect(() => {
    if (!current || sel?.family === family) return;
    const d = defaultPair(current);
    setSel(d ? { family, a: d.a, b: d.b } : null);
  }, [current, family, sel?.family]);

  const pair = sel?.family === family ? sel : null;
  const a = pair?.a ?? null;
  const b = pair?.b ?? null;
  const canCompare = !!a && !!b && a !== b;

  const reports = useAsync(async (s) => api.modelEvaluations(family, a!, s), [api, family, a], !!a);
  const cmp = useAsync(async (s) => api.compareVersions(family, a!, b!, s), [api, family, a, b], canCompare);
  const cmpEmpty = cmp.error instanceof ApiError && cmp.error.status === 404;

  return (
    <Card title="Held-out evaluation comparison">
      <p className="mb-3 text-sm text-slate-700">
        Compares two versions of a model family using the held-out evaluation reports written by <code>strataocr evaluate</code>. Reports are paired
        only when they were computed on byte-identical split annotations. Nothing is recomputed here.
      </p>
      <div className="flex flex-wrap items-end gap-4">
        <div>
          <label htmlFor={familyId} className="block text-xs font-medium text-slate-700">
            Model family
          </label>
          <select
            id={familyId}
            className="mt-1 rounded-md border border-slate-300 bg-white px-2 py-1 text-sm"
            value={family}
            onChange={(e) => setFamily(e.target.value)}
          >
            {families.map((f) => (
              <option key={f.family} value={f.family}>
                {f.family} ({f.task}, {f.version_count} version{f.version_count === 1 ? "" : "s"})
              </option>
            ))}
          </select>
        </div>
        {current && pair ? (
          <>
            <div>
              <label htmlFor={aId} className="block text-xs font-medium text-slate-700">
                Version A (baseline)
              </label>
              <select
                id={aId}
                className="mt-1 rounded-md border border-slate-300 bg-white px-2 py-1 font-mono text-xs"
                value={pair.a}
                onChange={(e) => setSel({ ...pair, a: e.target.value })}
              >
                {current.map((v) => (
                  <option key={v.version} value={v.version}>
                    {versionLabel(v)}
                  </option>
                ))}
              </select>
            </div>
            {current.length > 1 ? (
              <div>
                <label htmlFor={bId} className="block text-xs font-medium text-slate-700">
                  Version B (candidate)
                </label>
                <select
                  id={bId}
                  className="mt-1 rounded-md border border-slate-300 bg-white px-2 py-1 font-mono text-xs"
                  value={pair.b ?? ""}
                  onChange={(e) => setSel({ ...pair, b: e.target.value })}
                >
                  {current.map((v) => (
                    <option key={v.version} value={v.version}>
                      {versionLabel(v)}
                    </option>
                  ))}
                </select>
              </div>
            ) : null}
          </>
        ) : null}
      </div>

      <div className="mt-4 space-y-4">
        {versions.loading ? <Loading label="Loading versions…" /> : null}
        <ErrorNotice error={versions.error} />
        {current && current.length === 0 ? <p className="text-sm">No versions are registered for this family.</p> : null}
        {current && current.length === 1 ? (
          <p className="rounded-md border border-slate-300 bg-slate-50 p-3 text-sm text-slate-800">
            Only one version of <span className="font-mono">{family}</span> is registered: nothing to compare. Register another version to compare
            it against this one.
          </p>
        ) : null}
        {pair && pair.b !== null && pair.a === pair.b ? (
          <p className="rounded-md border border-slate-300 bg-slate-50 p-3 text-sm text-slate-800">Choose two different versions to compare.</p>
        ) : null}

        {canCompare ? (
          <section aria-label="Comparison of A and B">
            {cmp.loading ? <Loading label="Comparing…" /> : null}
            {cmpEmpty ? (
              <div className="rounded-md border border-slate-300 bg-slate-50 p-3 text-sm text-slate-800">
                <p>Nothing to compare: {(cmp.error as ApiError).message}.</p>
                <CliCommand command={EVALUATE_CMD} label="Write a held-out report on the server:" />
              </div>
            ) : (
              <ErrorNotice error={cmp.error} />
            )}
            {cmp.data && !cmp.loading && !cmp.error && cmp.data.a === a && cmp.data.b === b ? <ComparisonView data={cmp.data} /> : null}
          </section>
        ) : null}

        {a ? (
          <section aria-label={`Held-out reports of ${a}`}>
            <h3 className="text-sm font-semibold">
              Held-out evaluation reports of A (<span className="font-mono text-xs">{a}</span>)
            </h3>
            {reports.loading ? <Loading label="Loading reports…" /> : null}
            <ErrorNotice error={reports.error} />
            {reports.data && !reports.loading ? (
              reports.data.length === 0 ? (
                <div className="text-sm">
                  <p>No held-out evaluation report has been written for this version.</p>
                  <CliCommand command={EVALUATE_CMD} label="Evaluation runs are CLI-only:" />
                </div>
              ) : (
                <>
                  {reports.data.some((r) => r.dataset.origin === "synthetic") ? (
                    <p role="note" className="mt-1 rounded bg-amber-50 p-2 text-xs text-amber-950">
                      Reports on synthetic data say nothing about accuracy on real documents.
                    </p>
                  ) : null}
                  <SummaryTable caption={`Held-out evaluation reports of ${family} @ ${a}`} items={reports.data} />
                </>
              )
            ) : null}
          </section>
        ) : null}
      </div>
    </Card>
  );
}

// ------------------------------------------------------------------ validation (secondary, admin)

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

function ValidationSection({ families }: { families: ModelFamily[] }) {
  const api = useApi();
  const rows = useAsync<Row[]>(
    async (s) =>
      Promise.all(
        families
          .filter((f) => f.active_version)
          .map(async (f) => {
            try {
              return { family: f, detail: await api.modelVersion(f.family, f.active_version!, s), error: null };
            } catch (e) {
              return { family: f, detail: null, error: e };
            }
          }),
      ),
    [api, families],
  );
  return (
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
                  <caption className="sr-only">
                    Training-time {name} metrics of {family.family} @ {family.active_version}
                  </caption>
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
  );
}

// ------------------------------------------------------------------ page

export function Evaluation() {
  const api = useApi();
  const { identity, can } = useAuth();
  const isAdmin = identity?.role === "admin";
  const canRead = can("models:read");
  const families = useAsync((s) => api.models(s), [api], canRead);

  return (
    <>
      <PageHeader
        title="Evaluation"
        description="Held-out evaluation reports and version comparisons from reports written by strataocr evaluate (CLI-only). Studio never computes or estimates metrics itself."
      />
      {!canRead ? (
        <p className="rounded-md border border-slate-300 bg-slate-50 p-3 text-sm text-slate-700">Your role cannot read models (needs models:read).</p>
      ) : (
        <div className="space-y-4">
          {families.loading ? <Loading label="Loading model families…" /> : null}
          <ErrorNotice error={families.error} />
          {families.data && families.data.length === 0 ? <p className="text-sm">No model families are registered.</p> : null}
          {families.data && families.data.length > 0 ? <HeldOutComparison families={families.data} /> : null}
        </div>
      )}

      <section aria-labelledby="validation-heading" className="mt-8">
        <h2 id="validation-heading" className="text-lg font-semibold text-slate-900">
          Training-time validation metrics (active models)
        </h2>
        <p className="mb-3 mt-1 max-w-3xl text-sm text-slate-600">
          Recorded in each active model's provenance during training, on a validation split (typically synthetic). Validation data steers
          training and is <strong>not</strong> a held-out test set: do not read these numbers as held-out accuracy.
        </p>
        {!isAdmin ? (
          <PermissionNotice what="Validation metrics (stored in model provenance)" />
        ) : families.data ? (
          <ValidationSection families={families.data} />
        ) : null}
      </section>
    </>
  );
}
