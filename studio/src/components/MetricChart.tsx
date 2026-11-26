import { useId, useMemo, useState } from "react";
import { formatNumber } from "../lib/format";

export interface SeriesPoint {
  step: number;
  value: number;
}

const W = 520;
const H = 200;
const M = { top: 12, right: 16, bottom: 28, left: 56 };
const SERIES = "#257de0";

function niceTicks(min: number, max: number, count = 4): number[] {
  if (min === max) return [min];
  const step = (max - min) / count;
  return Array.from({ length: count + 1 }, (_, i) => min + i * step);
}

/**
 * Single-series line chart (one metric per chart: small multiples rather than a dual axis).
 * Hover/focus shows a crosshair + tooltip; a table view of the exact values is always available.
 */
export function MetricChart({ title, points }: { title: string; points: SeriesPoint[] }) {
  const [hover, setHover] = useState<number | null>(null);
  const titleId = useId();
  const pts = useMemo(() => [...points].sort((a, b) => a.step - b.step).filter((p) => Number.isFinite(p.value)), [points]);
  if (pts.length === 0) return null;
  const first = pts[0]!;
  const last = pts[pts.length - 1]!;
  const xs = [first.step, last.step];
  let ymin = Math.min(...pts.map((p) => p.value));
  let ymax = Math.max(...pts.map((p) => p.value));
  if (ymin === ymax) {
    ymin -= Math.abs(ymin) * 0.1 || 1;
    ymax += Math.abs(ymax) * 0.1 || 1;
  }
  const iw = W - M.left - M.right;
  const ih = H - M.top - M.bottom;
  const x = (s: number) => M.left + (xs[1] === xs[0] ? iw / 2 : ((s - xs[0]!) / (xs[1]! - xs[0]!)) * iw);
  const y = (v: number) => M.top + ih - ((v - ymin) / (ymax - ymin)) * ih;
  const d = pts.map((p, i) => `${i === 0 ? "M" : "L"}${x(p.step).toFixed(1)},${y(p.value).toFixed(1)}`).join(" ");
  const hp = hover !== null ? pts[hover] : undefined;

  function onMove(e: React.MouseEvent<SVGRectElement>) {
    const rect = e.currentTarget.getBoundingClientRect();
    const px = ((e.clientX - rect.left) / rect.width) * iw + M.left;
    let best = 0;
    let bestD = Infinity;
    pts.forEach((p, i) => {
      const dd = Math.abs(x(p.step) - px);
      if (dd < bestD) {
        bestD = dd;
        best = i;
      }
    });
    setHover(best);
  }

  function onKey(e: React.KeyboardEvent) {
    if (e.key === "ArrowRight") setHover((h) => Math.min(pts.length - 1, (h ?? -1) + 1));
    else if (e.key === "ArrowLeft") setHover((h) => Math.max(0, (h ?? pts.length) - 1));
    else return;
    e.preventDefault();
  }

  return (
    <figure className="rounded-md border border-slate-200 bg-white p-3">
      <figcaption id={titleId} className="mb-1 text-sm font-semibold text-slate-900">
        {title} <span className="font-normal text-slate-600">({pts.length} points; last {formatNumber(last.value)} at step {last.step})</span>
      </figcaption>
      <div className="relative">
        <svg
          viewBox={`0 0 ${W} ${H}`}
          className="h-auto w-full"
          role="img"
          aria-labelledby={titleId}
          tabIndex={0}
          onKeyDown={onKey}
          onBlur={() => setHover(null)}
        >
          {niceTicks(ymin, ymax).map((t) => (
            <g key={t}>
              <line x1={M.left} x2={W - M.right} y1={y(t)} y2={y(t)} stroke="#e5e7eb" strokeWidth={1} />
              <text x={M.left - 6} y={y(t)} textAnchor="end" dominantBaseline="middle" fontSize={10} fill="#475569">
                {formatNumber(Number(t.toPrecision(3)))}
              </text>
            </g>
          ))}
          <line x1={M.left} x2={W - M.right} y1={M.top + ih} y2={M.top + ih} stroke="#94a3b8" />
          <text x={M.left} y={H - 8} fontSize={10} fill="#475569">
            step {xs[0]}
          </text>
          <text x={W - M.right} y={H - 8} fontSize={10} fill="#475569" textAnchor="end">
            step {xs[1]}
          </text>
          <path d={d} fill="none" stroke={SERIES} strokeWidth={2} strokeLinejoin="round" />
          {pts.length <= 12
            ? pts.map((p, i) => <circle key={`${p.step}-${i}`} cx={x(p.step)} cy={y(p.value)} r={4} fill={SERIES} stroke="#fff" strokeWidth={2} />)
            : null}
          {hp ? (
            <g>
              <line x1={x(hp.step)} x2={x(hp.step)} y1={M.top} y2={M.top + ih} stroke="#475569" strokeDasharray="3 3" />
              <circle cx={x(hp.step)} cy={y(hp.value)} r={5} fill={SERIES} stroke="#fff" strokeWidth={2} />
            </g>
          ) : null}
          <rect
            x={M.left}
            y={M.top}
            width={iw}
            height={ih}
            fill="transparent"
            onMouseMove={onMove}
            onMouseLeave={() => setHover(null)}
          />
        </svg>
        <p aria-live="polite" className="min-h-[1.25rem] text-xs text-slate-800">
          {hp ? `step ${hp.step}: ${formatNumber(hp.value)}` : "Hover or focus the chart and use ← → to inspect values."}
        </p>
      </div>
      <details className="mt-1 text-xs">
        <summary className="cursor-pointer text-slate-700">Table view</summary>
        <div className="max-h-48 overflow-auto">
          <table className="mt-1 w-full text-left">
            <thead>
              <tr>
                <th scope="col" className="pr-4">
                  step
                </th>
                <th scope="col">value</th>
              </tr>
            </thead>
            <tbody>
              {pts.map((p, i) => (
                <tr key={`${p.step}-${i}`}>
                  <td className="pr-4 font-mono">{p.step}</td>
                  <td className="font-mono">{formatNumber(p.value)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </details>
    </figure>
  );
}
