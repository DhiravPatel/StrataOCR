import type { Entity, OCRResult } from "../api/types";
import { minSourceScore, sourceHighlight, type Highlight } from "../lib/document";
import { formatScore } from "../lib/format";
import { StatusBadge } from "./ui";

export interface FieldsPanelProps {
  result: OCRResult;
  highlightKey: string | null;
  onHighlight: (h: Highlight | null) => void;
}

const linkCls = "text-left underline decoration-dotted underline-offset-2 hover:text-blue-800 focus:outline-none focus-visible:ring-2 focus-visible:ring-blue-700";

/** Document classification, key-value fields and entities from `result.document`. */
export function FieldsPanel({ result, highlightKey, onHighlight }: FieldsPanelProps) {
  const doc = result.document ?? null;
  const classification = doc?.classification ?? null;
  const fields = doc?.fields ?? null;

  function toggle(h: Highlight | null) {
    onHighlight(h && h.key === highlightKey ? null : h);
  }

  const byType = new Map<string, { entity: Entity; index: number }[]>();
  (fields?.entities ?? []).forEach((entity, index) => {
    const list = byType.get(entity.type) ?? [];
    list.push({ entity, index });
    byType.set(entity.type, list);
  });

  return (
    <div className="max-h-[40rem] space-y-5 overflow-auto pr-1 text-sm">
      <section aria-labelledby="fields-classification">
        <h3 id="fields-classification" className="font-semibold">
          Document classification
        </h3>
        {classification ? (
          <div className="mt-1 space-y-1">
            <p>
              <span className="font-medium" data-testid="classification-label">
                {classification.label}
              </span>{" "}
              <span className="text-slate-700">raw score {formatScore(classification.score)}</span>
            </p>
            {classification.alternatives.length ? (
              <p className="text-slate-700">
                Alternatives:{" "}
                {classification.alternatives.map(([label, score], i) => (
                  <span key={`${label}-${i}`}>
                    {i > 0 ? ", " : ""}
                    {label} ({formatScore(score)})
                  </span>
                ))}
              </p>
            ) : null}
            <p className="text-xs text-slate-700">
              Model{" "}
              <span className="font-mono">
                {classification.model.family}@{classification.model.version}
              </span>{" "}
              <StatusBadge status={classification.model.status} />{" "}
              {classification.model.smoke_test ? <StatusBadge status="smoke_test" label="smoke test" /> : null}
            </p>
            <p className="rounded border border-amber-300 bg-amber-50 p-2 text-xs text-amber-950">
              Synthetic-trained, uncalibrated: the score is a raw softmax output, not a probability.
            </p>
          </div>
        ) : (
          <p className="mt-1 text-slate-600">No classification in this result (no classifier model was active).</p>
        )}
      </section>

      {!fields ? (
        <p className="text-slate-600">This result has no extracted fields.</p>
      ) : (
        <>
          {fields.warnings.length ? (
            <section aria-label="Field warnings" className="rounded-md border border-amber-300 bg-amber-50 p-2 text-xs text-amber-950">
              <h3 className="font-semibold">Field warnings</h3>
              <ul className="mt-1 list-disc pl-5">
                {fields.warnings.map((w, i) => (
                  <li key={i}>{w}</li>
                ))}
              </ul>
            </section>
          ) : null}

          <section aria-labelledby="fields-kv">
            <h3 id="fields-kv" className="font-semibold">
              Key-value fields <span className="font-normal text-slate-600">({fields.version})</span>
            </h3>
            {fields.key_values.length === 0 ? (
              <p className="mt-1 text-slate-600">No key-value fields found.</p>
            ) : (
              <table className="mt-1 w-full border-collapse">
                <thead>
                  <tr className="text-left text-xs text-slate-700">
                    <th className="border-b border-slate-300 py-1 pr-2">Key</th>
                    <th className="border-b border-slate-300 py-1 pr-2">Value</th>
                    <th className="border-b border-slate-300 py-1 pr-2">Min raw score</th>
                  </tr>
                </thead>
                <tbody>
                  {fields.key_values.map((kv, i) => {
                    const key = `kv-${i}`;
                    const selected = highlightKey === key;
                    const label = `Field ${kv.key}`;
                    return (
                      <tr key={key} data-testid={key} className={selected ? "bg-yellow-100" : ""}>
                        <td className="border-b border-slate-200 py-1 pr-2">
                          <button
                            type="button"
                            className={linkCls}
                            aria-pressed={selected}
                            title="Show source words on page"
                            onClick={() => toggle(sourceHighlight(result, key, label, [kv.key_source, kv.value_source], kv.block_id))}
                          >
                            {kv.key}
                          </button>{" "}
                          {kv.ambiguous ? <StatusBadge status="experimental" label="ambiguous" /> : null}
                        </td>
                        <td className="border-b border-slate-200 py-1 pr-2">
                          {kv.value === null ? <span aria-label="no value">—</span> : kv.value}
                        </td>
                        <td className="border-b border-slate-200 py-1 pr-2 font-mono text-xs">
                          {formatScore(minSourceScore(kv.key_source, kv.value_source))}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            )}
          </section>

          <section aria-labelledby="fields-entities">
            <h3 id="fields-entities" className="font-semibold">
              Entities
            </h3>
            {byType.size === 0 ? (
              <p className="mt-1 text-slate-600">No entities found.</p>
            ) : (
              <div className="mt-1 space-y-2">
                {[...byType.entries()].map(([type, items]) => (
                  <div key={type}>
                    <h4 className="text-xs font-semibold uppercase tracking-wide text-slate-700">
                      {type} ({items.length})
                    </h4>
                    <ul className="ml-4 list-disc">
                      {items.map(({ entity, index }) => {
                        const key = `entity-${index}`;
                        const selected = highlightKey === key;
                        return (
                          <li key={key} className={selected ? "bg-yellow-100" : ""}>
                            <button
                              type="button"
                              className={linkCls}
                              aria-pressed={selected}
                              title="Show source words on page"
                              onClick={() => toggle(sourceHighlight(result, key, `${entity.type}: ${entity.text}`, [entity.source]))}
                            >
                              {entity.text}
                            </button>
                            {entity.normalized != null && entity.normalized !== entity.text ? (
                              <span className="text-slate-700"> → {entity.normalized}</span>
                            ) : null}{" "}
                            <span className="font-mono text-xs text-slate-600">raw score {formatScore(entity.source.min_score)}</span>
                          </li>
                        );
                      })}
                    </ul>
                  </div>
                ))}
              </div>
            )}
          </section>
        </>
      )}
    </div>
  );
}
