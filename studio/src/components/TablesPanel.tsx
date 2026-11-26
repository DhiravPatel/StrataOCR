import { useState } from "react";
import type { OCRResult } from "../api/types";
import { useApi } from "../lib/auth";
import { tableRows, tablesOf, type Highlight } from "../lib/document";
import { downloadBlob } from "../lib/format";
import { Button, ErrorNotice, StatusBadge } from "./ui";

export interface TablesPanelProps {
  result: OCRResult;
  documentId: string | null;
  canExport: boolean;
  /** Whether the server lists "table_csv" in /capabilities export_formats. */
  csvExportAvailable: boolean;
  highlightKey: string | null;
  onHighlight: (h: Highlight | null) => void;
}

const CSV_INVALID_REASON = "CSV export disabled: this table has merged cells or unassigned words, so CSV would misrepresent it.";

/** Table blocks of the result as accessible HTML tables (cell text is rendered as text). */
export function TablesPanel({ result, documentId, canExport, csvExportAvailable, highlightKey, onHighlight }: TablesPanelProps) {
  const api = useApi();
  const tables = tablesOf(result);
  const [busy, setBusy] = useState<number | null>(null);
  const [status, setStatus] = useState<{ index: number; error: unknown; done: string } | null>(null);

  async function downloadCsv(index: number) {
    if (!documentId) return;
    setBusy(index);
    setStatus(null);
    try {
      const { blob, filename } = await api.exportTable(documentId, index);
      downloadBlob(blob, filename);
      setStatus({ index, error: null, done: `Downloaded ${filename}` });
    } catch (e) {
      setStatus({ index, error: e, done: "" });
    } finally {
      setBusy(null);
    }
  }

  if (tables.length === 0) {
    return <p className="text-sm text-slate-600">This result contains no table blocks.</p>;
  }

  return (
    <div className="max-h-[40rem] space-y-6 overflow-auto pr-1">
      {tables.map(({ index, pageIdx, block, table }) => {
        const rows = tableRows(table);
        const csvDisabledReason = !documentId
          ? "No document id; export unavailable."
          : !canExport
            ? "Exports require the reviewer, operator or admin role."
            : !csvExportAvailable
              ? "The server does not offer table_csv export."
              : !table.csv_valid
                ? CSV_INVALID_REASON
                : null;
        const noteId = `table-${index}-csv-note`;
        const warnings = table.warnings ?? [];
        return (
          <section key={block.id} aria-label={`Table ${index + 1}`} className="space-y-2" data-testid={`table-${index}`}>
            <div className="flex flex-wrap items-center gap-2 text-sm">
              <h3 className="font-semibold">Table {index + 1}</h3>
              <span className="text-slate-700">
                page {pageIdx + 1} · {table.n_rows}×{table.n_cols} · {table.structure_version}
              </span>
              <StatusBadge status={table.ruled ? "stable" : "queued"} label={table.ruled ? "ruled" : "unruled"} />
              {!table.csv_valid ? <StatusBadge status="experimental" label="merged cells / CSV invalid" /> : null}
            </div>
            {warnings.length ? (
              <ul aria-label={`Table ${index + 1} warnings`} className="list-disc rounded border border-amber-300 bg-amber-50 py-1 pl-6 text-xs text-amber-950">
                {warnings.map((w, i) => (
                  <li key={i}>{w}</li>
                ))}
              </ul>
            ) : null}
            <div className="overflow-auto">
              <table className="border-collapse text-sm">
                <caption className="sr-only">
                  Table {index + 1} on page {pageIdx + 1}
                </caption>
                <tbody>
                  {rows.map((row, r) => (
                    <tr key={r}>
                      {row.map((g) => {
                        if ("empty" in g) {
                          return <td key={`e${g.col}`} data-empty="true" className="border border-slate-300 bg-slate-50 px-2 py-1" />;
                        }
                        const { cell, rowSpan, colSpan } = g;
                        const key = `table-${index}-cell-${cell.row}-${cell.col}`;
                        const selected = highlightKey === key;
                        const label = `Table ${index + 1}, row ${cell.row + 1}, column ${cell.col + 1}`;
                        return (
                          <td
                            key={`${cell.row}-${cell.col}`}
                            rowSpan={rowSpan > 1 ? rowSpan : undefined}
                            colSpan={colSpan > 1 ? colSpan : undefined}
                            className={`border border-slate-300 p-0 align-top ${selected ? "bg-yellow-100" : ""}`}
                          >
                            <button
                              type="button"
                              className="block h-full w-full px-2 py-1 text-left hover:bg-slate-100 focus:outline-none focus-visible:ring-2 focus-visible:ring-blue-700"
                              aria-pressed={selected}
                              title={`${label}: show on page`}
                              onClick={() =>
                                onHighlight(selected ? null : { key, label, pageIdx, polygons: [cell.polygon] })
                              }
                            >
                              {cell.text}
                            </button>
                          </td>
                        );
                      })}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <div className="flex flex-wrap items-center gap-2">
              {/* Disabled buttons don't receive hover events in every browser: the tooltip sits on a wrapper. */}
              <span title={csvDisabledReason ?? undefined}>
                <Button
                  onClick={() => void downloadCsv(index)}
                  disabled={csvDisabledReason !== null || busy !== null}
                  aria-describedby={csvDisabledReason ? noteId : undefined}
                >
                  {busy === index ? "Downloading CSV…" : "Download CSV"}
                </Button>
              </span>
              {csvDisabledReason ? (
                <span id={noteId} className="text-xs text-slate-700">
                  {csvDisabledReason}
                </span>
              ) : null}
            </div>
            {status?.index === index ? (
              <>
                <p role="status" aria-live="polite" className="text-xs text-slate-700">
                  {status.done}
                </p>
                {status.error ? <ErrorNotice error={status.error} title="Table CSV export failed" /> : null}
              </>
            ) : null}
          </section>
        );
      })}
    </div>
  );
}
