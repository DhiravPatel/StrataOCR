import { useCallback, useEffect, useId, useMemo, useRef, useState } from "react";
import type { ExportFormat, Line, OCRResult } from "../api/types";
import { Link } from "react-router-dom";
import { useApi } from "../lib/auth";
import { blockType, blockTypeStyle, tablesOf, type Highlight } from "../lib/document";
import { downloadBlob, formatScore } from "../lib/format";
import { FieldsPanel } from "./FieldsPanel";
import { PdfTextPanel } from "./PdfTextPanel";
import { PolygonOverlay, type OverlayLayers } from "./PolygonOverlay";
import { TablesPanel } from "./TablesPanel";
import { Button, Card, ErrorNotice, StatusBadge } from "./ui";

type DetailTab = "text" | "blocks" | "tables" | "fields" | "pdf";

const EXPORT_LABELS: Partial<Record<ExportFormat, string>> = { best_txt: "best text (PDF or OCR, per page)" };
const exportLabel = (f: ExportFormat) => EXPORT_LABELS[f] ?? f.toUpperCase();

/** Formats offered as whole-document exports; table_csv needs a table index (Tables panel). */
const PER_TABLE_FORMATS: ExportFormat[] = ["table_csv"];

export interface ResultViewerProps {
  result: OCRResult;
  /** Object URL of the locally selected image, or null when no image can be shown. */
  imageUrl: string | null;
  /** Why the image is missing (shown to the user when imageUrl is null). */
  noImageReason?: string;
  documentId: string | null;
  exportFormats: ExportFormat[];
  canExport: boolean;
}

/** Fits the page box to the available width (used when no image is available). */
const BLANK_PAGE_MAX_WIDTH = 760;

export function ResultViewer({ result, imageUrl: localImageUrl, noImageReason, documentId, exportFormats, canExport }: ResultViewerProps) {
  const api = useApi();
  const [serverImage, setServerImage] = useState<{ page: number; url: string } | null>(null);
  const [pageIdx, setPageIdx] = useState(0);
  const [layers, setLayers] = useState<OverlayLayers>({ blocks: false, lines: true, words: true });
  const [threshold, setThreshold] = useState(0.5);
  const [selectedLine, setSelectedLine] = useState<string | null>(null);
  const [selectedBlock, setSelectedBlock] = useState<string | null>(null);
  const [highlight, setHighlight] = useState<Highlight | null>(null);
  const [chosenTab, setTab] = useState<DetailTab>("text");
  const [edits, setEdits] = useState<Record<string, string>>({});
  const [exportState, setExportState] = useState<{ busy: ExportFormat | null; error: unknown; done: string }>({ busy: null, error: null, done: "" });
  const [size, setSize] = useState<{ w: number; h: number }>({ w: 0, h: 0 });
  const imgRef = useRef<HTMLImageElement>(null);
  const boxRef = useRef<HTMLDivElement>(null);
  const thresholdId = useId();
  const pageSelectId = useId();
  const tabsId = useId();

  const page = result.pages[pageIdx];
  const pdfText = page?.pdf_text_layer ?? null;
  // The PDF text tab exists only on pages that have such text.
  const tab: DetailTab = chosenTab === "pdf" && !pdfText ? "text" : chosenTab;

  // Without a local file (PDFs, documents reopened later) fetch the server-rendered page image.
  useEffect(() => {
    if (localImageUrl || !documentId || !page) return;
    let cancelled = false;
    let url: string | null = null;
    api
      .pageImage(documentId, page.index)
      .then((blob) => {
        if (cancelled) return;
        url = URL.createObjectURL(blob);
        setServerImage({ page: page.index, url });
      })
      .catch(() => {
        if (!cancelled) setServerImage(null);
      });
    return () => {
      cancelled = true;
      if (url) URL.revokeObjectURL(url);
    };
  }, [api, documentId, localImageUrl, page]);
  const imageUrl = localImageUrl ?? (serverImage && page && serverImage.page === page.index ? serverImage.url : null);
  const lines: Line[] = useMemo(
    () => (page ? page.blocks.flatMap((b) => b.lines).sort((a, b) => a.reading_order - b.reading_order) : []),
    [page],
  );

  useEffect(() => {
    setPageIdx(0);
    setEdits({});
    setSelectedLine(null);
    setSelectedBlock(null);
    setHighlight(null);
  }, [result]);

  const tableCount = useMemo(() => tablesOf(result).length, [result]);
  const pageBlocks = useMemo(() => (page ? [...page.blocks].sort((a, b) => a.reading_order - b.reading_order) : []), [page]);
  const pageBlockTypes = useMemo(() => [...new Set(pageBlocks.map(blockType))].sort(), [pageBlocks]);
  const overlayHighlight = highlight && highlight.pageIdx === pageIdx ? highlight : null;
  const documentExportFormats = exportFormats.filter((f) => !PER_TABLE_FORMATS.includes(f));

  /** Show a highlight, switching to the page that holds it. */
  const showHighlight = useCallback((h: Highlight | null) => {
    setHighlight(h);
    if (h) setPageIdx(h.pageIdx);
  }, []);

  const measure = useCallback(() => {
    if (imageUrl && imgRef.current) {
      setSize({ w: imgRef.current.clientWidth, h: imgRef.current.clientHeight });
    } else if (!imageUrl && boxRef.current && page) {
      const w = Math.min(boxRef.current.clientWidth || BLANK_PAGE_MAX_WIDTH, BLANK_PAGE_MAX_WIDTH);
      setSize({ w, h: (w * page.height) / Math.max(1, page.width) });
    }
  }, [imageUrl, page]);

  useEffect(() => {
    measure();
    if (typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver(() => measure());
    if (boxRef.current) ro.observe(boxRef.current);
    return () => ro.disconnect();
  }, [measure]);

  async function doExport(format: ExportFormat) {
    if (!documentId) return;
    setExportState({ busy: format, error: null, done: "" });
    try {
      const { blob, filename } = await api.exportDocument(documentId, format);
      downloadBlob(blob, filename);
      setExportState({ busy: null, error: null, done: `Downloaded ${filename}` });
    } catch (e) {
      setExportState({ busy: null, error: e, done: "" });
    }
  }

  function downloadLocalEdits() {
    const text = result.pages
      .map((p) =>
        p.blocks
          .flatMap((b) => b.lines)
          .sort((a, b) => a.reading_order - b.reading_order)
          .map((l) => edits[l.id] ?? l.text)
          .join("\n"),
      )
      .join("\n\n");
    downloadBlob(new Blob([text], { type: "text/plain;charset=utf-8" }), `${documentId ?? "result"}-local-edits.txt`);
  }

  const editCount = Object.keys(edits).length;
  const allWarnings = [...result.warnings, ...(page?.warnings ?? [])];

  return (
    <div className="space-y-4">
      {allWarnings.length > 0 || page?.error ? (
        <section aria-label="Result warnings" className="rounded-md border border-amber-300 bg-amber-50 p-3 text-sm text-amber-950">
          <h2 className="font-semibold">Warnings</h2>
          <ul className="mt-1 list-disc pl-5">
            {page?.error ? (
              <li>
                <span className="font-mono">{page.error.code}</span>: {page.error.message}
              </li>
            ) : null}
            {allWarnings.map((w, i) => (
              <li key={`${w.code}-${i}`}>
                <span className="font-mono">{w.code}</span>: {w.message}
              </li>
            ))}
          </ul>
        </section>
      ) : null}

      <div className="flex flex-wrap items-end gap-4 rounded-md border border-slate-200 bg-white p-3">
        <nav aria-label="Page navigation" className="flex items-center gap-2">
          <Button onClick={() => setPageIdx((i) => Math.max(0, i - 1))} disabled={pageIdx === 0}>
            ← Prev
          </Button>
          <label htmlFor={pageSelectId} className="text-sm">
            Page
          </label>
          <select
            id={pageSelectId}
            className="rounded border border-slate-400 px-2 py-1 text-sm"
            value={pageIdx}
            onChange={(e) => setPageIdx(Number(e.target.value))}
          >
            {result.pages.map((p, i) => (
              <option key={p.index} value={i}>
                {i + 1} of {result.pages.length}
              </option>
            ))}
          </select>
          <Button onClick={() => setPageIdx((i) => Math.min(result.pages.length - 1, i + 1))} disabled={pageIdx >= result.pages.length - 1}>
            Next →
          </Button>
        </nav>
        <fieldset className="flex items-center gap-3 text-sm">
          <legend className="sr-only">Overlay layers</legend>
          {(["blocks", "lines", "words"] as const).map((k) => (
            <label key={k} className="flex items-center gap-1">
              <input type="checkbox" checked={layers[k]} onChange={(e) => setLayers((l) => ({ ...l, [k]: e.target.checked }))} />
              {k}
            </label>
          ))}
        </fieldset>
        <div className="text-sm">
          <label htmlFor={thresholdId}>Low-confidence word threshold</label>{" "}
          <input
            id={thresholdId}
            type="number"
            min={0}
            max={1}
            step={0.05}
            value={threshold}
            onChange={(e) => {
              const v = Number(e.target.value);
              if (Number.isFinite(v)) setThreshold(Math.min(1, Math.max(0, v)));
            }}
            className="w-20 rounded border border-slate-400 px-2 py-1"
          />
          <p className="text-xs text-slate-600">Client-side highlight only; scores are raw model outputs, not calibrated probabilities.</p>
        </div>
      </div>

      <div className="grid gap-4 xl:grid-cols-[minmax(0,3fr)_minmax(0,2fr)]">
        <Card title={`Page ${pageIdx + 1}${page ? ` · ${page.width}×${page.height}px` : ""}`}>
          <p className="mb-2 text-xs text-slate-700">
            Legend: <span className="font-semibold text-blue-800">blue solid</span> = line ·{" "}
            <span className="font-semibold text-green-800">green dashed</span> = word ·{" "}
            <span className="font-semibold text-red-800">red filled</span> = low-confidence word ·{" "}
            <span className="font-semibold text-violet-800">colored outline</span> = block (by layout type, see below) ·{" "}
            <span className="font-semibold text-yellow-800">yellow filled</span> = selected table cell / field source
          </p>
          {layers.blocks && pageBlockTypes.length ? (
            <ul aria-label="Block type legend" className="mb-2 flex flex-wrap gap-x-3 gap-y-1 text-xs text-slate-800">
              {pageBlockTypes.map((t) => {
                const st = blockTypeStyle(t);
                return (
                  <li key={t} className="flex items-center gap-1">
                    <svg width="22" height="10" aria-hidden="true">
                      <rect
                        x="1"
                        y="1"
                        width="20"
                        height="8"
                        fill={t === "figure" ? "rgba(161,98,7,0.10)" : "none"}
                        stroke={st.color}
                        strokeWidth={2}
                        strokeDasharray={t === "figure" ? undefined : st.dash}
                      />
                    </svg>
                    {t}
                  </li>
                );
              })}
            </ul>
          ) : null}
          {overlayHighlight ? (
            <p className="mb-2 flex flex-wrap items-center gap-2 text-xs text-slate-800">
              <span>
                Highlighted: <span className="font-medium">{overlayHighlight.label}</span>
              </span>
              <Button variant="ghost" onClick={() => setHighlight(null)}>
                Clear highlight
              </Button>
            </p>
          ) : null}
          <div ref={boxRef} className="w-full">
            {page ? (
              imageUrl ? (
                <div className="relative inline-block max-w-full">
                  <img
                    ref={imgRef}
                    src={imageUrl}
                    alt={`Uploaded page ${pageIdx + 1}`}
                    className="block h-auto max-w-full"
                    onLoad={measure}
                  />
                  {size.w > 0 ? (
                    <PolygonOverlay
                      page={page}
                      displayWidth={size.w}
                      displayHeight={size.h}
                      layers={layers}
                      lowConfidenceThreshold={threshold}
                      selectedLineId={selectedLine}
                      onSelectLine={setSelectedLine}
                      selectedBlockId={selectedBlock}
                      highlight={overlayHighlight}
                    />
                  ) : null}
                </div>
              ) : (
                <>
                  <p className="mb-2 rounded bg-slate-100 p-2 text-xs text-slate-800">
                    {noImageReason ?? "No page image available."} Polygons are drawn on a blank page outline at the page's aspect ratio.
                  </p>
                  <div className="relative border border-slate-300 bg-white" style={{ width: size.w || undefined, height: size.h || undefined }}>
                    {size.w > 0 ? (
                      <PolygonOverlay
                        page={page}
                        displayWidth={size.w}
                        displayHeight={size.h}
                        layers={layers}
                        lowConfidenceThreshold={threshold}
                        selectedLineId={selectedLine}
                        onSelectLine={setSelectedLine}
                        selectedBlockId={selectedBlock}
                        highlight={overlayHighlight}
                      />
                    ) : null}
                  </div>
                </>
              )
            ) : (
              <p className="text-sm">This result has no pages.</p>
            )}
          </div>
          {page ? (
            <p className="mt-2 text-xs text-slate-700">
              Quality: blur variance {formatScore(page.quality.blur_variance, 1)} · contrast {formatScore(page.quality.contrast)} · skew{" "}
              {formatScore(page.quality.skew_degrees, 2)}° · rotation applied {page.rotation_applied}°
            </p>
          ) : null}
        </Card>

        <Card
          title="Result details"
          actions={
            tab === "text" && editCount > 0 ? (
              <Button variant="ghost" onClick={() => setEdits({})}>
                Discard local edits
              </Button>
            ) : null
          }
        >
          <div role="tablist" aria-label="Result details" className="mb-3 flex flex-wrap gap-1 border-b border-slate-200">
            {(
              [
                ["text", "Text"],
                ["blocks", `Blocks (${pageBlocks.length})`],
                ["tables", `Tables (${tableCount})`],
                ["fields", "Fields"],
                ...(pdfText ? ([["pdf", "PDF text"]] as const) : []),
              ] as const
            ).map(([k, label]) => (
              <button
                key={k}
                type="button"
                role="tab"
                id={`${tabsId}-tab-${k}`}
                aria-selected={tab === k}
                aria-controls={`${tabsId}-panel-${k}`}
                tabIndex={tab === k ? 0 : -1}
                onClick={() => setTab(k)}
                className={`-mb-px rounded-t border px-3 py-1 text-sm focus:outline-none focus-visible:ring-2 focus-visible:ring-blue-700 ${
                  tab === k ? "border-slate-200 border-b-white bg-white font-semibold" : "border-transparent text-slate-700 hover:bg-slate-50"
                }`}
              >
                {label}
              </button>
            ))}
          </div>
          <div role="tabpanel" id={`${tabsId}-panel-${tab}`} aria-labelledby={`${tabsId}-tab-${tab}`}>
            {tab === "text" ? (
              <>
                <h3 className="sr-only">Recognized text</h3>
              <p className="mb-2 rounded border border-blue-200 bg-blue-50 p-2 text-xs text-blue-950">
                <strong>Local edits, not saved to server.</strong> Edits here live only in this browser tab and are lost on reload. For persistent,
                reviewed corrections (saved with history), use the{" "}
                <Link to="/annotation" className="underline">
                  Annotation
                </Link>{" "}
                screen. {editCount > 0 ? `${editCount} line(s) edited.` : ""}
              </p>
              {lines.length === 0 ? <p className="text-sm text-slate-600">No text lines detected on this page.</p> : null}
              <ol className="max-h-[32rem] space-y-1 overflow-auto pr-1">
                {lines.map((l) => {
                  const edited = edits[l.id] !== undefined;
                  const selected = selectedLine === l.id;
                  return (
                    <li
                      key={l.id}
                      className={`rounded border p-2 ${selected ? "border-blue-700 bg-blue-50" : "border-slate-200"} ${l.low_confidence ? "border-l-4 border-l-red-700" : ""}`}
                    >
                      <div className="flex flex-wrap items-center gap-2 text-xs text-slate-700">
                        <button type="button" className="font-mono underline" onClick={() => setSelectedLine(selected ? null : l.id)} aria-pressed={selected}>
                          #{l.reading_order + 1}
                        </button>
                        <span>score {formatScore(l.score)}</span>
                        {l.calibrated_confidence != null ? (
                          <span title="Calibrated on real validation pages for this exact model and configuration: expected share of correctly read words">
                            calibrated {formatScore(l.calibrated_confidence)}
                          </span>
                        ) : null}
                        {l.low_confidence ? <StatusBadge status="failed" label="low confidence" /> : null}
                        {l.script ? <span>{l.script}</span> : null}
                        {l.language_hints.length ? <span>hints: {l.language_hints.join(", ")}</span> : null}
                        {edited ? <StatusBadge status="candidate" label="edited locally" /> : null}
                      </div>
                      <input
                        aria-label={`Line ${l.reading_order + 1} text (local edit)`}
                        dir={l.direction}
                        className="mt-1 w-full rounded border border-slate-300 px-2 py-1 text-sm focus:border-blue-700 focus:outline-none focus:ring-1 focus:ring-blue-700"
                        value={edits[l.id] ?? l.text}
                        onFocus={() => setSelectedLine(l.id)}
                        onChange={(e) => {
                          const v = e.target.value;
                          setEdits((m) => {
                            const next = { ...m };
                            if (v === l.text) delete next[l.id];
                            else next[l.id] = v;
                            return next;
                          });
                        }}
                      />
                      {edited ? <p className="mt-1 text-xs text-slate-600">Original: {l.text}</p> : null}
                    </li>
                  );
                })}
              </ol>
              <div className="mt-2">
                <Button onClick={downloadLocalEdits} disabled={editCount === 0}>
                  Download text with local edits (.txt, generated in browser)
                </Button>
              </div>
              </>
            ) : null}
            {tab === "blocks" ? (
              <>
                <p className="mb-2 text-xs text-slate-700">
                  Layout blocks on this page in reading order. Scores are raw layout model outputs, not calibrated probabilities. Type
                  "text" means no layout model was active or the text lies outside every layout region.
                </p>
                {pageBlocks.length === 0 ? <p className="text-sm text-slate-600">No blocks on this page.</p> : null}
                <ol className="max-h-[32rem] space-y-1 overflow-auto pr-1">
                  {pageBlocks.map((b) => {
                    const t = blockType(b);
                    const st = blockTypeStyle(t);
                    const selected = selectedBlock === b.id;
                    const preview = b.lines.map((l) => l.text).join(" ");
                    return (
                      <li key={b.id} className={`rounded border p-2 text-sm ${selected ? "border-violet-700 bg-violet-50" : "border-slate-200"}`}>
                        <div className="flex flex-wrap items-center gap-2 text-xs text-slate-700">
                          <button
                            type="button"
                            className="font-mono underline"
                            aria-pressed={selected}
                            onClick={() => {
                              setSelectedBlock(selected ? null : b.id);
                              if (!selected) setLayers((l) => ({ ...l, blocks: true }));
                            }}
                          >
                            #{b.reading_order + 1}
                          </button>
                          <span
                            className="inline-flex items-center rounded-full border-2 px-2 py-0.5 font-medium text-slate-900"
                            style={{ borderColor: st.color, borderStyle: st.dash ? "dashed" : "solid" }}
                            data-testid="block-type"
                          >
                            {t}
                          </span>
                          <span>raw score {formatScore(b.layout_score ?? null)}</span>
                          <span>
                            {b.lines.length} line{b.lines.length === 1 ? "" : "s"}
                          </span>
                          {b.table ? <span>table {b.table.n_rows}×{b.table.n_cols}</span> : null}
                        </div>
                        {preview ? (
                          <p className="mt-1 line-clamp-2 text-slate-800">{preview}</p>
                        ) : (
                          <p className="mt-1 text-xs text-slate-600">{t === "figure" ? "Figure region (no text lines)." : "No text lines."}</p>
                        )}
                      </li>
                    );
                  })}
                </ol>
              </>
            ) : null}
            {tab === "tables" ? (
              <TablesPanel
                result={result}
                documentId={documentId}
                canExport={canExport}
                csvExportAvailable={exportFormats.includes("table_csv")}
                highlightKey={highlight?.key ?? null}
                onHighlight={showHighlight}
              />
            ) : null}
            {tab === "fields" ? <FieldsPanel result={result} highlightKey={highlight?.key ?? null} onHighlight={showHighlight} /> : null}
            {tab === "pdf" && pdfText ? <PdfTextPanel layer={pdfText} /> : null}
          </div>
        </Card>
      </div>

      <Card title="Export (from server)">
        {!documentId ? (
          <p className="text-sm">No document id; export unavailable.</p>
        ) : !canExport ? (
          <p className="text-sm text-slate-700">Exports require the reviewer, operator or admin role.</p>
        ) : (
          <>
            <p className="mb-2 text-xs text-slate-700">
              Exports the document's latest succeeded OCR job as stored on the server (local edits are not included). Single-table CSV
              downloads are in the Tables tab.
            </p>
            <div className="flex flex-wrap gap-2">
              {documentExportFormats.map((f) => (
                <Button key={f} onClick={() => void doExport(f)} disabled={exportState.busy !== null}>
                  {exportState.busy === f ? `Exporting ${exportLabel(f)}…` : `Export ${exportLabel(f)}`}
                </Button>
              ))}
            </div>
            <p role="status" aria-live="polite" className="mt-1 text-xs text-slate-700">
              {exportState.done}
            </p>
            {exportState.error ? <ErrorNotice error={exportState.error} title="Export failed" /> : null}
          </>
        )}
      </Card>

      <Card title="Models and timings">
        <ul className="space-y-1 text-sm">
          {Object.entries(result.models).map(([role, m]) => (
            <li key={role} className="flex flex-wrap items-center gap-2">
              <span className="w-24 text-slate-600">{role}</span>
              <span className="font-mono text-xs">
                {m.family}@{m.version}
              </span>
              <StatusBadge status={m.status} />
              {m.smoke_test ? <StatusBadge status="smoke_test" label="smoke test" /> : null}
            </li>
          ))}
        </ul>
        <p className="mt-2 text-xs text-slate-700">
          Schema {result.schema_version} · preprocessing {result.preprocessing_version} · request id {result.request_id} · total{" "}
          {formatScore(result.timings_ms.total ?? null, 0)} ms
        </p>
      </Card>
    </div>
  );
}
