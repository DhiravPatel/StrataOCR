import { useCallback, useEffect, useId, useMemo, useState } from "react";
import { Link, useParams } from "react-router-dom";
import { ApiError } from "../api/client";
import type { AnnotationContent, AnnotationRevision, AnnotationView, AnnRegion, Point, RegionLevel } from "../api/types";
import { AnnotationCanvas } from "../components/AnnotationCanvas";
import { TableStructureEditor, selectionCells, type TableSelection } from "../components/TableStructureEditor";
import { UnsavedChangesGuard } from "../components/UnsavedChangesGuard";
import { Button, Card, ConfirmDialog, ErrorNotice, LiveStatus, Loading, PageHeader, StatusBadge } from "../components/ui";
import {
  CATEGORIES,
  LANGUAGES,
  LEVELS,
  LEVEL_STYLE,
  MAX_TEXT,
  actorId,
  clampPoint,
  describeChanges,
  filterRegions,
  newRegion,
  rectPolygon,
  replaceRegion,
  tableRegionIds,
} from "../lib/annotation";
import { MAX_GRID_SIDE, TableEditError, cellAt, createTable, validateTables } from "../lib/tableEdit";
import { useApi, useAuth } from "../lib/auth";
import { useAsync } from "../lib/hooks";
import { formatBytes, formatTime, shortHash } from "../lib/format";

const MAX_LISTED = 300;
const MAX_PROBLEMS_SHOWN = 20;

function who(id: string | null | undefined, kind: string | null | undefined, me: string | null): string {
  if (!id) return "—";
  const k = kind === "session" ? "user" : kind === "api_key" ? "API key" : kind ? kind : "actor";
  return `${k} ${shortHash(id, 8)}${me && id === me ? " (you)" : ""}`;
}

export function AnnotationEditor() {
  const { id = "" } = useParams();
  const api = useApi();
  const { identity, can } = useAuth();
  const me = actorId(identity);
  const canWrite = can("annotations:write");
  const canReview = can("annotations:review");

  const [view, setView] = useState<AnnotationView | null>(null);
  const [draft, setDraft] = useState<AnnotationContent | null>(null);
  const [dirty, setDirty] = useState(false);
  const [loadError, setLoadError] = useState<unknown>(null);
  const [loadTick, setLoadTick] = useState(0);
  const [image, setImage] = useState<{ state: "loading" | "ready" | "failed"; url: string | null }>({ state: "loading", url: null });

  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [levelFilter, setLevelFilter] = useState<RegionLevel | "">("");
  const [search, setSearch] = useState("");
  const [newLevel, setNewLevel] = useState<RegionLevel>("line");
  const [drawing, setDrawing] = useState(false);
  const [tableSel, setTableSel] = useState<TableSelection | null>(null);
  const [newRows, setNewRows] = useState("2");
  const [newCols, setNewCols] = useState("2");
  const [tableError, setTableError] = useState("");

  const [saveComment, setSaveComment] = useState("");
  const [busy, setBusy] = useState<string | null>(null);
  const [actionError, setActionError] = useState<unknown>(null);
  const [conflict, setConflict] = useState<string | null>(null);
  const [notice, setNotice] = useState("");
  const [reviewComment, setReviewComment] = useState("");

  const [oldView, setOldView] = useState<AnnotationView | null>(null);
  const [revertTarget, setRevertTarget] = useState<number | null>(null);
  const [reloadConfirm, setReloadConfirm] = useState(false);

  const revisions = useAsync<AnnotationRevision[]>((s) => api.annotationRevisions(id, s), [api, id], !!id);

  const ids = {
    level: useId(),
    search: useId(),
    newLevel: useId(),
    comment: useId(),
    review: useId(),
    text: useId(),
    lang: useId(),
    cat: useId(),
    order: useId(),
    ignore: useId(),
    rows: useId(),
    cols: useId(),
    problems: useId(),
  };

  const adopt = useCallback((v: AnnotationView) => {
    setView(v);
    setDraft(v.content);
    setDirty(false);
    setConflict(null);
    setTableSel(null);
  }, []);

  // Load the current revision.
  useEffect(() => {
    if (!id) return;
    const ctrl = new AbortController();
    setLoadError(null);
    api
      .getAnnotation(id, undefined, ctrl.signal)
      .then((v) => {
        if (!ctrl.signal.aborted) {
          adopt(v);
          setOldView(null);
        }
      })
      .catch((e: unknown) => {
        if (!ctrl.signal.aborted) setLoadError(e);
      });
    return () => ctrl.abort();
  }, [api, id, loadTick, adopt]);

  // Server-rendered page image (same pixel geometry as the annotation).
  const docId = view?.document_id;
  const pageIndex = view?.page_index;
  useEffect(() => {
    if (!docId || pageIndex === undefined) return;
    let cancelled = false;
    let url: string | null = null;
    setImage({ state: "loading", url: null });
    api
      .pageImage(docId, pageIndex)
      .then((blob) => {
        if (cancelled) return;
        url = URL.createObjectURL(blob);
        setImage({ state: "ready", url });
      })
      .catch(() => {
        if (!cancelled) setImage({ state: "failed", url: null });
      });
    return () => {
      cancelled = true;
      if (url) URL.revokeObjectURL(url);
    };
  }, [api, docId, pageIndex]);

  // Warn before leaving the page (reload / close tab) with unsaved edits.
  useEffect(() => {
    if (!dirty) return;
    const onBeforeUnload = (e: BeforeUnloadEvent) => {
      e.preventDefault();
      e.returnValue = "";
    };
    window.addEventListener("beforeunload", onBeforeUnload);
    return () => window.removeEventListener("beforeunload", onBeforeUnload);
  }, [dirty]);

  // Escape cancels draw mode.
  useEffect(() => {
    if (!drawing) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setDrawing(false);
    };
    document.addEventListener("keydown", onKey);
    return () => document.removeEventListener("keydown", onKey);
  }, [drawing]);

  const readOnly = !canWrite || oldView !== null;
  const shown: AnnotationContent | null = oldView ? oldView.content : draft;
  const visible = useMemo(() => (shown ? filterRegions(shown.regions, levelFilter, search) : []), [shown, levelFilter, search]);
  const tableIds = useMemo(() => (shown ? tableRegionIds(shown.tables) : new Set<string>()), [shown]);
  const selected = shown?.regions.find((r) => r.id === selectedId) ?? null;
  const tableOf = useMemo(() => {
    const m = new Map<string, string>();
    for (const t of shown?.tables ?? []) {
      if (t.region_id) m.set(t.region_id, t.id);
      for (const c of t.cells) m.set(c.region_id, t.id);
    }
    return m;
  }, [shown]);
  // Cells of the table selection, highlighted on the page overlay too.
  const highlightIds = useMemo(() => {
    const t = tableSel && shown ? shown.tables.find((x) => x.id === tableSel.tableId) : undefined;
    return new Set(t ? selectionCells(t, tableSel).cells.map((c) => c.region_id) : []);
  }, [shown, tableSel]);
  // Client-side mirror of the server's structural rules; the server stays the authority (422 is shown as is).
  const problems = useMemo(() => (draft && !readOnly ? validateTables(draft) : []), [draft, readOnly]);

  function edit(fn: (c: AnnotationContent) => AnnotationContent) {
    if (readOnly || !draft) return;
    setDraft(fn(draft));
    setDirty(true);
    setNotice("");
  }
  /** Select a region from the page or the region list (ends any table cell selection). */
  function selectRegion(rid: string | null) {
    setSelectedId(rid);
    setTableSel(null);
  }
  function applyTableEdit(next: AnnotationContent, sel: TableSelection | null, message: string) {
    edit(() => next);
    setTableSel(sel);
    const t = sel ? next.tables.find((x) => x.id === sel.tableId) : undefined;
    setSelectedId(t && sel ? (cellAt(t, sel.focus.row, sel.focus.col)?.region_id ?? null) : null);
    setTableError("");
    setNotice(message);
  }
  function createTableFromSelected() {
    if (!selected || !draft) return;
    try {
      const { content: next, tableId } = createTable(draft, selected.id, Number(newRows), Number(newCols));
      const t = next.tables.find((x) => x.id === tableId)!;
      applyTableEdit(
        next,
        { tableId, anchor: { row: 0, col: 0 }, focus: { row: 0, col: 0 } },
        `Created table ${tableId} (${t.n_rows} × ${t.n_cols}) on region ${selected.id}; its ${t.cells.length} cells are new block regions. Adjust their polygons if needed.`,
      );
    } catch (e) {
      if (e instanceof TableEditError) setTableError(e.message);
      else throw e;
    }
  }
  function patchSelected(patch: Partial<AnnRegion>) {
    if (!selected) return;
    edit((c) => replaceRegion(c, selected.id, patch));
  }
  function addRegion(polygon: Point[]) {
    if (!draft) return;
    const r = newRegion(draft.regions, newLevel, polygon);
    edit((c) => ({ ...c, regions: [...c.regions, r] }));
    setSelectedId(r.id);
    setDrawing(false);
    setNotice(`Added ${r.level} region ${r.id}. Enter its text below.`);
  }
  function addCentredBox() {
    if (!draft) return;
    const w = draft.width;
    const h = draft.height;
    addRegion(rectPolygon([w * 0.4, h * 0.45], [w * 0.6, h * 0.55], w, h));
  }
  function moveVertex(regionId: string, index: number, p: Point) {
    edit((c) => ({
      ...c,
      regions: c.regions.map((r) => (r.id === regionId ? { ...r, polygon: r.polygon.map((q, i) => (i === index ? p : q)) } : r)),
    }));
  }
  function setVertexAxis(index: number, axis: 0 | 1, raw: string) {
    if (!selected || !draft) return;
    const v = Number(raw);
    if (raw.trim() === "" || !Number.isFinite(v)) return;
    const q = selected.polygon[index];
    if (!q) return;
    const next: Point = axis === 0 ? [v, q[1]] : [q[0], v];
    moveVertex(selected.id, index, clampPoint(next, draft.width, draft.height));
  }
  function deleteSelected() {
    if (!selected || tableIds.has(selected.id)) return;
    const gone = selected.id;
    edit((c) => ({ ...c, regions: c.regions.filter((r) => r.id !== gone) }));
    setSelectedId(null);
    setNotice(`Deleted region ${gone} (not saved yet).`);
  }

  async function run<T>(label: string, fn: () => Promise<T>): Promise<T | undefined> {
    setBusy(label);
    setActionError(null);
    setNotice("");
    try {
      return await fn();
    } catch (e) {
      setActionError(e);
      return undefined;
    } finally {
      setBusy(null);
    }
  }

  async function save() {
    if (!view || !draft || !dirty) return;
    if (validateTables(draft).length > 0) return; // listed next to the Save button
    setBusy("save");
    setActionError(null);
    setConflict(null);
    try {
      const base = view.current_revision;
      const v = await api.saveAnnotation(view.id, base, draft, saveComment);
      adopt(v);
      setSaveComment("");
      setNotice(v.current_revision === base ? `No changes to save; still revision ${base}.` : `Saved revision ${v.current_revision}.`);
      revisions.reload();
    } catch (e) {
      if (e instanceof ApiError && e.status === 409) {
        setConflict(
          `This annotation was changed by someone else since revision ${view.current_revision} (${e.message}). Reload to get the latest version; your unsaved edits here will be lost, so copy anything you need first.`,
        );
      } else {
        setActionError(e);
      }
    } finally {
      setBusy(null);
    }
  }

  async function transition(kind: "submit" | "approve" | "reject") {
    if (!view) return;
    const rev = view.current_revision;
    const res = await run(kind, () =>
      kind === "submit"
        ? api.submitAnnotation(view.id, rev)
        : kind === "approve"
          ? api.approveAnnotation(view.id, rev, reviewComment)
          : api.rejectAnnotation(view.id, rev, reviewComment.trim()),
    );
    if (res) {
      setView({ ...view, ...res });
      setReviewComment("");
      setNotice(kind === "submit" ? "Submitted for review." : kind === "approve" ? "Approved." : "Rejected with comment.");
    }
  }

  async function viewRevision(rev: number) {
    if (!view) return;
    if (rev === view.current_revision) {
      setOldView(null);
      return;
    }
    const v = await run("view", () => api.getAnnotation(view.id, rev));
    if (v) {
      setOldView(v);
      setDrawing(false);
    }
  }

  async function confirmRevert() {
    if (!view || revertTarget === null) return;
    const target = revertTarget;
    const v = await run("revert", () => api.revertAnnotation(view.id, view.current_revision, target));
    setRevertTarget(null);
    if (v) {
      adopt(v);
      setOldView(null);
      setNotice(`Reverted to revision ${target} as new revision ${v.current_revision}.`);
      revisions.reload();
    }
  }

  if (loadError && !view) {
    return (
      <>
        <PageHeader title="Annotation" />
        <ErrorNotice error={loadError} title="Could not load the annotation" />
        <p className="mt-3 text-sm">
          <Link className="text-blue-800 underline" to="/annotation">
            Back to annotations
          </Link>
        </p>
      </>
    );
  }
  if (!view || !draft || !shown) {
    return (
      <>
        <PageHeader title="Annotation" />
        <Loading label="Loading annotation…" />
      </>
    );
  }

  const mine = me !== null && view.author_id === me;
  const statusEditable = view.status === "draft" || view.status === "rejected";

  return (
    <>
      <PageHeader
        title="Annotation"
        description={
          <>
            {view.filename ? <span className="font-medium">{view.filename}</span> : <span className="font-mono text-xs">{view.document_id}</span>} · page{" "}
            {view.page_index + 1} · {shown.width}×{shown.height}px · {shown.regions.length} regions, {shown.tables.length} tables
          </>
        }
        actions={
          <Link className="text-sm text-blue-800 underline" to="/annotation">
            All annotations
          </Link>
        }
      />

      {/* ------------------------------------------------------------ workflow bar */}
      <section aria-label="Review workflow" className="mb-4 rounded-lg border border-slate-200 bg-white p-4 shadow-sm">
        <div className="flex flex-wrap items-center gap-3 text-sm">
          <span>
            Status: <StatusBadge status={view.status} />
          </span>
          <span>
            Revision <strong>{view.current_revision}</strong> by {who(view.author_id, view.author_kind, me)}
          </span>
          {dirty ? (
            <span role="status" className="rounded bg-amber-100 px-2 py-0.5 text-xs font-semibold text-amber-950">
              Unsaved changes
            </span>
          ) : (
            <span className="text-xs text-slate-600">All changes saved</span>
          )}
        </div>
        {view.review_comment || view.reviewed_by ? (
          <div className="mt-2 rounded border border-slate-200 bg-slate-50 p-2 text-sm">
            <p className="text-xs text-slate-600">
              Reviewed by {who(view.reviewed_by, null, me)} · {formatTime(view.reviewed_at)}
            </p>
            {view.review_comment ? (
              <p className="mt-1 whitespace-pre-wrap">
                <span className="font-medium">Review comment:</span> {view.review_comment}
              </p>
            ) : null}
          </div>
        ) : null}
        <div className="mt-3 flex flex-wrap items-end gap-3">
          {canWrite ? (
            <div>
              <Button variant="primary" onClick={() => void transition("submit")} disabled={!statusEditable || dirty || busy !== null || oldView !== null}>
                Submit for review
              </Button>
              {dirty && statusEditable ? <p className="mt-1 text-xs text-slate-700">Save your changes before submitting.</p> : null}
              {!statusEditable ? <p className="mt-1 text-xs text-slate-700">Only draft or rejected annotations can be submitted.</p> : null}
            </div>
          ) : null}
          {canReview && view.status === "submitted" ? (
            <>
              <div>
                <label htmlFor={ids.review} className="block text-xs font-medium">
                  Review comment (required to reject)
                </label>
                <textarea
                  id={ids.review}
                  value={reviewComment}
                  maxLength={2000}
                  onChange={(e) => setReviewComment(e.target.value)}
                  rows={2}
                  className="mt-1 w-72 rounded border border-slate-300 px-2 py-1 text-sm"
                />
              </div>
              <div>
                <Button
                  variant="primary"
                  onClick={() => void transition("approve")}
                  disabled={mine || dirty || busy !== null}
                  aria-describedby={mine ? `${ids.review}-own` : undefined}
                >
                  Approve
                </Button>
                {mine ? (
                  <p id={`${ids.review}-own`} className="mt-1 max-w-xs text-xs text-slate-700">
                    You authored the current revision, so you cannot approve it (four-eyes rule). Another reviewer must approve.
                  </p>
                ) : null}
              </div>
              <Button variant="danger" onClick={() => void transition("reject")} disabled={!reviewComment.trim() || busy !== null}>
                Reject
              </Button>
            </>
          ) : null}
          {canReview && view.status !== "submitted" ? <p className="text-xs text-slate-700">Approve / reject become available once the annotation is submitted.</p> : null}
        </div>
      </section>

      <div className="mb-3 space-y-2">
        {notice ? <LiveStatus>{notice}</LiveStatus> : null}
        <ErrorNotice error={actionError} />
        {conflict ? (
          <div role="alert" className="rounded-md border border-amber-400 bg-amber-50 p-3 text-sm text-amber-950">
            <p className="font-semibold">Changed by someone else</p>
            <p className="mt-1">{conflict}</p>
            <Button className="mt-2" onClick={() => setReloadConfirm(true)}>
              Reload latest version
            </Button>
          </div>
        ) : null}
        {oldView ? (
          <div role="note" aria-label="Viewing an old revision" className="rounded-md border-l-4 border-slate-600 bg-slate-100 p-3 text-sm">
            <p className="font-semibold">
              Viewing revision {oldView.revision} (read-only). The current revision is {view.current_revision}.
            </p>
            <div className="mt-2 flex flex-wrap gap-2">
              <Button onClick={() => setOldView(null)}>Back to current revision</Button>
              {canWrite ? (
                <Button variant="danger" onClick={() => setRevertTarget(oldView.revision)} disabled={busy !== null}>
                  Revert to revision {oldView.revision}
                </Button>
              ) : null}
            </div>
          </div>
        ) : null}
        {!canWrite ? <p className="text-sm text-slate-700">Your role can view annotations but not edit them.</p> : null}
      </div>

      <div className="grid gap-4 xl:grid-cols-[minmax(0,3fr)_minmax(22rem,2fr)]">
        {/* ------------------------------------------------------------ page + tools */}
        <Card title="Page">
          {!readOnly ? (
            <div className="mb-3 flex flex-wrap items-end gap-2">
              <div>
                <label htmlFor={ids.newLevel} className="block text-xs font-medium">
                  New region level
                </label>
                <select id={ids.newLevel} value={newLevel} onChange={(e) => setNewLevel(e.target.value as RegionLevel)} className="mt-1 rounded border border-slate-300 px-2 py-1 text-sm">
                  {LEVELS.map((l) => (
                    <option key={l} value={l}>
                      {l}
                    </option>
                  ))}
                </select>
              </div>
              <Button aria-pressed={drawing} variant={drawing ? "primary" : "secondary"} onClick={() => setDrawing((d) => !d)}>
                {drawing ? "Drawing: drag on the page (Esc to cancel)" : "Draw region"}
              </Button>
              <Button onClick={addCentredBox}>Add box at page centre</Button>
            </div>
          ) : null}
          <ul aria-label="Level legend" className="mb-2 flex flex-wrap gap-3 text-xs text-slate-700">
            {LEVELS.map((l) => (
              <li key={l} className="flex items-center gap-1">
                <svg width="18" height="8" aria-hidden="true">
                  <line x1="0" y1="4" x2="18" y2="4" stroke={LEVEL_STYLE[l].color} strokeWidth={LEVEL_STYLE[l].width + 0.5} />
                </svg>
                {l}
              </li>
            ))}
            <li className="flex items-center gap-1">
              <svg width="18" height="8" aria-hidden="true">
                <line x1="0" y1="4" x2="18" y2="4" stroke="#334155" strokeWidth={1.5} strokeDasharray="4 3" />
              </svg>
              ignored (dashed)
            </li>
          </ul>
          {image.state === "loading" ? (
            <Loading label="Loading page image…" />
          ) : (
            <AnnotationCanvas
              content={shown}
              imageUrl={image.url}
              imageAlt={`Page ${view.page_index + 1} being annotated`}
              visible={visible}
              selectedId={selectedId}
              highlightIds={highlightIds}
              onSelect={selectRegion}
              readOnly={readOnly}
              drawLevel={drawing && !readOnly ? newLevel : null}
              onDrawn={addRegion}
              onMoveVertex={moveVertex}
            />
          )}
        </Card>

        <div className="space-y-4">
          {/* ------------------------------------------------------------ selected region */}
          <Card title={selected ? `Region ${selected.id} (${selected.level})` : "Region"}>
            {!selected ? (
              <p className="text-sm text-slate-700">Select a region on the page or in the list below.</p>
            ) : (
              <div className="space-y-3 text-sm">
                <div>
                  <label htmlFor={ids.text} className="block font-medium">
                    Region text
                  </label>
                  <textarea
                    id={ids.text}
                    value={selected.text ?? ""}
                    maxLength={MAX_TEXT}
                    readOnly={readOnly}
                    rows={3}
                    onChange={(e) => patchSelected({ text: e.target.value === "" ? null : e.target.value })}
                    className="mt-1 w-full rounded border border-slate-300 px-2 py-1"
                  />
                  <p className="text-xs text-slate-600">Saved as Unicode NFC by the server. Empty means “no transcription”.</p>
                  {selected.text && (selected.text !== selected.text.trim() || selected.text.includes("  ")) ? (
                    <p className="text-xs font-medium text-amber-900">
                      Leading/trailing or double spaces: saving works, but a dataset export will fail validation on this label.
                    </p>
                  ) : null}
                </div>
                <div className="grid grid-cols-2 gap-2">
                  <div>
                    <label htmlFor={ids.lang} className="block font-medium">
                      Language
                    </label>
                    <select
                      id={ids.lang}
                      value={selected.language ?? ""}
                      disabled={readOnly}
                      onChange={(e) => patchSelected({ language: e.target.value || null })}
                      className="mt-1 w-full rounded border border-slate-300 px-2 py-1"
                    >
                      <option value="">(none)</option>
                      {LANGUAGES.map((l) => (
                        <option key={l} value={l}>
                          {l}
                        </option>
                      ))}
                    </select>
                  </div>
                  <div>
                    <label htmlFor={ids.cat} className="block font-medium">
                      Category
                    </label>
                    <select
                      id={ids.cat}
                      value={selected.category ?? ""}
                      disabled={readOnly}
                      onChange={(e) => patchSelected({ category: e.target.value || null })}
                      className="mt-1 w-full rounded border border-slate-300 px-2 py-1"
                    >
                      <option value="">(none)</option>
                      {CATEGORIES.map((c) => (
                        <option key={c} value={c}>
                          {c}
                        </option>
                      ))}
                    </select>
                  </div>
                  <div>
                    <label htmlFor={ids.order} className="block font-medium">
                      Reading order
                    </label>
                    <input
                      id={ids.order}
                      type="number"
                      min={0}
                      max={1000000}
                      step={1}
                      value={selected.order ?? ""}
                      readOnly={readOnly}
                      onChange={(e) => {
                        const raw = e.target.value;
                        const n = Number(raw);
                        if (raw === "") patchSelected({ order: null });
                        else if (Number.isInteger(n) && n >= 0 && n <= 1_000_000) patchSelected({ order: n });
                      }}
                      className="mt-1 w-full rounded border border-slate-300 px-2 py-1"
                    />
                  </div>
                  <div className="flex items-end gap-2 pb-1">
                    <input
                      id={ids.ignore}
                      type="checkbox"
                      checked={selected.ignore}
                      disabled={readOnly}
                      onChange={(e) => patchSelected({ ignore: e.target.checked })}
                    />
                    <label htmlFor={ids.ignore}>Ignore (illegible / do not care)</label>
                  </div>
                </div>
                <details>
                  <summary className="cursor-pointer font-medium">Vertices ({selected.polygon.length}) — page pixels</summary>
                  <p className="mt-1 text-xs text-slate-600">Drag the round handles on the page, or type coordinates (clamped to the page).</p>
                  <ol className="mt-1 max-h-48 space-y-1 overflow-auto">
                    {selected.polygon.map(([x, y], i) => (
                      <li key={i} className="flex items-center gap-2 text-xs">
                        <span className="w-6 text-slate-600">{i + 1}</span>
                        <input
                          aria-label={`Vertex ${i + 1} x`}
                          type="number"
                          value={x}
                          step="any"
                          readOnly={readOnly}
                          onChange={(e) => setVertexAxis(i, 0, e.target.value)}
                          className="w-24 rounded border border-slate-300 px-1 py-0.5"
                        />
                        <input
                          aria-label={`Vertex ${i + 1} y`}
                          type="number"
                          value={y}
                          step="any"
                          readOnly={readOnly}
                          onChange={(e) => setVertexAxis(i, 1, e.target.value)}
                          className="w-24 rounded border border-slate-300 px-1 py-0.5"
                        />
                      </li>
                    ))}
                  </ol>
                </details>
                <p className="text-xs text-slate-600">
                  group: {selected.group ?? "—"}
                  {tableOf.has(selected.id) ? ` · part of table ${tableOf.get(selected.id)}` : ""}
                </p>
                {!readOnly && selected.level === "block" && !tableIds.has(selected.id) ? (
                  <fieldset className="rounded border border-slate-200 p-2">
                    <legend className="px-1 text-xs font-medium">Make this block a table</legend>
                    <div className="flex flex-wrap items-end gap-2">
                      <div>
                        <label htmlFor={ids.rows} className="block text-xs">
                          Table rows
                        </label>
                        <input id={ids.rows} type="number" min={1} max={MAX_GRID_SIDE} step={1} value={newRows} onChange={(e) => setNewRows(e.target.value)} className="mt-1 w-20 rounded border border-slate-300 px-1 py-0.5" />
                      </div>
                      <div>
                        <label htmlFor={ids.cols} className="block text-xs">
                          Table columns
                        </label>
                        <input id={ids.cols} type="number" min={1} max={MAX_GRID_SIDE} step={1} value={newCols} onChange={(e) => setNewCols(e.target.value)} className="mt-1 w-20 rounded border border-slate-300 px-1 py-0.5" />
                      </div>
                      <Button onClick={createTableFromSelected}>Create table from this region</Button>
                    </div>
                    <p className="mt-1 text-xs text-slate-600">Cells divide the region’s bounding box evenly; the region’s category becomes “table”.</p>
                    {tableError ? (
                      <p role="alert" className="mt-1 text-xs font-medium text-red-900">
                        {tableError}
                      </p>
                    ) : null}
                  </fieldset>
                ) : null}
                {!readOnly ? (
                  <div>
                    <Button variant="danger" onClick={deleteSelected} disabled={tableIds.has(selected.id)}>
                      Delete region
                    </Button>
                    {tableIds.has(selected.id) ? (
                      <p className="mt-1 text-xs text-slate-700">
                        This region is referenced by table {tableOf.get(selected.id)}. Use the table tools below (delete a row or column, merge, or delete the table)
                        instead.
                      </p>
                    ) : null}
                  </div>
                ) : null}
              </div>
            )}
          </Card>

          {/* ------------------------------------------------------------ save */}
          {!readOnly ? (
            <Card title="Save">
              <label htmlFor={ids.comment} className="block text-sm font-medium">
                Revision comment (optional)
              </label>
              <input
                id={ids.comment}
                value={saveComment}
                maxLength={2000}
                onChange={(e) => setSaveComment(e.target.value)}
                className="mt-1 w-full rounded border border-slate-300 px-2 py-1 text-sm"
              />
              {problems.length > 0 ? (
                <div id={ids.problems} className="mt-2 rounded border border-red-300 bg-red-50 p-2 text-sm text-red-900">
                  <p className="font-semibold">Fix these problems before saving (the server would reject them):</p>
                  <ul aria-label="Problems that block saving" className="mt-1 list-disc pl-5 text-xs">
                    {problems.slice(0, MAX_PROBLEMS_SHOWN).map((p, i) => (
                      <li key={i}>{p}</li>
                    ))}
                  </ul>
                  {problems.length > MAX_PROBLEMS_SHOWN ? <p className="mt-1 text-xs">…and {problems.length - MAX_PROBLEMS_SHOWN} more.</p> : null}
                </div>
              ) : null}
              <Button
                className="mt-2"
                variant="primary"
                onClick={() => void save()}
                disabled={!dirty || busy !== null || problems.length > 0}
                aria-describedby={problems.length > 0 ? ids.problems : undefined}
              >
                {busy === "save" ? "Saving…" : "Save revision"}
              </Button>
              {view.status !== "draft" ? <p className="mt-1 text-xs text-slate-700">Saving an edit returns the annotation to draft (it must be submitted and reviewed again).</p> : null}
            </Card>
          ) : null}

          {/* ------------------------------------------------------------ region list */}
          <Card title="Regions">
            <div className="mb-2 flex flex-wrap gap-2">
              <div>
                <label htmlFor={ids.level} className="block text-xs font-medium">
                  Level
                </label>
                <select id={ids.level} value={levelFilter} onChange={(e) => setLevelFilter(e.target.value as RegionLevel | "")} className="mt-1 rounded border border-slate-300 px-2 py-1 text-sm">
                  <option value="">all</option>
                  {LEVELS.map((l) => (
                    <option key={l} value={l}>
                      {l}
                    </option>
                  ))}
                </select>
              </div>
              <div className="flex-1">
                <label htmlFor={ids.search} className="block text-xs font-medium">
                  Search text or id
                </label>
                <input id={ids.search} type="search" value={search} onChange={(e) => setSearch(e.target.value)} className="mt-1 w-full rounded border border-slate-300 px-2 py-1 text-sm" />
              </div>
            </div>
            <p className="text-xs text-slate-600">
              {visible.length} of {shown.regions.length} regions shown{visible.length > MAX_LISTED ? ` (list limited to the first ${MAX_LISTED}; refine the filter)` : ""}.
            </p>
            <ul aria-label="Region list" className="mt-1 max-h-80 space-y-0.5 overflow-auto pr-1">
              {visible.slice(0, MAX_LISTED).map((r) => (
                <li key={r.id}>
                  <button
                    type="button"
                    aria-pressed={r.id === selectedId}
                    onClick={() => selectRegion(r.id)}
                    className={`flex w-full items-center gap-2 rounded px-2 py-1 text-left text-sm focus:outline-none focus-visible:ring-2 focus-visible:ring-blue-700 ${
                      r.id === selectedId ? "bg-amber-100" : "hover:bg-slate-50"
                    }`}
                  >
                    <span className="w-10 shrink-0 text-xs font-semibold" style={{ color: LEVEL_STYLE[r.level].color }}>
                      {r.level}
                    </span>
                    <span className="w-16 shrink-0 truncate font-mono text-xs text-slate-600">{r.id}</span>
                    <span className="truncate">{r.text ?? <em className="text-slate-500">no text</em>}</span>
                    {r.ignore ? <span className="ml-auto shrink-0 text-xs text-slate-600">ignored</span> : null}
                  </button>
                </li>
              ))}
            </ul>
          </Card>
        </div>
      </div>

      {/* ------------------------------------------------------------ tables */}
      <div className="mt-4">
        <Card title={`Tables (${shown.tables.length})`}>
          <p className="mb-2 text-xs text-slate-700">
            {readOnly
              ? "Table structure (rows, columns and spans). Selecting a cell selects its region."
              : "Select cells to edit the structure: insert or delete rows and columns, merge a rectangular selection, split a spanning cell or delete the table. Selecting a cell selects its region (edit its text above); selected cells are outlined on the page. To add a table, select a block region and use “Create table from this region”."}
          </p>
          {shown.tables.length === 0 ? <p className="text-sm text-slate-600">No tables on this page.</p> : null}
          <div className="space-y-6">
            {shown.tables.map((t) => (
              <TableStructureEditor
                key={t.id}
                table={t}
                content={shown}
                readOnly={readOnly}
                selection={tableSel}
                selectedRegionId={selectedId}
                onSelect={(sel, rid) => {
                  setTableSel(sel);
                  setSelectedId(rid);
                }}
                onApply={applyTableEdit}
              />
            ))}
          </div>
        </Card>
      </div>

      {/* ------------------------------------------------------------ history */}
      <div className="mt-4">
        <Card title="History" actions={<Button onClick={revisions.reload}>Refresh</Button>}>
          <ErrorNotice error={revisions.error} />
          {revisions.loading && !revisions.data ? <Loading /> : null}
          <ol aria-label="Revisions" className="divide-y divide-slate-200 text-sm">
            {(revisions.data ?? []).map((r) => (
              <li key={r.revision} className="flex flex-wrap items-center gap-x-4 gap-y-1 py-2">
                <span className="font-semibold">Revision {r.revision}</span>
                {r.revision === view.current_revision ? <StatusBadge status="current" label="current" /> : null}
                <span>{who(r.author_id, r.author_kind, me)}</span>
                <span className="text-slate-600">{formatTime(r.created_at)}</span>
                <span className="text-slate-700">{describeChanges(r.changes)}</span>
                <span className="text-xs text-slate-600">{formatBytes(r.bytes)}</span>
                {r.comment ? <span className="w-full text-slate-800">“{r.comment}”</span> : null}
                <span className="ml-auto">
                  <Button
                    variant="ghost"
                    onClick={() => void viewRevision(r.revision)}
                    aria-label={r.revision === view.current_revision ? `View current revision ${r.revision}` : `View revision ${r.revision}`}
                    disabled={busy !== null || (oldView?.revision ?? view.current_revision) === r.revision}
                  >
                    View
                  </Button>
                </span>
              </li>
            ))}
          </ol>
        </Card>
      </div>

      <UnsavedChangesGuard when={dirty} />
      <ConfirmDialog
        open={revertTarget !== null}
        title={`Revert to revision ${revertTarget ?? ""}?`}
        confirmLabel="Revert"
        busy={busy === "revert"}
        onConfirm={() => void confirmRevert()}
        onCancel={() => setRevertTarget(null)}
      >
        <p>
          Revision {revertTarget} is restored as a new revision {view.current_revision + 1}; history is kept. The annotation returns to draft.
          {dirty ? " Your unsaved edits will be discarded." : ""}
        </p>
      </ConfirmDialog>
      <ConfirmDialog
        open={reloadConfirm}
        title="Reload the latest version?"
        confirmLabel="Discard my edits and reload"
        onConfirm={() => {
          setReloadConfirm(false);
          setConflict(null);
          setLoadTick((t) => t + 1);
          revisions.reload();
        }}
        onCancel={() => setReloadConfirm(false)}
      >
        <p>Your unsaved edits on this page will be lost.</p>
      </ConfirmDialog>
    </>
  );
}
