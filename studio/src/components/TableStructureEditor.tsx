import { useEffect, useMemo, useRef, useState, type KeyboardEvent as ReactKeyboardEvent, type MouseEvent as ReactMouseEvent } from "react";
import type { AnnCell, AnnotationContent, AnnTable } from "../api/types";
import { tableGrid } from "../lib/annotation";
import {
  TableEditError,
  cellAt,
  cellsInRect,
  deleteTable,
  expandRect,
  insertLine,
  mergeCells,
  normalizeRect,
  removeLines,
  splitCell,
  type Axis,
  type CellRect,
  type Slot,
} from "../lib/tableEdit";
import { Button, ConfirmDialog } from "./ui";

export interface TableSelection {
  tableId: string;
  /** Where a range selection started (shift-click / shift+arrow extend from here). */
  anchor: Slot;
  focus: Slot;
}

/** The selected rectangle (grown so no spanning cell crosses it) and its cells. */
export function selectionCells(table: AnnTable, sel: TableSelection | null): { rect: CellRect | null; cells: AnnCell[] } {
  if (!sel || sel.tableId !== table.id) return { rect: null, cells: [] };
  const rect = expandRect(table, normalizeRect(sel.anchor, sel.focus));
  return { rect, cells: cellsInRect(table, rect) };
}

export interface TableStructureEditorProps {
  table: AnnTable;
  content: AnnotationContent;
  readOnly: boolean;
  selection: TableSelection | null;
  /** The region selected elsewhere in the editor (highlighted when it is one of this table's cells). */
  selectedRegionId: string | null;
  onSelect: (sel: TableSelection | null, regionId: string | null) => void;
  onApply: (next: AnnotationContent, sel: TableSelection | null, notice: string) => void;
}

const single = (tableId: string, s: Slot): TableSelection => ({ tableId, anchor: s, focus: s });
const clampSlot = (t: AnnTable, s: Slot): Slot => ({ row: Math.max(0, Math.min(t.n_rows - 1, s.row)), col: Math.max(0, Math.min(t.n_cols - 1, s.col)) });

/**
 * Editable structure of one table: an ARIA grid (click / shift-click to select a range; arrow keys move, Shift+arrow
 * extends, Space or Enter selects) and a toolbar for rows, columns, merge, split and delete.
 */
export function TableStructureEditor({ table, content, readOnly, selection, selectedRegionId, onSelect, onApply }: TableStructureEditorProps) {
  const byId = useMemo(() => new Map(content.regions.map((r) => [r.id, r])), [content.regions]);
  const rows = tableGrid(table);
  const sel = selection && selection.tableId === table.id ? selection : null;
  const { rect, cells: selCells } = selectionCells(table, sel);
  const selectedIds = new Set(selCells.map((c) => c.region_id));

  const [focusSlot, setFocusSlot] = useState<Slot>({ row: 0, col: 0 });
  const [error, setError] = useState("");
  const [confirmDelete, setConfirmDelete] = useState(false);
  const cellRefs = useRef(new Map<string, HTMLTableCellElement>());
  const pendingFocus = useRef(false);

  const focus = clampSlot(table, sel ? sel.focus : focusSlot);
  const focusCell = cellAt(table, focus.row, focus.col);

  useEffect(() => {
    if (!pendingFocus.current) return;
    pendingFocus.current = false;
    if (focusCell) cellRefs.current.get(`${focusCell.row}-${focusCell.col}`)?.focus();
  });

  function choose(c: AnnCell, extend: boolean) {
    const s: Slot = { row: c.row, col: c.col };
    setFocusSlot(s);
    setError("");
    onSelect(extend && sel ? { tableId: table.id, anchor: sel.anchor, focus: s } : single(table.id, s), c.region_id);
  }

  function onCellClick(e: ReactMouseEvent, c: AnnCell) {
    choose(c, e.shiftKey);
  }

  function onKeyDown(e: ReactKeyboardEvent) {
    const cur = focusCell;
    if (!cur) return;
    let next: Slot | null = null;
    if (e.key === "ArrowRight") next = { row: focus.row, col: cur.col + cur.col_span };
    else if (e.key === "ArrowLeft") next = { row: focus.row, col: cur.col - 1 };
    else if (e.key === "ArrowDown") next = { row: cur.row + cur.row_span, col: focus.col };
    else if (e.key === "ArrowUp") next = { row: cur.row - 1, col: focus.col };
    else if (e.key === " " || e.key === "Enter") {
      e.preventDefault();
      choose(cur, e.shiftKey);
      return;
    } else return;
    e.preventDefault();
    if (next.row < 0 || next.col < 0 || next.row >= table.n_rows || next.col >= table.n_cols) return;
    const target = cellAt(table, next.row, next.col);
    if (!target) return;
    pendingFocus.current = true;
    setFocusSlot(next);
    if (e.shiftKey) onSelect({ tableId: table.id, anchor: sel ? sel.anchor : focus, focus: next }, target.region_id);
    else if (sel) onSelect({ tableId: table.id, anchor: next, focus: next }, target.region_id);
  }

  function apply(fn: () => { next: AnnotationContent; sel: TableSelection | null; notice: string }) {
    try {
      const r = fn();
      setError("");
      if (r.sel) setFocusSlot(r.sel.focus);
      onApply(r.next, r.sel, r.notice);
    } catch (e) {
      if (e instanceof TableEditError) setError(e.message);
      else throw e;
    }
  }

  function insert(axis: Axis, where: "before" | "after") {
    if (!rect) return;
    const ref = axis === "row" ? (where === "before" ? rect.r0 : rect.r1) : where === "before" ? rect.c0 : rect.c1;
    apply(() => {
      const next = insertLine(content, table.id, axis, ref, where);
      const at = where === "before" ? ref : ref + 1;
      const s: Slot = axis === "row" ? { row: at, col: rect.c0 } : { row: rect.r0, col: at };
      const what = axis === "row" ? `row ${where === "before" ? "above" : "below"} row ${ref + 1}` : `column ${where === "before" ? "left of" : "right of"} column ${ref + 1}`;
      return { next, sel: single(table.id, s), notice: `Inserted a ${what} in table ${table.id}. New cells are empty regions; adjust their polygons if needed.` };
    });
  }

  function remove(axis: Axis) {
    if (!rect) return;
    const [first, last] = axis === "row" ? [rect.r0, rect.r1] : [rect.c0, rect.c1];
    apply(() => {
      const next = removeLines(content, table.id, axis, first, last);
      const t = next.tables.find((x) => x.id === table.id)!;
      const s = clampSlot(t, { row: rect.r0, col: rect.c0 });
      const n = last - first + 1;
      const what = axis === "row" ? (n === 1 ? `row ${first + 1}` : `rows ${first + 1}–${last + 1}`) : n === 1 ? `column ${first + 1}` : `columns ${first + 1}–${last + 1}`;
      return { next, sel: single(table.id, s), notice: `Deleted ${what} of table ${table.id}.` };
    });
  }

  function merge() {
    if (!rect) return;
    apply(() => ({
      next: mergeCells(content, table.id, rect),
      sel: single(table.id, { row: rect.r0, col: rect.c0 }),
      notice: `Merged ${selCells.length} cells of table ${table.id} into one cell spanning ${rect.r1 - rect.r0 + 1}×${rect.c1 - rect.c0 + 1}.`,
    }));
  }

  function split() {
    const c = selCells[0];
    if (!c) return;
    apply(() => ({
      next: splitCell(content, table.id, c.row, c.col),
      sel: single(table.id, { row: c.row, col: c.col }),
      notice: `Split the cell at row ${c.row + 1}, column ${c.col + 1} of table ${table.id} into ${c.row_span * c.col_span} cells.`,
    }));
  }

  const nSelRows = rect ? rect.r1 - rect.r0 + 1 : 0;
  const nSelCols = rect ? rect.c1 - rect.c0 + 1 : 0;
  const splittable = selCells.length === 1 && (selCells[0]!.row_span > 1 || selCells[0]!.col_span > 1);
  const selDesc = rect
    ? `Selected: rows ${rect.r0 + 1}–${rect.r1 + 1}, columns ${rect.c0 + 1}–${rect.c1 + 1} (${selCells.length} cell${selCells.length === 1 ? "" : "s"})`
    : "No cells selected";

  return (
    <div className="space-y-2">
      {!readOnly ? (
        <div role="toolbar" aria-label={`Table ${table.id} structure tools`} className="flex flex-wrap gap-1">
          <Button onClick={() => insert("row", "before")} disabled={!rect}>
            Insert row above
          </Button>
          <Button onClick={() => insert("row", "after")} disabled={!rect}>
            Insert row below
          </Button>
          <Button onClick={() => remove("row")} disabled={!rect || nSelRows >= table.n_rows}>
            Delete selected rows
          </Button>
          <Button onClick={() => insert("col", "before")} disabled={!rect}>
            Insert column left
          </Button>
          <Button onClick={() => insert("col", "after")} disabled={!rect}>
            Insert column right
          </Button>
          <Button onClick={() => remove("col")} disabled={!rect || nSelCols >= table.n_cols}>
            Delete selected columns
          </Button>
          <Button onClick={merge} disabled={selCells.length < 2}>
            Merge cells
          </Button>
          <Button onClick={split} disabled={!splittable}>
            Split cell
          </Button>
          <Button variant="danger" onClick={() => setConfirmDelete(true)}>
            Delete table
          </Button>
        </div>
      ) : null}
      <p className="text-xs text-slate-700" aria-live="polite">
        {selDesc}
        {!readOnly && rect && (nSelRows >= table.n_rows || nSelCols >= table.n_cols) ? ". A table keeps at least one row and one column; use Delete table to remove it." : ""}
      </p>
      {error ? (
        <p role="alert" className="rounded border border-red-300 bg-red-50 p-2 text-sm text-red-900">
          {error}
        </p>
      ) : null}
      <div className="overflow-x-auto">
        <table role="grid" aria-multiselectable="true" aria-label={`Table ${table.id}`} className="border-collapse text-sm" onKeyDown={onKeyDown}>
          <caption className="mb-1 text-left text-xs font-medium text-slate-700">
            Table {table.id}: {table.n_rows} × {table.n_cols}
            {table.region_id ? ` (block ${table.region_id})` : ""}. Click or press Space to select a cell; Shift extends the selection; arrow keys move.
          </caption>
          <tbody>
            {rows.map((cells, ri) => (
              <tr key={ri}>
                {cells.map((c) => {
                  const cell = table.cells.find((x) => x.row === c.row && x.col === c.col)!;
                  const reg = byId.get(c.regionId);
                  const spans = c.rowSpan > 1 || c.colSpan > 1 ? ` (spans ${c.rowSpan}×${c.colSpan})` : "";
                  const isSel = selectedIds.has(c.regionId);
                  const isFocus = focusCell?.row === c.row && focusCell?.col === c.col;
                  return (
                    <td
                      key={`${c.row}-${c.col}`}
                      ref={(el) => {
                        if (el) cellRefs.current.set(`${c.row}-${c.col}`, el);
                        else cellRefs.current.delete(`${c.row}-${c.col}`);
                      }}
                      role="gridcell"
                      rowSpan={c.rowSpan}
                      colSpan={c.colSpan}
                      tabIndex={isFocus ? 0 : -1}
                      aria-selected={isSel}
                      aria-label={`Cell row ${c.row + 1}, column ${c.col + 1}${spans}: ${reg?.text ?? "no text"}`}
                      data-region-id={c.regionId}
                      onClick={(e) => onCellClick(e, cell)}
                      className={`min-w-[3rem] cursor-pointer border border-slate-300 px-2 py-1 align-top focus:outline-none focus-visible:ring-2 focus-visible:ring-blue-700 ${
                        isSel ? "bg-orange-100 outline outline-2 -outline-offset-2 outline-orange-600" : c.regionId === selectedRegionId ? "bg-amber-100" : ""
                      }`}
                    >
                      {reg?.text ?? <em className="text-slate-500">—</em>}
                      {spans ? <span className="ml-1 text-[10px] text-slate-500">{spans}</span> : null}
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <ConfirmDialog
        open={confirmDelete}
        title={`Delete table ${table.id}?`}
        confirmLabel="Delete table"
        onConfirm={() => {
          setConfirmDelete(false);
          apply(() => ({
            next: deleteTable(content, table.id),
            sel: null,
            notice: `Deleted table ${table.id} and its ${table.cells.length} cell regions (not saved yet). The table's block region is kept.`,
          }));
        }}
        onCancel={() => setConfirmDelete(false)}
      >
        <p>The table structure and its {table.cells.length} cell regions (with their text) are removed from this draft. Nothing is saved until you save a revision.</p>
      </ConfirmDialog>
    </div>
  );
}
