// Pure table-structure edits for the annotation editor (T-050) and a client-side mirror of the server's
// content rules (strataocr/api/annotations.py). Every operation returns new content and never mutates its input;
// impossible operations throw TableEditError with a user-facing message. The server stays the authority.
import type { AnnCell, AnnotationContent, AnnRegion, AnnTable, Point } from "../api/types";
import { ID_RE, rectPolygon, round2 } from "./annotation";

export const TABLE_ID_RE = /^t\d{1,4}$/;
export const MAX_TABLES = 50;
export const MAX_CELLS = 20_000;
export const MAX_REGIONS = 20_000;
export const MAX_POLYGON_POINTS = 64;
export const MAX_GRID_SIDE = 1000;
export const MAX_GRID_SLOTS = 200_000;

export class TableEditError extends Error {}

export type Axis = "row" | "col";
export interface Slot {
  row: number;
  col: number;
}
/** Inclusive rectangle of grid slots. */
export interface CellRect {
  r0: number;
  c0: number;
  r1: number;
  c1: number;
}
type Box = [number, number, number, number]; // x0, y0, x1, y1

// ------------------------------------------------------------------ small helpers
export function findTable(content: AnnotationContent, tableId: string): AnnTable {
  const t = content.tables.find((x) => x.id === tableId);
  if (!t) throw new TableEditError(`Table ${tableId} does not exist.`);
  return t;
}

/** The cell covering grid slot (row, col), if any. */
export function cellAt(table: AnnTable, row: number, col: number): AnnCell | undefined {
  return table.cells.find((c) => row >= c.row && row < c.row + c.row_span && col >= c.col && col < c.col + c.col_span);
}

export function normalizeRect(a: Slot, b: Slot): CellRect {
  return { r0: Math.min(a.row, b.row), c0: Math.min(a.col, b.col), r1: Math.max(a.row, b.row), c1: Math.max(a.col, b.col) };
}

function intersects(c: AnnCell, r: CellRect): boolean {
  return c.row <= r.r1 && c.row + c.row_span - 1 >= r.r0 && c.col <= r.c1 && c.col + c.col_span - 1 >= r.c0;
}

/** Grow a rectangle until no spanning cell crosses its border (the smallest mergeable rectangle containing it). */
export function expandRect(table: AnnTable, rect: CellRect): CellRect {
  let r = { ...rect };
  for (;;) {
    let next = { ...r };
    for (const c of table.cells) {
      if (!intersects(c, next)) continue;
      next = {
        r0: Math.min(next.r0, c.row),
        c0: Math.min(next.c0, c.col),
        r1: Math.max(next.r1, c.row + c.row_span - 1),
        c1: Math.max(next.c1, c.col + c.col_span - 1),
      };
    }
    if (next.r0 === r.r0 && next.c0 === r.c0 && next.r1 === r.r1 && next.c1 === r.c1) return r;
    r = next;
  }
}

/** Cells intersecting the rectangle, in row-major order of their top-left slot. */
export function cellsInRect(table: AnnTable, rect: CellRect): AnnCell[] {
  return table.cells.filter((c) => intersects(c, rect)).sort((a, b) => a.row - b.row || a.col - b.col);
}

export function polygonBox(poly: Point[]): Box {
  const xs = poly.map((p) => p[0]);
  const ys = poly.map((p) => p[1]);
  return [Math.min(...xs), Math.min(...ys), Math.max(...xs), Math.max(...ys)];
}

function unionBox(boxes: Box[]): Box {
  return [Math.min(...boxes.map((b) => b[0])), Math.min(...boxes.map((b) => b[1])), Math.max(...boxes.map((b) => b[2])), Math.max(...boxes.map((b) => b[3]))];
}

function boxPolygon(b: Box, content: AnnotationContent): Point[] {
  return rectPolygon([b[0], b[1]], [b[2], b[3]], content.width, content.height);
}

/** Even subdivision of a box: sub-box (i, j) of an n x m grid. */
function subBox(b: Box, n: number, m: number, i: number, j: number): Box {
  const h = (b[3] - b[1]) / n;
  const w = (b[2] - b[0]) / m;
  return [b[0] + j * w, b[1] + i * h, b[0] + (j + 1) * w, b[1] + (i + 1) * h];
}

/** Generates `new-<n>` ids that collide with nothing already present (or generated). */
export function idAllocator(regions: AnnRegion[]): () => string {
  const used = new Set(regions.map((r) => r.id));
  let k = 1;
  return () => {
    while (used.has(`new-${k}`)) k++;
    const id = `new-${k}`;
    used.add(id);
    return id;
  };
}

function cellRegion(id: string, tableId: string, polygon: Point[]): AnnRegion {
  if (roundedArea(polygon) < 1) {
    throw new TableEditError("The cell area is too small to divide further (under 1 square pixel); enlarge the cell or table region first.");
  }
  return { id, level: "block", polygon, text: null, language: null, category: "table_cell", group: tableId, order: null, ignore: false };
}

/** Shoelace area after the server's 0.01 px rounding. */
function roundedArea(poly: Point[]): number {
  const pts = poly.map(([x, y]) => [round2(x), round2(y)] as const);
  let a = 0;
  for (let i = 0; i < pts.length; i++) {
    const [x0, y0] = pts[i]!;
    const [x1, y1] = pts[(i + 1) % pts.length]!;
    a += x0 * y1 - x1 * y0;
  }
  return 0.5 * Math.abs(a);
}

function regionMap(content: AnnotationContent): Map<string, AnnRegion> {
  return new Map(content.regions.map((r) => [r.id, r]));
}

/** Page-pixel box of grid slot (row, col): the covering cell's region box divided evenly by its spans; falls back
 *  to an even division of the table's block region, then of the page. */
export function slotBox(content: AnnotationContent, table: AnnTable, row: number, col: number): Box {
  const byId = regionMap(content);
  const c = cellAt(table, row, col);
  const reg = c ? byId.get(c.region_id) : undefined;
  if (c && reg) return subBox(polygonBox(reg.polygon), c.row_span, c.col_span, row - c.row, col - c.col);
  const treg = table.region_id ? byId.get(table.region_id) : undefined;
  const outer: Box = treg ? polygonBox(treg.polygon) : [0, 0, content.width, content.height];
  return subBox(outer, table.n_rows, table.n_cols, row, col);
}

function withTable(content: AnnotationContent, table: AnnTable): AnnotationContent {
  return { ...content, tables: content.tables.map((t) => (t.id === table.id ? table : t)) };
}

/** Remove the given regions unless something in `content.tables` still references them. */
function dropUnreferenced(content: AnnotationContent, ids: Iterable<string>): AnnotationContent {
  const referenced = new Set<string>();
  for (const t of content.tables) {
    if (t.region_id) referenced.add(t.region_id);
    for (const c of t.cells) referenced.add(c.region_id);
  }
  const gone = new Set([...ids].filter((id) => !referenced.has(id)));
  if (gone.size === 0) return content;
  return { ...content, regions: content.regions.filter((r) => !gone.has(r.id)) };
}

function checkRegionBudget(content: AnnotationContent, extra: number) {
  if (content.regions.length + extra > MAX_REGIONS) {
    throw new TableEditError(`This would exceed the limit of ${MAX_REGIONS} regions per page.`);
  }
}

const start = (c: AnnCell, axis: Axis) => (axis === "row" ? c.row : c.col);
const span = (c: AnnCell, axis: Axis) => (axis === "row" ? c.row_span : c.col_span);
const lineCount = (t: AnnTable, axis: Axis) => (axis === "row" ? t.n_rows : t.n_cols);
function setAlong(c: AnnCell, axis: Axis, s: number, n: number): AnnCell {
  return axis === "row" ? { ...c, row: s, row_span: n } : { ...c, col: s, col_span: n };
}
const axisName = (axis: Axis) => (axis === "row" ? "row" : "column");

// ------------------------------------------------------------------ rows / columns
/**
 * Insert a row or column next to line `ref` (`where` = "before" | "after"). Cells crossing the insertion line grow
 * by one; every other slot of the new line gets a new 1x1 cell whose polygon is the near half of the reference
 * slot (existing polygons are not moved; adjust them afterwards).
 */
export function insertLine(content: AnnotationContent, tableId: string, axis: Axis, ref: number, where: "before" | "after"): AnnotationContent {
  const t = findTable(content, tableId);
  const n = lineCount(t, axis);
  if (!Number.isInteger(ref) || ref < 0 || ref >= n) throw new TableEditError(`Table ${tableId} has no ${axisName(axis)} ${ref + 1}.`);
  if (n + 1 > MAX_GRID_SIDE) throw new TableEditError(`A table has at most ${MAX_GRID_SIDE} ${axisName(axis)}s.`);
  const other = axis === "row" ? t.n_cols : t.n_rows;
  if ((n + 1) * other > MAX_GRID_SLOTS) throw new TableEditError("The table grid would be too large.");
  const at = where === "before" ? ref : ref + 1;

  const covered = new Set<number>(); // other-axis indices of the new line covered by a growing cell
  const cells = t.cells.map((c) => {
    const s = start(c, axis);
    const sp = span(c, axis);
    if (s >= at) return setAlong(c, axis, s + 1, sp);
    if (s < at && at < s + sp) {
      const o0 = axis === "row" ? c.col : c.row;
      const on = axis === "row" ? c.col_span : c.row_span;
      for (let k = o0; k < o0 + on; k++) covered.add(k);
      return setAlong(c, axis, s, sp + 1);
    }
    return c;
  });

  const missing = Array.from({ length: other }, (_, k) => k).filter((k) => !covered.has(k));
  checkRegionBudget(content, missing.length);
  if (t.cells.length + missing.length > MAX_CELLS) throw new TableEditError(`A table has at most ${MAX_CELLS} cells.`);
  const nextId = idAllocator(content.regions);
  const newRegions: AnnRegion[] = [];
  for (const k of missing) {
    const b = axis === "row" ? slotBox(content, t, ref, k) : slotBox(content, t, k, ref);
    const half: Box =
      axis === "row"
        ? where === "before"
          ? [b[0], b[1], b[2], (b[1] + b[3]) / 2]
          : [b[0], (b[1] + b[3]) / 2, b[2], b[3]]
        : where === "before"
          ? [b[0], b[1], (b[0] + b[2]) / 2, b[3]]
          : [(b[0] + b[2]) / 2, b[1], b[2], b[3]];
    const id = nextId();
    newRegions.push(cellRegion(id, t.id, boxPolygon(half, content)));
    cells.push(axis === "row" ? { row: at, col: k, row_span: 1, col_span: 1, region_id: id } : { row: k, col: at, row_span: 1, col_span: 1, region_id: id });
  }
  const table: AnnTable = { ...t, cells, ...(axis === "row" ? { n_rows: n + 1 } : { n_cols: n + 1 }) };
  return withTable({ ...content, regions: [...content.regions, ...newRegions] }, table);
}

/**
 * Remove row/column `idx`. Cells entirely inside it are dropped (their regions are deleted unless referenced
 * elsewhere), spanning cells crossing it shrink by one, later cells move up/left. The grid stays a valid tiling.
 */
export function removeLine(content: AnnotationContent, tableId: string, axis: Axis, idx: number): AnnotationContent {
  const t = findTable(content, tableId);
  const n = lineCount(t, axis);
  if (!Number.isInteger(idx) || idx < 0 || idx >= n) throw new TableEditError(`Table ${tableId} has no ${axisName(axis)} ${idx + 1}.`);
  if (n <= 1) throw new TableEditError(`A table needs at least one ${axisName(axis)}; delete the table instead.`);
  const dropped: string[] = [];
  const cells: AnnCell[] = [];
  for (const c of t.cells) {
    const s = start(c, axis);
    const sp = span(c, axis);
    if (s <= idx && idx < s + sp) {
      if (sp === 1) dropped.push(c.region_id);
      else cells.push(setAlong(c, axis, s, sp - 1));
    } else if (s > idx) cells.push(setAlong(c, axis, s - 1, sp));
    else cells.push(c);
  }
  const table: AnnTable = { ...t, cells, ...(axis === "row" ? { n_rows: n - 1 } : { n_cols: n - 1 }) };
  return dropUnreferenced(withTable(content, table), dropped);
}

/** Remove the lines first..last (inclusive) one at a time, from the last to the first. */
export function removeLines(content: AnnotationContent, tableId: string, axis: Axis, first: number, last: number): AnnotationContent {
  const t = findTable(content, tableId);
  if (last - first + 1 >= lineCount(t, axis)) {
    throw new TableEditError(`A table needs at least one ${axisName(axis)}; delete the table instead.`);
  }
  let c = content;
  for (let i = last; i >= first; i--) c = removeLine(c, tableId, axis, i);
  return c;
}

// ------------------------------------------------------------------ merge / split
/**
 * Merge the cells of a rectangular selection (grown to the smallest rectangle no spanning cell crosses) into one
 * spanning cell. The top-left cell keeps its region; its polygon becomes the bounding box of the merged regions and
 * its text the merged texts joined by a space (row-major). The other cells' regions are removed.
 */
export function mergeCells(content: AnnotationContent, tableId: string, rect: CellRect): AnnotationContent {
  const t = findTable(content, tableId);
  const r = expandRect(t, rect);
  if (r.r0 < 0 || r.c0 < 0 || r.r1 >= t.n_rows || r.c1 >= t.n_cols) throw new TableEditError("The selection is outside the table.");
  const cells = cellsInRect(t, r);
  if (cells.length < 2) throw new TableEditError("Select at least two cells to merge.");
  const keep = cells[0]!;
  const byId = regionMap(content);
  const regs = cells.map((c) => byId.get(c.region_id)).filter((x): x is AnnRegion => !!x);
  const kept = byId.get(keep.region_id);
  const texts = regs.map((x) => x.text).filter((x): x is string => !!x && x.trim() !== "");
  // Keep a language only when every transcribed part agrees on it (a wrong language would be rejected).
  const langs = new Set(regs.filter((x) => x.text && x.text.trim() !== "").map((x) => x.language));
  const mergedCell: AnnCell = { row: r.r0, col: r.c0, row_span: r.r1 - r.r0 + 1, col_span: r.c1 - r.c0 + 1, region_id: keep.region_id };
  const others = new Set(cells.slice(1).map((c) => c.region_id));
  const table: AnnTable = { ...t, cells: [...t.cells.filter((c) => !intersects(c, r)), mergedCell] };
  let next = withTable(content, table);
  if (kept && regs.length) {
    const patch: Partial<AnnRegion> = {
      polygon: boxPolygon(unionBox(regs.map((x) => polygonBox(x.polygon))), content),
      text: texts.length ? texts.join(" ") : null,
      language: texts.length ? (langs.size === 1 ? ([...langs][0] ?? null) : null) : kept.language,
    };
    next = { ...next, regions: next.regions.map((x) => (x.id === kept.id ? { ...x, ...patch } : x)) };
  }
  return dropUnreferenced(next, others);
}

/**
 * Split the spanning cell covering (row, col) into 1x1 cells. The top-left part keeps the original region (and its
 * text); the others get new block regions `new-<n>`. Polygons divide the cell's box evenly.
 */
export function splitCell(content: AnnotationContent, tableId: string, row: number, col: number): AnnotationContent {
  const t = findTable(content, tableId);
  const c = cellAt(t, row, col);
  if (!c) throw new TableEditError(`No cell at row ${row + 1}, column ${col + 1}.`);
  if (c.row_span === 1 && c.col_span === 1) throw new TableEditError("This cell does not span several rows or columns.");
  const n = c.row_span * c.col_span;
  checkRegionBudget(content, n - 1);
  const byId = regionMap(content);
  const reg = byId.get(c.region_id);
  const box: Box = reg ? polygonBox(reg.polygon) : unionBox([slotBox(content, t, c.row, c.col), slotBox(content, t, c.row + c.row_span - 1, c.col + c.col_span - 1)]);
  const nextId = idAllocator(content.regions);
  const newRegions: AnnRegion[] = [];
  const newCells: AnnCell[] = [];
  let keptPolygon: Point[] | null = null;
  for (let i = 0; i < c.row_span; i++) {
    for (let j = 0; j < c.col_span; j++) {
      const poly = boxPolygon(subBox(box, c.row_span, c.col_span, i, j), content);
      if (i === 0 && j === 0) {
        keptPolygon = poly;
        newCells.push({ row: c.row, col: c.col, row_span: 1, col_span: 1, region_id: c.region_id });
      } else {
        const id = nextId();
        newRegions.push(cellRegion(id, t.id, poly));
        newCells.push({ row: c.row + i, col: c.col + j, row_span: 1, col_span: 1, region_id: id });
      }
    }
  }
  const table: AnnTable = { ...t, cells: [...t.cells.filter((x) => x !== c), ...newCells] };
  const regions = content.regions.map((x) => (x.id === c.region_id && keptPolygon ? { ...x, polygon: keptPolygon } : x));
  return withTable({ ...content, regions: [...regions, ...newRegions] }, table);
}

// ------------------------------------------------------------------ tables
/** The next free table id `t<k>` (k = 0, 1, ...). */
export function nextTableId(tables: AnnTable[]): string {
  const ids = new Set(tables.map((t) => t.id));
  for (let k = 0; k <= 9999; k++) if (!ids.has(`t${k}`)) return `t${k}`;
  throw new TableEditError("No free table id.");
}

/**
 * Create a rows x cols table on a block region: the region gets category "table", every cell a new block region
 * (`table_cell`) with an evenly divided polygon inside the region's bounding box.
 */
export function createTable(content: AnnotationContent, regionId: string, rows: number, cols: number): { content: AnnotationContent; tableId: string } {
  const reg = content.regions.find((r) => r.id === regionId);
  if (!reg) throw new TableEditError(`Region ${regionId} does not exist.`);
  if (reg.level !== "block") throw new TableEditError("A table must be created on a block-level region.");
  for (const t of content.tables) {
    if (t.region_id === regionId) throw new TableEditError(`Region ${regionId} already holds table ${t.id}.`);
    if (t.cells.some((c) => c.region_id === regionId)) throw new TableEditError(`Region ${regionId} is a cell of table ${t.id}.`);
  }
  if (!Number.isInteger(rows) || !Number.isInteger(cols) || rows < 1 || cols < 1 || rows > MAX_GRID_SIDE || cols > MAX_GRID_SIDE) {
    throw new TableEditError(`Rows and columns must be whole numbers from 1 to ${MAX_GRID_SIDE}.`);
  }
  if (rows * cols > MAX_CELLS) throw new TableEditError(`A table has at most ${MAX_CELLS} cells.`);
  if (content.tables.length >= MAX_TABLES) throw new TableEditError(`A page has at most ${MAX_TABLES} tables.`);
  checkRegionBudget(content, rows * cols);
  const tableId = nextTableId(content.tables);
  const box = polygonBox(reg.polygon);
  const nextId = idAllocator(content.regions);
  const regions: AnnRegion[] = [];
  const cells: AnnCell[] = [];
  for (let i = 0; i < rows; i++) {
    for (let j = 0; j < cols; j++) {
      const id = nextId();
      regions.push(cellRegion(id, tableId, boxPolygon(subBox(box, rows, cols, i, j), content)));
      cells.push({ row: i, col: j, row_span: 1, col_span: 1, region_id: id });
    }
  }
  const table: AnnTable = { id: tableId, region_id: regionId, n_rows: rows, n_cols: cols, cells };
  return {
    tableId,
    content: {
      ...content,
      regions: [...content.regions.map((r) => (r.id === regionId ? { ...r, category: "table" } : r)), ...regions],
      tables: [...content.tables, table],
    },
  };
}

/** Delete a table and its cell regions (the table's own block region is kept). */
export function deleteTable(content: AnnotationContent, tableId: string): AnnotationContent {
  const t = findTable(content, tableId);
  const next = { ...content, tables: content.tables.filter((x) => x.id !== tableId) };
  return dropUnreferenced(next, t.cells.map((c) => c.region_id));
}

// ------------------------------------------------------------------ validation (mirror of the server rules)
const isInt = (v: unknown, lo: number, hi: number) => typeof v === "number" && Number.isInteger(v) && v >= lo && v <= hi;

function polygonProblem(r: AnnRegion, width: number, height: number): string | null {
  const poly = r.polygon;
  if (!Array.isArray(poly) || poly.length < 3) return `region ${r.id}: a polygon needs at least 3 points`;
  if (poly.length > MAX_POLYGON_POINTS) return `region ${r.id}: a polygon has at most ${MAX_POLYGON_POINTS} points`;
  if (!poly.every((p) => Array.isArray(p) && p.length === 2 && Number.isFinite(p[0]) && Number.isFinite(p[1]))) {
    return `region ${r.id}: polygon coordinates must be finite numbers`;
  }
  if (roundedArea(poly) < 1) return `region ${r.id}: polygon has (almost) zero area`;
  for (const [x, y] of poly.map(([x, y]) => [round2(x), round2(y)] as const)) {
    if (!(x >= 0 && x <= width && y >= 0 && y <= height)) return `region ${r.id}: polygon point (${x}, ${y}) is outside the page`;
  }
  return null;
}

/**
 * Problems the server would reject (422) in the content's regions and tables: ids, polygons, table ids, grid sizes,
 * exact tiling, cell regions being existing block regions used by one cell only, and table regions existing.
 * Empty when the structure is valid. Text/language rules are left to the server.
 */
export function validateTables(content: AnnotationContent): string[] {
  const out: string[] = [];
  const { width, height } = content;
  const seen = new Set<string>();
  for (const r of content.regions) {
    if (typeof r.id !== "string" || !ID_RE.test(r.id)) out.push(`region id ${JSON.stringify(r.id)} is not allowed (letters, digits, _ . - up to 64)`);
    if (seen.has(r.id)) out.push(`region id ${r.id} is used more than once (region ids must be unique)`);
    seen.add(r.id);
    if (r.group !== null && r.group !== undefined && !ID_RE.test(r.group)) out.push(`region ${r.id}: group ${JSON.stringify(r.group)} is not allowed`);
    const p = polygonProblem(r, width, height);
    if (p) out.push(p);
  }
  if (content.regions.length > MAX_REGIONS) out.push(`at most ${MAX_REGIONS} regions per page`);
  if (content.tables.length > MAX_TABLES) out.push(`at most ${MAX_TABLES} tables per page`);

  const byId = new Map(content.regions.map((r) => [r.id, r]));
  const tids = new Set<string>();
  const used = new Set<string>();
  for (const t of content.tables) {
    const name = `table ${t.id}`;
    if (typeof t.id !== "string" || !TABLE_ID_RE.test(t.id)) out.push(`table id ${JSON.stringify(t.id)} must look like t<number> (t0 … t9999)`);
    if (tids.has(t.id)) out.push(`table id ${t.id} is used more than once (table ids must be unique)`);
    tids.add(t.id);
    if (!isInt(t.n_rows, 1, MAX_GRID_SIDE) || !isInt(t.n_cols, 1, MAX_GRID_SIDE)) {
      out.push(`${name}: rows and columns must be from 1 to ${MAX_GRID_SIDE}`);
      continue;
    }
    if (t.n_rows * t.n_cols > MAX_GRID_SLOTS) {
      out.push(`${name}: table grid too large`);
      continue;
    }
    if (t.cells.length > MAX_CELLS) out.push(`${name}: at most ${MAX_CELLS} cells`);
    if (t.region_id !== null && t.region_id !== undefined) {
      if (!ID_RE.test(t.region_id)) out.push(`${name}: region id ${JSON.stringify(t.region_id)} is not allowed`);
      else if (!byId.has(t.region_id)) out.push(`${name}: region ${t.region_id} does not exist`);
    }
    // tiling
    const cover = new Set<number>();
    let tilingOk = true;
    for (const c of t.cells) {
      if (!isInt(c.row, 0, 999) || !isInt(c.col, 0, 999) || !isInt(c.row_span, 1, 1000) || !isInt(c.col_span, 1, 1000)) {
        out.push(`${name}: cell (${c.row},${c.col}) has an invalid position or span`);
        tilingOk = false;
        continue;
      }
      if (c.row + c.row_span > t.n_rows || c.col + c.col_span > t.n_cols) {
        out.push(`${name}: cell (${c.row},${c.col}) extends beyond the grid`);
        tilingOk = false;
        continue;
      }
      for (let r = c.row; r < c.row + c.row_span; r++) {
        for (let k = c.col; k < c.col + c.col_span; k++) {
          const key = r * t.n_cols + k;
          if (cover.has(key)) {
            out.push(`${name}: cells overlap at (${r},${k})`);
            tilingOk = false;
          }
          cover.add(key);
        }
      }
    }
    if (tilingOk && cover.size !== t.n_rows * t.n_cols) out.push(`${name}: cells must cover the whole ${t.n_rows}x${t.n_cols} grid`);
    // cell regions
    for (const c of t.cells) {
      const reg = typeof c.region_id === "string" && ID_RE.test(c.region_id) ? byId.get(c.region_id) : undefined;
      if (!reg || reg.level !== "block") out.push(`${name}: cell region ${JSON.stringify(c.region_id)} must be an existing block region`);
      else if (used.has(c.region_id)) out.push(`region ${c.region_id} is used by more than one cell`);
      used.add(c.region_id);
    }
  }
  return out;
}
