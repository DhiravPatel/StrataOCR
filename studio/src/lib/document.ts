// Helpers for layout blocks, tables and document fields in an OCRResult.
import type { Block, OCRResult, Point, SourceWords, Table, TableCell } from "../api/types";

export interface BlockTypeStyle {
  /** Stroke color (also used for the legend swatch). */
  color: string;
  /** SVG dash pattern; paired with color so types are not distinguished by color alone. */
  dash?: string;
}

/** Colors for known layout classes; unknown classes fall back to BLOCK_TYPE_FALLBACK. */
export const BLOCK_TYPE_STYLES: Record<string, BlockTypeStyle> = {
  title: { color: "#b4235a" },
  heading: { color: "#c2410c" },
  paragraph: { color: "#6a4ce2", dash: "8 4" },
  list: { color: "#0f766e", dash: "8 4" },
  table: { color: "#1d4ed8" },
  figure: { color: "#a16207" },
  caption: { color: "#7e22ce", dash: "2 3" },
  header: { color: "#4d7c0f", dash: "2 3" },
  page_number: { color: "#be123c", dash: "2 3" },
  form_field: { color: "#0369a1", dash: "6 2 2 2" },
  footer: { color: "#4d7c0f", dash: "6 3" },
  footnote: { color: "#6d28d9", dash: "1 3" },
  signature: { color: "#1d4ed8", dash: "4 2 1 2" },
  stamp: { color: "#c2410c", dash: "3 2" },
  text: { color: "#475569", dash: "8 4" },
};

export const BLOCK_TYPE_FALLBACK: BlockTypeStyle = { color: "#334155", dash: "4 4" };

/** Block layout class; results produced before layout support omit `type` (meaning "text"). */
export function blockType(b: Block): string {
  return b.type || "text";
}

export function blockTypeStyle(type: string): BlockTypeStyle {
  return BLOCK_TYPE_STYLES[type] ?? BLOCK_TYPE_FALLBACK;
}

export interface TableRef {
  /** Index used by `GET /documents/{id}/export?format=table_csv&table=<index>`. */
  index: number;
  /** Position in `result.pages`. */
  pageIdx: number;
  block: Block;
  table: Table;
}

/** Tables in document order (pages, then blocks in list order) — the server's table_csv index. */
export function tablesOf(result: OCRResult): TableRef[] {
  const out: TableRef[] = [];
  result.pages.forEach((p, pageIdx) => {
    for (const block of p.blocks) {
      if (block.table) out.push({ index: out.length, pageIdx, block, table: block.table });
    }
  });
  return out;
}

export interface GridCell {
  cell: TableCell;
  rowSpan: number;
  colSpan: number;
}

/**
 * Row-major layout of table cells for an HTML <table>. Each row lists the cells that start in it
 * (sorted by column) plus `{ empty: true }` placeholders for grid positions no cell covers, so spans line up.
 */
export function tableRows(table: Table): (GridCell | { empty: true; col: number })[][] {
  const nRows = Math.max(0, table.n_rows, ...table.cells.map((c) => c.row + Math.max(1, c.row_span ?? 1)));
  const nCols = Math.max(0, table.n_cols, ...table.cells.map((c) => c.col + Math.max(1, c.col_span ?? 1)));
  const covered: boolean[][] = Array.from({ length: nRows }, () => Array<boolean>(nCols).fill(false));
  const starts = new Map<string, GridCell>();
  for (const cell of table.cells) {
    if (cell.row < 0 || cell.col < 0) continue;
    const rowSpan = Math.max(1, cell.row_span ?? 1);
    const colSpan = Math.max(1, cell.col_span ?? 1);
    const key = `${cell.row}:${cell.col}`;
    if (starts.has(key) || covered[cell.row]?.[cell.col]) continue; // overlapping cell: keep the first
    starts.set(key, { cell, rowSpan, colSpan });
    for (let r = cell.row; r < cell.row + rowSpan; r++) {
      for (let c = cell.col; c < cell.col + colSpan; c++) {
        const row = covered[r];
        if (row) row[c] = true;
      }
    }
  }
  const rows: (GridCell | { empty: true; col: number })[][] = [];
  for (let r = 0; r < nRows; r++) {
    const row: (GridCell | { empty: true; col: number })[] = [];
    for (let c = 0; c < nCols; c++) {
      const start = starts.get(`${r}:${c}`);
      if (start) row.push(start);
      else if (!covered[r]?.[c]) row.push({ empty: true, col: c });
    }
    rows.push(row);
  }
  return rows;
}

/** Position in `result.pages` for a line id, or -1. */
export function pageIdxOfLine(result: OCRResult, lineId: string): number {
  return result.pages.findIndex((p) => p.blocks.some((b) => b.lines.some((l) => l.id === lineId)));
}

/** Position in `result.pages` for a block id, or -1. */
export function pageIdxOfBlock(result: OCRResult, blockId: string): number {
  return result.pages.findIndex((p) => p.blocks.some((b) => b.id === blockId));
}

/** Overlay highlight: polygons on one page (original page pixels). */
export interface Highlight {
  /** Stable id of what is highlighted (for aria-pressed state). */
  key: string;
  label: string;
  pageIdx: number;
  polygons: Point[][];
}

/**
 * Highlight for field/entity sources. `refs` and `polygons` are parallel; the page comes from the
 * referenced line ids, falling back to the field's block id.
 */
export function sourceHighlight(
  result: OCRResult,
  key: string,
  label: string,
  sources: (SourceWords | null | undefined)[],
  blockId?: string,
): Highlight | null {
  const polys: { pageIdx: number; polygon: Point[] }[] = [];
  const fallbackPage = blockId ? pageIdxOfBlock(result, blockId) : -1;
  for (const s of sources) {
    if (!s) continue;
    s.polygons.forEach((polygon, i) => {
      const ref = s.refs[i];
      const pageIdx = ref ? pageIdxOfLine(result, ref.line_id) : fallbackPage;
      polys.push({ pageIdx: pageIdx >= 0 ? pageIdx : fallbackPage, polygon });
    });
  }
  const first = polys.find((p) => p.pageIdx >= 0);
  if (!first) return null;
  return { key, label, pageIdx: first.pageIdx, polygons: polys.filter((p) => p.pageIdx === first.pageIdx).map((p) => p.polygon) };
}

/** Minimum raw score across the given sources, or null when none. */
export function minSourceScore(...sources: (SourceWords | null | undefined)[]): number | null {
  const scores = sources.filter((s): s is SourceWords => !!s).map((s) => s.min_score);
  return scores.length ? Math.min(...scores) : null;
}
