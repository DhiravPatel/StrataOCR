// Pure helpers for the annotation editor (T-035). Geometry is in original page pixels, top-left origin,
// clockwise polygons (ADR-0006); the server validates everything again (it is the authority).
import type { AnnotationContent, AnnRegion, AnnTable, Identity, Point, RegionLevel, RevisionChanges } from "../api/types";

export const LANGUAGES = ["bn", "en", "gu", "hi", "kn", "ml", "mr", "pa", "ta", "te"] as const;
export const CATEGORIES = [
  "title", "paragraph", "list", "table", "figure", "caption", "header", "footer", "footnote", "page_number", "form",
  "key", "value", "text", "table_cell", "stamp", "signature", "handwriting",
] as const;
export const LEVELS: RegionLevel[] = ["block", "line", "word"];
export const MAX_TEXT = 4000;
export const ID_RE = /^[A-Za-z0-9_.-]{1,64}$/;
/** Minimum size (page pixels) of a drawn rectangle; smaller drags are treated as clicks. */
export const MIN_DRAW_SIDE = 2;

/** Stroke colour per level (paired with stroke width so levels are distinguishable without colour). */
export const LEVEL_STYLE: Record<RegionLevel, { color: string; width: number }> = {
  block: { color: "#6a4ce2", width: 2.5 },
  line: { color: "#1d6fd1", width: 1.75 },
  word: { color: "#00801a", width: 1 },
};

export function clamp(v: number, lo: number, hi: number): number {
  return Math.min(hi, Math.max(lo, v));
}

export function round2(v: number): number {
  return Math.round(v * 100) / 100;
}

/** Clamp a point to the page and round to 0.01 px (the server's storage precision). */
export function clampPoint([x, y]: Point, width: number, height: number): Point {
  return [round2(clamp(x, 0, width)), round2(clamp(y, 0, height))];
}

/** Clockwise rectangle (top-left, top-right, bottom-right, bottom-left) from two corners, clamped to the page. */
export function rectPolygon(a: Point, b: Point, width: number, height: number): Point[] {
  const [x0, y0] = clampPoint([Math.min(a[0], b[0]), Math.min(a[1], b[1])], width, height);
  const [x1, y1] = clampPoint([Math.max(a[0], b[0]), Math.max(a[1], b[1])], width, height);
  return [
    [x0, y0],
    [x1, y0],
    [x1, y1],
    [x0, y1],
  ];
}

/** A fresh region id that does not collide with existing ones: `new-1`, `new-2`, ... */
export function newRegionId(regions: AnnRegion[]): string {
  const ids = new Set(regions.map((r) => r.id));
  let k = 1;
  while (ids.has(`new-${k}`)) k++;
  return `new-${k}`;
}

export function newRegion(regions: AnnRegion[], level: RegionLevel, polygon: Point[]): AnnRegion {
  return { id: newRegionId(regions), level, polygon, text: null, language: null, category: null, group: null, order: null, ignore: false };
}

/** Region ids referenced by table structure (deleting them would make the tables invalid). */
export function tableRegionIds(tables: AnnTable[]): Set<string> {
  const s = new Set<string>();
  for (const t of tables) {
    if (t.region_id) s.add(t.region_id);
    for (const c of t.cells) s.add(c.region_id);
  }
  return s;
}

export function filterRegions(regions: AnnRegion[], level: RegionLevel | "", search: string): AnnRegion[] {
  const q = search.trim().toLocaleLowerCase();
  return regions.filter(
    (r) => (!level || r.level === level) && (!q || (r.text ?? "").toLocaleLowerCase().includes(q) || r.id.toLocaleLowerCase().includes(q)),
  );
}

/** The caller's actor id as the server records it (user id for password sessions, else the key id). */
export function actorId(identity: Identity | null): string | null {
  return identity ? (identity.user_id ?? identity.key_id ?? null) : null;
}

export function replaceRegion(content: AnnotationContent, id: string, patch: Partial<AnnRegion>): AnnotationContent {
  return { ...content, regions: content.regions.map((r) => (r.id === id ? { ...r, ...patch } : r)) };
}

export function describeChanges(c: RevisionChanges): string {
  if ("regions" in c) return `created with ${c.regions} region(s), ${c.tables} table(s)`;
  const parts: string[] = [];
  if (c.added) parts.push(`${c.added} added`);
  if (c.removed) parts.push(`${c.removed} removed`);
  if (c.text_changed) parts.push(`${c.text_changed} text`);
  if (c.geometry_changed) parts.push(`${c.geometry_changed} geometry`);
  if (c.attributes_changed) parts.push(`${c.attributes_changed} attributes`);
  if (c.tables_changed) parts.push("tables changed");
  return parts.length ? parts.join(", ") : "no region changes";
}

export interface GridCell {
  row: number;
  col: number;
  rowSpan: number;
  colSpan: number;
  regionId: string;
}

/** Rows of cells to render as an HTML table (cells listed at their top-left slot; spans via row/colSpan). */
export function tableGrid(t: AnnTable): GridCell[][] {
  const rows: GridCell[][] = Array.from({ length: t.n_rows }, () => []);
  const sorted = [...t.cells].sort((a, b) => a.row - b.row || a.col - b.col);
  for (const c of sorted) {
    rows[c.row]?.push({ row: c.row, col: c.col, rowSpan: c.row_span, colSpan: c.col_span, regionId: c.region_id });
  }
  return rows;
}
