import { describe, expect, it } from "vitest";
import type { AnnotationContent, AnnRegion, AnnTable, Point } from "../api/types";
import {
  TableEditError,
  cellAt,
  cellsInRect,
  createTable,
  deleteTable,
  expandRect,
  insertLine,
  mergeCells,
  nextTableId,
  removeLine,
  removeLines,
  splitCell,
  validateTables,
} from "../lib/tableEdit";

const SQ: Point[] = [[10, 10], [60, 10], [60, 30], [10, 30]];

function reg(id: string, level: AnnRegion["level"], polygon: Point[], extra: Partial<AnnRegion> = {}): AnnRegion {
  return { id, level, polygon, text: null, language: null, category: null, group: null, order: null, ignore: false, ...extra };
}

/** Same page as tests/unit/test_annotation_schema.py `base()`: the prefill of a 2x2 table with a spanning header. */
function base(): AnnotationContent {
  return {
    schema_version: 1,
    width: 100,
    height: 100,
    regions: [
      reg("b0", "block", SQ, { category: "title", order: 0, group: "b0" }),
      reg("b0-l0", "line", SQ, { text: "Total", group: "b0-l0" }),
      reg("w0", "word", SQ, { text: "Total", group: "b0-l0" }),
      reg("b1", "block", [[5, 40], [95, 40], [95, 80], [5, 80]], { category: "table", order: 1, group: "b1" }),
      reg("t0-c0", "block", [[5, 40], [95, 40], [95, 60], [5, 60]], { text: "Head", category: "table_cell", group: "t0" }),
      reg("t0-c1", "block", [[5, 60], [50, 60], [50, 80], [5, 80]], { text: "कुल", category: "table_cell", group: "t0" }),
      reg("t0-c2", "block", [[50, 60], [95, 60], [95, 80], [50, 80]], { text: "b", category: "table_cell", group: "t0" }),
    ],
    tables: [
      {
        id: "t0",
        region_id: "b1",
        n_rows: 2,
        n_cols: 2,
        cells: [
          { row: 0, col: 0, row_span: 1, col_span: 2, region_id: "t0-c0" },
          { row: 1, col: 0, row_span: 1, col_span: 1, region_id: "t0-c1" },
          { row: 1, col: 1, row_span: 1, col_span: 1, region_id: "t0-c2" },
        ],
      },
    ],
  };
}

const t0 = (c: AnnotationContent): AnnTable => c.tables.find((t) => t.id === "t0")!;
const sorted = (t: AnnTable) => [...t.cells].sort((a, b) => a.row - b.row || a.col - b.col).map((c) => [c.row, c.col, c.row_span, c.col_span, c.region_id]);
const region = (c: AnnotationContent, id: string) => c.regions.find((r) => r.id === id);

describe("validateTables mirrors the server rules", () => {
  it("accepts the valid base page", () => {
    expect(validateTables(base())).toEqual([]);
  });

  // The structural rejection cases of tests/unit/test_annotation_schema.py::test_rejects_malformed_or_hostile_content.
  // (Text, language, category, unknown keys and schema_version are left to the server.)
  const cases: [string, (d: AnnotationContent) => void, RegExp][] = [
    ["duplicate id", (d) => d.regions.push({ ...d.regions[0]! }), /must be unique/],
    ["NaN coordinate", (d) => (d.regions[0]!.polygon = [[0, 0], [Number.NaN, 1], [2, 2]]), /finite/],
    ["outside the page", (d) => (d.regions[0]!.polygon = [[0, 0], [500, 1], [2, 2]]), /outside the page/],
    ["65 points", (d) => (d.regions[0]!.polygon = Array.from({ length: 65 }, () => [0, 0] as Point)), /at most 64 points/],
    ["zero area", (d) => (d.regions[0]!.polygon = [[1, 1], [2, 2], [3, 3]]), /zero area/],
    ["just outside the page", (d) => (d.regions[0]!.polygon = [[0, 0], [100.5, 0], [0, 10]]), /outside the page/],
    ["path-like id", (d) => (d.regions[0]!.id = "../../etc"), /not allowed/],
    ["grid no longer covered", (d) => void d.tables[0]!.cells.pop(), /cover the whole 2x2 grid/],
    ["overlaps the spanning header", (d) => (d.tables[0]!.cells[1]!.col = 1), /overlap/],
    ["cell region must be a block", (d) => (d.tables[0]!.cells[1]!.region_id = "w0"), /existing block region/],
    ["region used by two cells", (d) => (d.tables[0]!.cells[1]!.region_id = d.tables[0]!.cells[2]!.region_id), /more than one cell/],
    ["bad table id", (d) => (d.tables[0]!.id = "table-1"), /t<number>/],
    ["table region missing", (d) => (d.tables[0]!.region_id = "nope"), /does not exist/],
  ];
  it.each(cases)("rejects: %s", (_name, fn, re) => {
    const d = structuredClone(base());
    fn(d);
    const p = validateTables(d);
    expect(p.length).toBeGreaterThan(0);
    expect(p.join("\n")).toMatch(re);
  });

  it("rejects further server rules: beyond the grid, duplicate table ids, sizes, missing cell region", () => {
    const beyond = structuredClone(base());
    beyond.tables[0]!.cells[2]!.col_span = 2;
    expect(validateTables(beyond).join()).toMatch(/extends beyond the grid/);
    const dup = structuredClone(base());
    dup.tables.push({ ...structuredClone(dup.tables[0]!), cells: [] , n_rows: 1, n_cols: 1});
    expect(validateTables(dup).join()).toMatch(/table ids must be unique/);
    const big = structuredClone(base());
    big.tables[0]!.n_rows = 1001;
    expect(validateTables(big).join()).toMatch(/from 1 to 1000/);
    const zero = structuredClone(base());
    zero.tables[0]!.n_cols = 0;
    expect(validateTables(zero).join()).toMatch(/from 1 to 1000/);
    const huge = structuredClone(base());
    huge.tables[0]!.n_rows = 1000;
    huge.tables[0]!.n_cols = 201;
    expect(validateTables(huge).join()).toMatch(/too large/);
    const missing = structuredClone(base());
    missing.regions = missing.regions.filter((r) => r.id !== "t0-c2");
    expect(validateTables(missing).join()).toMatch(/"t0-c2" must be an existing block region/);
    const many = structuredClone(base());
    for (let i = 1; i <= 50; i++) many.tables.push({ id: `t${i}`, region_id: null, n_rows: 1, n_cols: 1, cells: [{ row: 0, col: 0, row_span: 1, col_span: 1, region_id: "b0" }] });
    expect(validateTables(many).join()).toMatch(/at most 50 tables/);
  });

  it("uses the server's 0.01 px rounding for page bounds and area", () => {
    const d = base();
    d.regions[0]!.polygon = [[0, 0], [100.004, 0], [100.004, 10], [0, 10]]; // rounds to 100.0: inside
    expect(validateTables(d)).toEqual([]);
  });
});

describe("rows and columns", () => {
  it("inserts a row above the spanning header: everything shifts down, new cells fill the new row", () => {
    const c = insertLine(base(), "t0", "row", 0, "before");
    const t = t0(c);
    expect([t.n_rows, t.n_cols]).toEqual([3, 2]);
    expect(sorted(t)).toEqual([
      [0, 0, 1, 1, "new-1"],
      [0, 1, 1, 1, "new-2"],
      [1, 0, 1, 2, "t0-c0"],
      [2, 0, 1, 1, "t0-c1"],
      [2, 1, 1, 1, "t0-c2"],
    ]);
    // top half of the header's left / right slot
    expect(region(c, "new-1")).toMatchObject({ level: "block", category: "table_cell", group: "t0", text: null, polygon: [[5, 40], [50, 40], [50, 50], [5, 50]] });
    expect(region(c, "new-2")!.polygon).toEqual([[50, 40], [95, 40], [95, 50], [50, 50]]);
    expect(validateTables(c)).toEqual([]);
  });

  it("inserting a column through a spanning cell grows the span instead of adding a cell", () => {
    const c = insertLine(base(), "t0", "col", 0, "after");
    const t = t0(c);
    expect(t.n_cols).toBe(3);
    expect(sorted(t)).toEqual([
      [0, 0, 1, 3, "t0-c0"], // header crossed by the new column 1: span 2 -> 3
      [1, 0, 1, 1, "t0-c1"],
      [1, 1, 1, 1, "new-1"],
      [1, 2, 1, 1, "t0-c2"],
    ]);
    expect(region(c, "new-1")!.polygon).toEqual([[27.5, 60], [50, 60], [50, 80], [27.5, 80]]); // right half of (1,0)
    expect(validateTables(c)).toEqual([]);
  });

  it("removing a column shrinks spans crossing it and drops (and deletes) cells fully inside it", () => {
    const c = removeLine(base(), "t0", "col", 1);
    const t = t0(c);
    expect(t.n_cols).toBe(1);
    expect(sorted(t)).toEqual([
      [0, 0, 1, 1, "t0-c0"],
      [1, 0, 1, 1, "t0-c1"],
    ]);
    expect(region(c, "t0-c2")).toBeUndefined();
    expect(region(c, "b1")).toBeDefined();
    expect(validateTables(c)).toEqual([]);
  });

  it("removing the first column keeps the spanning cell anchored at column 0", () => {
    const c = removeLine(base(), "t0", "col", 0);
    expect(sorted(t0(c))).toEqual([
      [0, 0, 1, 1, "t0-c0"],
      [1, 0, 1, 1, "t0-c2"],
    ]);
    expect(region(c, "t0-c1")).toBeUndefined();
  });

  it("removing a row moves later rows up; a row-spanning cell shrinks", () => {
    const tall: AnnotationContent = structuredClone(base());
    tall.tables[0]!.cells = [
      { row: 0, col: 0, row_span: 2, col_span: 1, region_id: "t0-c0" },
      { row: 0, col: 1, row_span: 1, col_span: 1, region_id: "t0-c1" },
      { row: 1, col: 1, row_span: 1, col_span: 1, region_id: "t0-c2" },
    ];
    const c = removeLine(tall, "t0", "row", 0);
    expect(t0(c).n_rows).toBe(1);
    expect(sorted(t0(c))).toEqual([
      [0, 0, 1, 1, "t0-c0"],
      [0, 1, 1, 1, "t0-c2"],
    ]);
    expect(region(c, "t0-c1")).toBeUndefined();
    expect(validateTables(c)).toEqual([]);
  });

  it("does not delete a dropped cell's region that is still referenced elsewhere (the table's own region)", () => {
    const d = structuredClone(base());
    d.tables.push({ id: "t1", region_id: "t0-c2", n_rows: 1, n_cols: 1, cells: [{ row: 0, col: 0, row_span: 1, col_span: 1, region_id: "b0" }] });
    const c = removeLine(d, "t0", "col", 1);
    expect(region(c, "t0-c2")).toBeDefined();
  });

  it("refuses to remove the last row/column and out-of-range lines", () => {
    const one = removeLine(base(), "t0", "col", 1);
    expect(() => removeLine(one, "t0", "col", 0)).toThrow(TableEditError);
    expect(() => removeLines(base(), "t0", "row", 0, 1)).toThrow(/at least one row/);
    expect(() => removeLine(base(), "t0", "row", 5)).toThrow(/no row 6/);
    expect(() => insertLine(base(), "t0", "row", -1, "before")).toThrow(TableEditError);
    expect(() => insertLine(base(), "nope", "row", 0, "before")).toThrow(/does not exist/);
  });

  it("removes a range of rows", () => {
    const three = insertLine(base(), "t0", "row", 1, "after");
    const c = removeLines(three, "t0", "row", 1, 2);
    expect(sorted(t0(c))).toEqual([[0, 0, 1, 2, "t0-c0"]]);
    expect(validateTables(c)).toEqual([]);
  });
});

describe("merge and split", () => {
  it("merges the bottom row: one spanning cell, the others' regions removed, box polygon, joined text", () => {
    const c = mergeCells(base(), "t0", { r0: 1, c0: 0, r1: 1, c1: 1 });
    expect(sorted(t0(c))).toEqual([
      [0, 0, 1, 2, "t0-c0"],
      [1, 0, 1, 2, "t0-c1"],
    ]);
    expect(region(c, "t0-c2")).toBeUndefined();
    expect(region(c, "t0-c1")).toMatchObject({ text: "कुल b", language: null, polygon: [[5, 60], [95, 60], [95, 80], [5, 80]] });
    expect(validateTables(c)).toEqual([]);
  });

  it("grows a selection that cuts through a spanning cell", () => {
    const t = t0(base());
    expect(expandRect(t, { r0: 0, c0: 1, r1: 1, c1: 1 })).toEqual({ r0: 0, c0: 0, r1: 1, c1: 1 });
    expect(cellsInRect(t, { r0: 0, c0: 1, r1: 0, c1: 1 }).map((x) => x.region_id)).toEqual(["t0-c0"]);
    const c = mergeCells(base(), "t0", { r0: 0, c0: 1, r1: 1, c1: 1 });
    expect(sorted(t0(c))).toEqual([[0, 0, 2, 2, "t0-c0"]]);
    expect(region(c, "t0-c0")!.text).toBe("Head कुल b");
    expect(c.regions.filter((r) => r.category === "table_cell").map((r) => r.id)).toEqual(["t0-c0"]);
    expect(validateTables(c)).toEqual([]);
  });

  it("keeps a language only when every merged text agrees", () => {
    const d = structuredClone(base());
    for (const r of d.regions) if (r.id === "t0-c1" || r.id === "t0-c2") Object.assign(r, { text: "x", language: "en" });
    expect(region(mergeCells(d, "t0", { r0: 1, c0: 0, r1: 1, c1: 1 }), "t0-c1")!.language).toBe("en");
  });

  it("refuses to merge a single cell", () => {
    expect(() => mergeCells(base(), "t0", { r0: 0, c0: 0, r1: 0, c1: 0 })).toThrow(/at least two cells/);
  });

  it("splits a spanning cell into 1x1 cells with new ids and an even subdivision", () => {
    const c = splitCell(base(), "t0", 0, 1); // any slot of the header
    expect(sorted(t0(c))).toEqual([
      [0, 0, 1, 1, "t0-c0"],
      [0, 1, 1, 1, "new-1"],
      [1, 0, 1, 1, "t0-c1"],
      [1, 1, 1, 1, "t0-c2"],
    ]);
    expect(region(c, "t0-c0")).toMatchObject({ text: "Head", polygon: [[5, 40], [50, 40], [50, 60], [5, 60]] });
    expect(region(c, "new-1")).toMatchObject({ level: "block", category: "table_cell", text: null, polygon: [[50, 40], [95, 40], [95, 60], [50, 60]] });
    expect(validateTables(c)).toEqual([]);
    expect(() => splitCell(c, "t0", 0, 0)).toThrow(/does not span/);
  });

  it("split after merge round-trips the grid", () => {
    const merged = mergeCells(base(), "t0", { r0: 0, c0: 0, r1: 1, c1: 1 });
    const c = splitCell(merged, "t0", 0, 0);
    expect(t0(c).cells).toHaveLength(4);
    expect(validateTables(c)).toEqual([]);
    expect(new Set(c.regions.map((r) => r.id)).size).toBe(c.regions.length);
  });
});

describe("tables", () => {
  it("creates a table on a block region with evenly divided block cells and the next free id", () => {
    const d = base();
    d.regions.push(reg("new-1", "block", [[0, 0], [40, 0], [40, 20], [0, 20]]));
    expect(nextTableId(d.tables)).toBe("t1");
    const { content: c, tableId } = createTable(d, "new-1", 2, 2);
    expect(tableId).toBe("t1");
    const t = c.tables.find((x) => x.id === "t1")!;
    expect(t).toMatchObject({ region_id: "new-1", n_rows: 2, n_cols: 2 });
    expect(sorted(t).map((x) => x.slice(0, 4))).toEqual([[0, 0, 1, 1], [0, 1, 1, 1], [1, 0, 1, 1], [1, 1, 1, 1]]);
    expect(region(c, "new-1")!.category).toBe("table");
    const polys = t.cells.map((x) => region(c, x.region_id)!);
    expect(polys.every((r) => r.level === "block" && r.category === "table_cell" && r.group === "t1" && /^new-\d+$/.test(r.id))).toBe(true);
    expect(region(c, cellAt(t, 1, 1)!.region_id)!.polygon).toEqual([[20, 10], [40, 10], [40, 20], [20, 20]]);
    expect(validateTables(c)).toEqual([]);
  });

  it("refuses non-block regions, regions already used by a table, and bad sizes", () => {
    expect(() => createTable(base(), "w0", 2, 2)).toThrow(/block-level/);
    expect(() => createTable(base(), "b1", 2, 2)).toThrow(/already holds table t0/);
    expect(() => createTable(base(), "t0-c1", 2, 2)).toThrow(/is a cell of table t0/);
    expect(() => createTable(base(), "b0", 0, 2)).toThrow(/from 1 to 1000/);
    expect(() => createTable(base(), "b0", 1.5, 2)).toThrow(/whole numbers/);
    expect(() => createTable(base(), "nope", 1, 1)).toThrow(/does not exist/);
    expect(() => createTable(base(), "b0", 200, 200)).toThrow(/at most 20000 cells/);
  });

  it("deletes a table and its cell regions but keeps the table's block region", () => {
    const c = deleteTable(base(), "t0");
    expect(c.tables).toEqual([]);
    expect(c.regions.map((r) => r.id)).toEqual(["b0", "b0-l0", "w0", "b1"]);
    expect(validateTables(c)).toEqual([]);
  });

  it("never mutates its input", () => {
    const d = base();
    const snapshot = JSON.stringify(d);
    insertLine(d, "t0", "row", 0, "after");
    removeLine(d, "t0", "col", 1);
    mergeCells(d, "t0", { r0: 0, c0: 0, r1: 1, c1: 1 });
    splitCell(d, "t0", 0, 0);
    createTable(d, "b0", 2, 3);
    deleteTable(d, "t0");
    expect(JSON.stringify(d)).toBe(snapshot);
  });

  it("random edit sequences always keep a structure the server accepts", () => {
    let seed = 12345;
    const rnd = (n: number) => {
      seed = (seed * 1103515245 + 12345) % 2147483648;
      return seed % n;
    };
    let c = base();
    let applied = 0;
    for (let step = 0; step < 400; step++) {
      const t = c.tables[0];
      if (!t) {
        c = createTable(c, "b1", 1 + rnd(3), 1 + rnd(3)).content;
        continue;
      }
      const r = rnd(t.n_rows);
      const k = rnd(t.n_cols);
      const before = c;
      try {
        switch (rnd(7)) {
          case 0: c = insertLine(c, t.id, "row", r, rnd(2) ? "before" : "after"); break;
          case 1: c = insertLine(c, t.id, "col", k, rnd(2) ? "before" : "after"); break;
          case 2: c = removeLine(c, t.id, "row", r); break;
          case 3: c = removeLine(c, t.id, "col", k); break;
          case 4: c = mergeCells(c, t.id, { r0: r, c0: k, r1: Math.min(t.n_rows - 1, r + rnd(2)), c1: Math.min(t.n_cols - 1, k + rnd(2)) }); break;
          case 5: c = splitCell(c, t.id, r, k); break;
          default: if (rnd(10) === 0) c = deleteTable(c, t.id);
        }
      } catch (e) {
        expect(e).toBeInstanceOf(TableEditError);
      }
      if (c !== before) applied++;
      expect(validateTables(c), `step ${step}`).toEqual([]);
      const used = new Set(c.tables.flatMap((x) => x.cells.map((y) => y.region_id)));
      expect(c.regions.filter((x) => x.category === "table_cell" && !used.has(x.id)), `orphan cells at step ${step}`).toEqual([]);
    }
    expect(applied).toBeGreaterThan(150); // most steps really changed the structure
  });
});
