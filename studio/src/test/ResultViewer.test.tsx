import { describe, expect, it } from "vitest";
import { MemoryRouter } from "react-router-dom";
import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { AuthProvider } from "../lib/auth";
import { ResultViewer } from "../components/ResultViewer";
import { tableRows, tablesOf } from "../lib/document";
import type { ExportFormat, Line, OCRResult, Page, Point, PdfTextLayer } from "../api/types";
import { errorEnvelope, mockFetch, type MockRoute } from "./fetchMock";

// Pages are 760 px wide so the blank-page overlay (max 760 px in jsdom) renders at scale 1.
const rect = (x0: number, y0: number, x1: number, y1: number): Point[] => [
  [x0, y0],
  [x1, y0],
  [x1, y1],
  [x0, y1],
];

function line(id: string, text: string, poly: Point[], order: number): Line {
  return {
    id,
    polygon: poly,
    text,
    words: text.split(" ").map((w, i) => ({ polygon: rect(poly[0]![0] + i * 50, poly[0]![1], poly[0]![0] + i * 50 + 40, poly[2]![1]), text: w, score: 0.9, detection_score: 0.9, script: "Latin" })),
    reading_order: order,
    script: "Latin",
    language_hints: ["en"],
    direction: "ltr",
    score: 0.9,
    low_confidence: false,
  };
}

function basePage(index: number): Omit<Page, "blocks"> {
  return {
    index,
    width: 760,
    height: 380,
    rotation_applied: 0,
    quality: { blur_variance: 100, contrast: 0.2, skew_degrees: 0 },
    text: "",
    warnings: [],
    timings_ms: {},
    error: null,
  };
}

const result: OCRResult = {
  schema_version: "1.0",
  request_id: "req-1",
  document_id: "doc1",
  created_at: "2026-11-25T00:00:00Z",
  source: {},
  models: {},
  preprocessing_version: "pre-1",
  warnings: [],
  timings_ms: { total: 10 },
  pages: [
    {
      ...basePage(0),
      blocks: [
        { id: "p0-b0", type: "title", layout_score: 0.8123, polygon: rect(10, 10, 300, 40), reading_order: 0, lines: [line("p0-l0", "Invoice", rect(10, 10, 300, 40), 0)] },
        { id: "p0-b1", type: "figure", layout_score: 0.55, polygon: rect(400, 10, 700, 120), reading_order: 1, lines: [] },
        {
          id: "p0-b2",
          type: "table",
          layout_score: 0.9,
          polygon: rect(10, 150, 700, 300),
          reading_order: 2,
          lines: [line("p0-l1", "Item Qty", rect(10, 150, 300, 180), 1)],
          table: {
            structure_version: "tables-v0.1",
            n_rows: 2,
            n_cols: 3,
            ruled: true,
            csv_valid: false,
            warnings: ["merged header cell"],
            cells: [
              { row: 0, col: 0, col_span: 2, polygon: rect(10, 150, 400, 180), text: "Item and Qty", words: [] },
              { row: 0, col: 2, polygon: rect(400, 150, 700, 180), text: "Price", words: [] },
              { row: 1, col: 0, polygon: rect(10, 180, 200, 210), text: "Pen", words: [] },
              { row: 1, col: 1, polygon: rect(200, 180, 400, 210), text: "2", words: [] },
              { row: 1, col: 2, polygon: rect(400, 180, 700, 210), text: "<b>3.50</b>", words: [] },
            ],
          },
        },
      ],
    },
    {
      ...basePage(1),
      blocks: [
        {
          id: "p1-b0",
          type: "table",
          layout_score: null,
          polygon: rect(10, 10, 300, 100),
          reading_order: 0,
          lines: [line("p1-l0", "Total 9", rect(10, 10, 300, 40), 0)],
          table: {
            structure_version: "tables-v0.1",
            n_rows: 1,
            n_cols: 2,
            ruled: false,
            csv_valid: true,
            warnings: [],
            cells: [
              { row: 0, col: 0, polygon: rect(10, 10, 100, 40), text: "Total", words: [{ line_id: "p1-l0", word_index: 0 }] },
              { row: 0, col: 1, polygon: rect(100, 10, 300, 40), text: "9", words: [{ line_id: "p1-l0", word_index: 1 }] },
            ],
          },
        },
      ],
    },
  ],
  document: {
    classification: {
      label: "invoice",
      score: 0.71,
      alternatives: [
        ["receipt", 0.2],
        ["letter", 0.09],
      ],
      model: { family: "strataocr-docclass", version: "0.1.0", checkpoint_sha256: "ab", status: "experimental", smoke_test: false, track: "strataocr-scratch" },
    },
    fields: {
      version: "fields-v0.1",
      key_values: [
        {
          key: "Invoice No",
          value: null,
          key_source: { refs: [{ line_id: "p0-l0", word_index: 0 }], polygons: [rect(10, 10, 50, 40)], min_score: 0.42 },
          value_source: null,
          block_id: "p0-b0",
          ambiguous: true,
        },
        {
          key: "Total",
          value: "9",
          key_source: { refs: [{ line_id: "p1-l0", word_index: 0 }], polygons: [rect(10, 10, 100, 40)], min_score: 0.8 },
          value_source: { refs: [{ line_id: "p1-l0", word_index: 1 }], polygons: [rect(100, 10, 300, 40)], min_score: 0.6 },
          block_id: "p1-b0",
          ambiguous: false,
        },
      ],
      entities: [
        { type: "amount", text: "9", normalized: "9.00", source: { refs: [{ line_id: "p1-l0", word_index: 1 }], polygons: [rect(100, 10, 300, 40)], min_score: 0.6 } },
        { type: "date", text: "2026-11-25", normalized: null, source: { refs: [{ line_id: "p0-l0", word_index: 0 }], polygons: [rect(10, 10, 50, 40)], min_score: 0.5 } },
      ],
      warnings: ["no date field found"],
    },
  },
};

const ALL_FORMATS: ExportFormat[] = ["json", "txt", "md", "csv", "html", "table_csv"];

function renderViewer(routes: MockRoute[] = [], formats: ExportFormat[] = ALL_FORMATS) {
  const fetchImpl = mockFetch(routes);
  const utils = render(
    <MemoryRouter>
      <AuthProvider fetchImpl={fetchImpl as unknown as typeof fetch}>
        <ResultViewer result={result} imageUrl={null} noImageReason="test" documentId="doc1" exportFormats={formats} canExport />
      </AuthProvider>
    </MemoryRouter>,
  );
  return { ...utils, fetchImpl };
}

const overlay = () => screen.getByTestId("polygon-overlay");
const highlightPoints = () => [...overlay().querySelectorAll('[data-kind="highlight"]')].map((p) => p.getAttribute("points"));

describe("table helpers", () => {
  it("numbers tables across pages in document order (server table_csv index)", () => {
    expect(tablesOf(result).map((t) => [t.index, t.pageIdx, t.block.id])).toEqual([
      [0, 0, "p0-b2"],
      [1, 1, "p1-b0"],
    ]);
  });

  it("fills grid positions not covered by any cell", () => {
    const rows = tableRows({ structure_version: "v", n_rows: 2, n_cols: 2, ruled: false, csv_valid: true, warnings: [], cells: [{ row: 0, col: 0, row_span: 2, polygon: [], text: "a" }] });
    expect(rows[0]!.map((c) => ("empty" in c ? "empty" : c.cell.text))).toEqual(["a", "empty"]);
    expect(rows[1]!.map((c) => ("empty" in c ? "empty" : c.cell.text))).toEqual(["empty"]);
  });
});

describe("ResultViewer: blocks", () => {
  it("shows block type badges with raw layout scores and draws figure blocks as outlined regions", async () => {
    const user = userEvent.setup();
    renderViewer();
    await user.click(screen.getByRole("tab", { name: /Blocks/ }));
    expect(screen.getAllByTestId("block-type").map((b) => b.textContent)).toEqual(["title", "figure", "table"]);
    expect(screen.getByText("raw score 0.812")).toBeInTheDocument();
    expect(screen.getByText("Figure region (no text lines).")).toBeInTheDocument();

    await user.click(screen.getByLabelText("blocks"));
    const figure = overlay().querySelector('[data-kind="block"][data-block-type="figure"]')!;
    expect(figure.getAttribute("points")).toBe("400,10 700,10 700,120 400,120");
    expect(figure.getAttribute("stroke-dasharray")).toBeNull();
    expect(within(screen.getByRole("list", { name: "Block type legend" })).getByText("figure")).toBeInTheDocument();
  });
});

describe("ResultViewer: tables", () => {
  it("renders cells with row/col spans, warnings, and disables CSV download when csv_valid=false", async () => {
    const user = userEvent.setup();
    renderViewer();
    await user.click(screen.getByRole("tab", { name: /Tables \(2\)/ }));

    const t0 = screen.getByTestId("table-0");
    const merged = within(t0).getByRole("button", { name: "Item and Qty" }).closest("td")!;
    expect(merged.getAttribute("colspan")).toBe("2");
    expect(within(t0).getAllByRole("row")).toHaveLength(2);
    expect(within(t0).getByText("ruled")).toBeInTheDocument();
    expect(within(t0).getByText("merged header cell")).toBeInTheDocument();
    // OCR text stays text.
    expect(within(t0).getByText("<b>3.50</b>")).toBeInTheDocument();
    expect(t0.querySelector("b")).toBeNull();

    const csv0 = within(t0).getByRole("button", { name: "Download CSV" });
    expect(csv0).toBeDisabled();
    expect(csv0.parentElement!.getAttribute("title")).toMatch(/merged cells/);
    expect(csv0).toHaveAccessibleDescription(/merged cells/);

    const t1 = screen.getByTestId("table-1");
    expect(within(t1).getByText("unruled")).toBeInTheDocument();
    expect(within(t1).getByRole("button", { name: "Download CSV" })).toBeEnabled();
  });

  it("shows the server's 422 validation error for table_csv instead of hiding it", async () => {
    const user = userEvent.setup();
    const { fetchImpl } = renderViewer([
      { path: "/documents/doc1/export", status: 422, body: errorEnvelope("validation_failed", "table has merged cells or unassigned words; CSV would misrepresent it") },
    ]);
    await user.click(screen.getByRole("tab", { name: /Tables/ }));
    await user.click(within(screen.getByTestId("table-1")).getByRole("button", { name: "Download CSV" }));
    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent("table has merged cells or unassigned words");
    expect(alert).toHaveTextContent("validation_failed");
    const exportCall = fetchImpl.mock.calls.find(([u]) => String(u).includes("/export"))!;
    const url = new URL(String(exportCall[0]), "http://x");
    expect(url.searchParams.get("format")).toBe("table_csv");
    expect(url.searchParams.get("table")).toBe("1");
  });

  it("highlights a clicked cell's polygon on the page overlay (switching pages if needed)", async () => {
    const user = userEvent.setup();
    renderViewer();
    await user.click(screen.getByRole("tab", { name: /Tables/ }));
    expect(highlightPoints()).toEqual([]);

    await user.click(screen.getByRole("button", { name: "Pen" }));
    expect(highlightPoints()).toEqual(["10,180 200,180 200,210 10,210"]);
    expect(screen.getByRole("button", { name: "Pen" })).toHaveAttribute("aria-pressed", "true");

    await user.click(screen.getByRole("button", { name: "Total" }));
    await waitFor(() => expect(overlay().getAttribute("aria-label")).toContain("page 2"));
    expect(highlightPoints()).toEqual(["10,10 100,10 100,40 10,40"]);
  });
});

describe("ResultViewer: fields", () => {
  it("shows classification, null values as an em dash, ambiguous badges, entities by type and warnings", async () => {
    const user = userEvent.setup();
    renderViewer();
    await user.click(screen.getByRole("tab", { name: "Fields" }));

    expect(screen.getByTestId("classification-label")).toHaveTextContent("invoice");
    expect(screen.getByText("raw score 0.710")).toBeInTheDocument();
    expect(screen.getByText(/receipt \(0\.200\)/)).toBeInTheDocument();
    expect(screen.getByText(/strataocr-docclass@0\.1\.0/)).toBeInTheDocument();
    expect(screen.getByText(/Synthetic-trained, uncalibrated/)).toBeInTheDocument();

    const kv0 = screen.getByTestId("kv-0");
    const cells = within(kv0).getAllByRole("cell");
    expect(cells[1]).toHaveTextContent(/^—$/);
    expect(within(kv0).getByText("ambiguous")).toBeInTheDocument();
    expect(cells[2]).toHaveTextContent("0.420");
    const kv1 = screen.getByTestId("kv-1");
    expect(within(kv1).queryByText("ambiguous")).toBeNull();
    expect(within(kv1).getAllByRole("cell")[2]).toHaveTextContent("0.600");

    expect(screen.getByRole("heading", { name: "amount (1)" })).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: "date (1)" })).toBeInTheDocument();
    expect(screen.getByText(/→ 9\.00/)).toBeInTheDocument();
    expect(screen.getByText("no date field found")).toBeInTheDocument();
  });

  it("highlights a field's key and value source polygons on the overlay", async () => {
    const user = userEvent.setup();
    renderViewer();
    await user.click(screen.getByRole("tab", { name: "Fields" }));

    await user.click(within(screen.getByTestId("kv-0")).getByRole("button", { name: "Invoice No" }));
    expect(highlightPoints()).toEqual(["10,10 50,10 50,40 10,40"]);

    await user.click(within(screen.getByTestId("kv-1")).getByRole("button", { name: "Total" }));
    await waitFor(() => expect(overlay().getAttribute("aria-label")).toContain("page 2"));
    expect(highlightPoints()).toEqual(["10,10 100,10 100,40 10,40", "100,10 300,10 300,40 100,40"]);

    // Clicking again clears the highlight.
    await user.click(within(screen.getByTestId("kv-1")).getByRole("button", { name: "Total" }));
    expect(highlightPoints()).toEqual([]);
  });
});

describe("ResultViewer: export menu", () => {
  it("offers HTML as a document export and keeps table_csv out of the general menu", () => {
    renderViewer();
    expect(screen.getByRole("button", { name: "Export HTML" })).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: /Export TABLE_CSV/i })).toBeNull();
  });
});

describe("ResultViewer: calibrated confidence (schema 1.3)", () => {
  it("shows the calibrated value only when the result carries one", () => {
    const calibrated: OCRResult = JSON.parse(JSON.stringify(result));
    calibrated.calibration = { report_id: "abc", method: "platt-on-logit", target: "word correct" };
    calibrated.pages[0]!.blocks[0]!.lines[0]!.calibrated_confidence = 0.631;
    render(
      <MemoryRouter>
        <AuthProvider fetchImpl={mockFetch([]) as unknown as typeof fetch}>
          <ResultViewer result={calibrated} imageUrl={null} noImageReason="test" documentId="doc1" exportFormats={ALL_FORMATS} canExport />
        </AuthProvider>
      </MemoryRouter>,
    );
    expect(screen.getAllByText(/^calibrated /)).toHaveLength(1);
  });
});

describe("ResultViewer: PDF text layer (schema 1.5)", () => {
  function renderWith(layer: PdfTextLayer | null) {
    const r: OCRResult = JSON.parse(JSON.stringify(result));
    r.pages[0]!.pdf_text_layer = layer;
    render(
      <MemoryRouter>
        <AuthProvider fetchImpl={mockFetch([]) as unknown as typeof fetch}>
          <ResultViewer result={r} imageUrl={null} noImageReason="test" documentId="doc1" exportFormats={["txt", "best_txt"]} canExport />
        </AuthProvider>
      </MemoryRouter>,
    );
  }

  it("has no PDF text tab for pages without stored text", () => {
    renderWith(null);
    expect(screen.queryByRole("tab", { name: "PDF text" })).toBeNull();
  });

  it("shows the stored text, the verdict and the reason, and leaves the tab on a page without one", async () => {
    const user = userEvent.setup();
    renderWith({ text: "Stored words", reliable: false, issues: ["invisible_text", "future_check"], ocr_agreement: 0.2 });
    await user.click(screen.getByRole("tab", { name: "PDF text" }));
    expect(screen.getByLabelText("Text stored in the PDF")).toHaveTextContent("Stored words");
    expect(screen.getByText("not reliable")).toBeInTheDocument();
    const reasons = within(screen.getByRole("list", { name: "Failed checks" })).getAllByRole("listitem");
    expect(reasons.map((r) => r.textContent)).toEqual([expect.stringContaining("invisible"), "future_check"]);
    await user.click(screen.getByRole("button", { name: /Next/ }));
    expect(screen.getByRole("tab", { name: "Text" })).toHaveAttribute("aria-selected", "true");
  });

  it("names the best-text export in plain words", () => {
    renderWith({ text: "x", reliable: true, issues: [], ocr_agreement: 0.9 });
    expect(screen.getByRole("button", { name: "Export best text (PDF or OCR, per page)" })).toBeInTheDocument();
  });
});
