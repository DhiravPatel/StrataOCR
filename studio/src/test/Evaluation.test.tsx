import { describe, expect, it, vi } from "vitest";
import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { AuthProvider } from "../lib/auth";
import { AppRoutes } from "../App";
import { defaultPair, formatDelta, primaryVerdict } from "../pages/Evaluation";
import type { ModelVersion, SplitComparison } from "../api/types";
import { envelope, errorEnvelope } from "./fetchMock";

const KEY = "sk_strata_EVALKEY_0000000000000000000000000000000";
const REC = "strataocr-recognition-ctc";
const DET = "strataocr-detection-seg";

const capabilities = {
  api_version: "v1", export_formats: ["json"], input_mime_types: ["image/png"],
  limits: {
    max_upload_bytes: 1, max_pixels: 1, max_side: 1, min_side: 1, max_pdf_pages: 1, pdf_dpi: 1,
    preview_max_bytes: 1, preview_max_pages: 1, max_queue: 1, job_timeout_s: 1, rate_limit_per_minute: 1,
  },
  languages: [], backend: { requested: "cpu", selected: "cpu", reason: "t" }, features: {},
};

function version(family: string, v: string, registered_at: number, status: string, active: boolean): ModelVersion {
  return { family, version: v, task: "recognition", status, checkpoint_sha256: "c".repeat(64), registered_at, updated_at: registered_at, active };
}

const FAMILIES = [
  { family: REC, task: "recognition", active_version: "0.1.0+v2", active_status: "experimental", version_count: 3 },
  { family: DET, task: "detection", active_version: "0.1.0+det", active_status: "experimental", version_count: 1 },
];
// Deliberately unsorted: the page orders by registration time.
const REC_VERSIONS = [
  version(REC, "0.1.0+v2", 200, "experimental", true),
  version(REC, "0.1.0+v1", 100, "archived", false),
  version(REC, "0.1.0+v3", 300, "candidate", false),
];
const DET_VERSIONS = [version(DET, "0.1.0+det", 50, "experimental", true)];

const metric = (name: string, a: number, b: number, higher: boolean, noise: number | null, change: string) => ({
  metric: name, a, b, delta: Number((b - a).toFixed(6)), higher_is_better: higher, n_a: 1200, n_b: 1200, noise_95: noise, change,
});

const COMPARABLE = {
  task: "recognition",
  dataset: { id: "strata-synth-crops-v2-r2", version: "0.2.0", origin: "synthetic", split: "test", split_annotations_sha256: "a".repeat(64), samples: 2400 },
  evaluated_at: { a: "2026-11-26T09:32:16+00:00", b: "2026-11-26T09:32:47+00:00" },
  comparable: true,
  reasons: [],
  warnings: ["synthetic data: says nothing about accuracy on real documents"],
  metrics: [metric("cer", 0.1234, 0.1201, false, 0.0131, "within_noise"), metric("exact_line_accuracy", 0.5, 0.6, true, 0.04, "better")],
  primary: { ...metric("cer", 0.1234, 0.1201, false, 0.0131, "within_noise"), b_at_least_as_good: true, rule: "same rule as release-candidate replacement: at least as good, no tolerance" },
  breakdown: { by: "by_language", metric: "cer", rows: [{ group: "hi", ...metric("cer", 0.2, 0.3, false, 0.05, "worse") }] },
};
const NOT_COMPARABLE = {
  ...COMPARABLE,
  dataset: { ...COMPARABLE.dataset, id: "strata-synth-lines-multiscript-smoke", version: "0.1.0" },
  comparable: false,
  reasons: ["evaluation methodology differs: decoder"],
  warnings: ["synthetic data: says nothing about accuracy on real documents", "reports were produced by different evaluator code versions"],
  primary: { ...COMPARABLE.primary, b_at_least_as_good: false },
  breakdown: null,
};
const SUMMARY = {
  task: "recognition",
  dataset: { id: "strata-synth-lines-en-smoke", version: "0.1.0", origin: "synthetic", license: "CC0-1.0", split_annotations_sha256: "b".repeat(64) },
  split: "test", samples: 500, created_at: "2026-11-25T12:40:31+00:00", evaluator_git_commit: "abc",
  metrics: { cer: 0.25, wer: 0.5 }, primary_metric: "cer",
};

function server(role: string, permissions: string[]) {
  return vi.fn(async (input: RequestInfo | URL) => {
    const url = new URL(String(input), "http://studio.test");
    const path = decodeURIComponent(url.pathname.replace(/^\/api\/v1/, ""));
    const body = (x: unknown) => new Response(JSON.stringify(envelope(x)), { status: 200, headers: { "content-type": "application/json" } });
    if (path === "/me") return body({ key_id: "k".repeat(32), user_id: null, name: "t", role, auth: "api_key", permissions });
    if (path === "/capabilities") return body(capabilities);
    if (path === "/models") return body(FAMILIES);
    if (path === `/models/${REC}/versions`) return body(REC_VERSIONS);
    if (path === `/models/${DET}/versions`) return body(DET_VERSIONS);
    if (path.endsWith("/evaluations")) return body(path.includes(DET) ? [] : [SUMMARY]);
    if (path === `/models/${REC}/compare`) {
      return body({ family: REC, a: url.searchParams.get("a"), b: url.searchParams.get("b"), comparisons: [COMPARABLE, NOT_COMPARABLE], only_a: [SUMMARY], only_b: [], methodology: "Reports are paired by identical split annotations (SHA-256)." });
    }
    if (path.startsWith("/models/") && path.includes("/versions/")) {
      return body({ ...REC_VERSIONS[0], provenance: { evaluation: { validation: { cer: 0.1 } } } });
    }
    return new Response(JSON.stringify(errorEnvelope("not_found", "not found")), { status: 404 });
  });
}

function renderPage(f: typeof fetch) {
  window.sessionStorage.setItem("strataocr.studio.apiKey", KEY);
  return render(
    <AuthProvider fetchImpl={f}>
      <MemoryRouter initialEntries={["/evaluation"]} future={{ v7_startTransition: true, v7_relativeSplatPath: true }}>
        <AppRoutes />
      </MemoryRouter>
    </AuthProvider>,
  );
}

const urls = (f: ReturnType<typeof server>) => f.mock.calls.map((c) => String(c[0]));

describe("evaluation helpers", () => {
  it("defaults A to the active version and B to the newest other version", () => {
    expect(defaultPair(REC_VERSIONS)).toEqual({ a: "0.1.0+v2", b: "0.1.0+v3" });
    // the newest version is active: B is the next newest
    expect(defaultPair([version(REC, "x", 1, "s", false), version(REC, "y", 2, "s", true)])).toEqual({ a: "y", b: "x" });
    // no active version: A is the newest
    expect(defaultPair([version(REC, "x", 1, "s", false), version(REC, "y", 2, "s", false)])).toEqual({ a: "y", b: "x" });
    expect(defaultPair(DET_VERSIONS)).toEqual({ a: "0.1.0+det", b: null });
    expect(defaultPair([])).toBeNull();
  });

  it("formats signed deltas consistently", () => {
    expect(formatDelta(0.01234)).toBe("+0.0123");
    expect(formatDelta(-0.0033)).toBe("-0.0033");
    expect(formatDelta(0)).toBe("0.0000");
    expect(formatDelta(-0.00001)).toBe("0.0000");
    expect(formatDelta(null)).toBe("—");
  });

  it("never states a verdict for non-comparable reports", () => {
    expect(primaryVerdict(NOT_COMPARABLE as SplitComparison)).toMatch(/^No verdict/);
    expect(primaryVerdict(COMPARABLE as SplitComparison)).toMatch(/^B is at least as good as A on cer: yes — difference within noise/);
  });
});

describe("evaluation page", () => {
  it("defaults the selectors and renders the comparison honestly (readonly role)", async () => {
    const f = server("readonly", ["models:read", "capabilities:read"]);
    const { container } = renderPage(f as unknown as typeof fetch);
    expect(await screen.findByRole("heading", { level: 1, name: "Evaluation" })).toBeInTheDocument();

    const a = (await screen.findByLabelText("Version A (baseline)")) as HTMLSelectElement;
    const b = screen.getByLabelText("Version B (candidate)") as HTMLSelectElement;
    expect((screen.getByLabelText("Model family") as HTMLSelectElement).value).toBe(REC);
    expect(a.value).toBe("0.1.0+v2");
    expect(b.value).toBe("0.1.0+v3");
    // newest first, active marked
    expect(Array.from(a.options).map((o) => o.textContent)).toEqual([
      "0.1.0+v3 (candidate)",
      "0.1.0+v2 (experimental, active)",
      "0.1.0+v1 (archived)",
    ]);

    const verdicts = await screen.findAllByTestId("primary-verdict");
    expect(urls(f)).toContain(`/api/v1/models/${REC}/compare?a=0.1.0%2Bv2&b=0.1.0%2Bv3`);
    expect(verdicts[0]).toHaveTextContent("B is at least as good as A on cer: yes — difference within noise");
    expect(verdicts[1]).toHaveTextContent(/^No verdict: these reports are not comparable/);

    // metric table: within_noise badge, signed delta, direction, noise band
    const table = screen.getByRole("table", { name: "Held-out metrics on strata-synth-crops-v2-r2@0.2.0 · split test: A vs B" });
    const cer = within(table).getByRole("rowheader", { name: "cer" }).closest("tr")!;
    expect(within(cer).getByText("within noise")).toBeInTheDocument();
    expect(within(cer).getByText("lower is better")).toBeInTheDocument();
    expect(within(cer).getByText("0.1234")).toBeInTheDocument();
    expect(within(cer).getByText("-0.0033")).toBeInTheDocument();
    expect(within(cer).getByText("±0.0131 approx.")).toBeInTheDocument();
    const ela = within(table).getByRole("rowheader", { name: "exact_line_accuracy" }).closest("tr")!;
    expect(within(ela).getByText("B better")).toBeInTheDocument();
    expect(within(ela).getByText("+0.1000")).toBeInTheDocument();

    // breakdown is collapsible
    const summary = screen.getByText(/Breakdown by language \(cer, 1 groups\)/);
    expect(summary.closest("details")).not.toHaveAttribute("open");
    await userEvent.click(summary);
    expect(summary.closest("details")).toHaveAttribute("open");
    expect(screen.getByRole("table", { name: /cer by language on strata-synth-crops-v2-r2/ })).toBeInTheDocument();

    // non-comparable reasons prominent, warnings always shown, synthetic marked
    expect(screen.getByRole("alert")).toHaveTextContent("evaluation methodology differs: decoder");
    expect(screen.getAllByText("synthetic data: says nothing about accuracy on real documents")).toHaveLength(2);
    expect(screen.getByText("reports were produced by different evaluator code versions")).toBeInTheDocument();
    expect(screen.getAllByText("synthetic data").length).toBeGreaterThanOrEqual(2);
    expect(screen.getByText("not comparable")).toBeInTheDocument();

    // only-A list
    const onlyA = screen.getByRole("table", { name: "Held-out reports of A (0.1.0+v2) with no matching report for B" });
    expect(within(onlyA).getByRole("rowheader", { name: "strata-synth-lines-en-smoke@0.1.0" })).toBeInTheDocument();
    expect(within(onlyA).getByText("cer 0.2500")).toBeInTheDocument();
    expect(screen.queryByText(/Evaluated only on B/)).toBeNull();

    // held-out reports of A; validation is admin-only (no provenance request for readonly)
    expect(screen.getByRole("table", { name: `Held-out evaluation reports of ${REC} @ 0.1.0+v2` })).toBeInTheDocument();
    expect(screen.getByText(/Validation metrics \(stored in model provenance\) requires the/)).toBeInTheDocument();
    expect(urls(f).some((u) => /\/versions\/[^/]+$/.test(u.split("?")[0]!))).toBe(false);
    expect(container.querySelector("script, img")).toBeNull();
  });

  it("re-queries when B changes and shows the single-version empty state for another family", async () => {
    const f = server("readonly", ["models:read"]);
    renderPage(f as unknown as typeof fetch);
    const b = (await screen.findByLabelText("Version B (candidate)")) as HTMLSelectElement;
    await screen.findAllByTestId("primary-verdict");
    await userEvent.selectOptions(b, "0.1.0+v1");
    await waitFor(() => expect(urls(f)).toContain(`/api/v1/models/${REC}/compare?a=0.1.0%2Bv2&b=0.1.0%2Bv1`));

    await userEvent.selectOptions(screen.getByLabelText("Model family"), DET);
    expect(await screen.findByText(/Only one version of/)).toHaveTextContent(`Only one version of ${DET} is registered: nothing to compare.`);
    expect(screen.queryByLabelText("Version B (candidate)")).toBeNull();
    expect((screen.getByLabelText("Version A (baseline)") as HTMLSelectElement).value).toBe("0.1.0+det");
    expect(await screen.findByText("No held-out evaluation report has been written for this version.")).toBeInTheDocument();
    expect(urls(f).some((u) => u.includes(`/models/${DET}/compare`))).toBe(false);
  });

  it("shows the training-time validation section to admins, labelled as not held-out", async () => {
    const f = server("admin", ["models:read", "models:provenance"]);
    renderPage(f as unknown as typeof fetch);
    expect(await screen.findByRole("heading", { level: 2, name: "Training-time validation metrics (active models)" })).toBeInTheDocument();
    expect(screen.getByText(/not/, { selector: "strong" })).toBeInTheDocument();
    expect(await screen.findByRole("table", { name: `Training-time validation metrics of ${REC} @ 0.1.0+v2` })).toBeInTheDocument();
  });
});

describe("paired statistics (report_version 2)", () => {
  it("states the paired CI in the verdict instead of the unpaired band", async () => {
    const { primaryVerdict } = await import("../pages/Evaluation");
    const base = {
      task: "recognition",
      dataset: { id: "d", version: "1", origin: "public", split: "test", split_annotations_sha256: "x", samples: 200 },
      evaluated_at: { a: null, b: null },
      comparable: true,
      reasons: [],
      warnings: [],
      metrics: [],
      breakdown: null,
    };
    const prim = {
      metric: "cer", a: 0.075, b: 0.069, delta: -0.006, higher_is_better: false, n_a: 8000, n_b: 8000, noise_95: 0.008,
      b_at_least_as_good: true, rule: "r", test: "paired_bootstrap" as const,
      paired: { delta: -0.006, ci95: [-0.0072, -0.0049] as [number, number], p_value: 0.0005, resamples: 2000, seed: 1, n: 200 },
    };
    const better = primaryVerdict({ ...base, primary: { ...prim, change: "better" } });
    expect(better).toContain("paired 95% CI");
    expect(better).toContain("excludes 0");
    const noise = primaryVerdict({
      ...base,
      primary: { ...prim, change: "within_noise", paired: { ...prim.paired, ci95: [-0.01, 0.002] as [number, number], p_value: 0.3 } },
    });
    expect(noise).toContain("contains 0");
  });
});
