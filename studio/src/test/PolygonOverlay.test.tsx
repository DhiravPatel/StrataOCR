import { describe, expect, it } from "vitest";
import { render } from "@testing-library/react";
import { PolygonOverlay, isLowConfidenceWord } from "../components/PolygonOverlay";
import type { Page } from "../api/types";
import { pageScale, scalePolygon, toSvgPoints } from "../lib/geometry";

const page: Page = {
  index: 0,
  width: 1000,
  height: 500,
  rotation_applied: 0,
  quality: { blur_variance: 1, contrast: 0.1, skew_degrees: 0 },
  text: "Hello world",
  warnings: [],
  timings_ms: {},
  error: null,
  blocks: [
    {
      id: "p0-b0",
      type: "text",
      reading_order: 0,
      polygon: [[100, 50], [900, 50], [900, 250], [100, 250]],
      lines: [
        {
          id: "p0-l0",
          polygon: [[100, 100], [600, 100], [600, 200], [100, 200]],
          text: "Hello world",
          reading_order: 0,
          script: "Latin",
          language_hints: ["en"],
          direction: "ltr",
          score: 0.9,
          low_confidence: false,
          words: [
            { polygon: [[100, 100], [300, 100], [300, 200], [100, 200]], text: "Hello", score: 0.95, detection_score: 0.9, script: "Latin" },
            { polygon: [[320, 100], [600, 100], [600, 200], [320, 200]], text: "world", score: 0.3, detection_score: 0.9, script: "Latin" },
          ],
        },
      ],
    },
  ],
};

describe("geometry", () => {
  it("scales each axis independently", () => {
    const s = pageScale(1000, 500, 500, 125);
    expect(s).toEqual({ sx: 0.5, sy: 0.25 });
    expect(scalePolygon([[100, 100], [200, 400]], s)).toEqual([[50, 25], [100, 100]]);
    expect(toSvgPoints([[1.234, 5.678]])).toBe("1.23,5.68");
  });
});

describe("PolygonOverlay", () => {
  it("maps original page pixel coordinates to the displayed (scaled) image size", () => {
    const { container } = render(
      <PolygonOverlay page={page} displayWidth={500} displayHeight={250} layers={{ blocks: true, lines: true, words: true }} lowConfidenceThreshold={0.5} />,
    );
    const svg = container.querySelector("svg")!;
    expect(svg.getAttribute("width")).toBe("500");
    expect(svg.getAttribute("height")).toBe("250");
    expect(container.querySelector('[data-kind="block"]')!.getAttribute("points")).toBe("50,25 450,25 450,125 50,125");
    expect(container.querySelector('[data-kind="line"]')!.getAttribute("points")).toBe("50,50 300,50 300,100 50,100");
    const words = container.querySelectorAll('[data-kind="word"]');
    expect(words).toHaveLength(2);
    expect(words[0]!.getAttribute("points")).toBe("50,50 150,50 150,100 50,100");
  });

  it("handles non-uniform scaling (aspect ratio not preserved)", () => {
    const { container } = render(
      <PolygonOverlay page={page} displayWidth={2000} displayHeight={250} layers={{ blocks: false, lines: true, words: false }} lowConfidenceThreshold={0.5} />,
    );
    expect(container.querySelector('[data-kind="line"]')!.getAttribute("points")).toBe("200,50 1200,50 1200,100 200,100");
    expect(container.querySelector('[data-kind="block"]')).toBeNull();
    expect(container.querySelector('[data-kind="word"]')).toBeNull();
  });

  it("highlights low-confidence words by threshold and line flag", () => {
    const { container, rerender } = render(
      <PolygonOverlay page={page} displayWidth={1000} displayHeight={500} layers={{ blocks: false, lines: false, words: true }} lowConfidenceThreshold={0.5} />,
    );
    const flags = () => [...container.querySelectorAll('[data-kind="word"]')].map((w) => w.getAttribute("data-low-confidence"));
    expect(flags()).toEqual(["false", "true"]);
    rerender(
      <PolygonOverlay page={page} displayWidth={1000} displayHeight={500} layers={{ blocks: false, lines: false, words: true }} lowConfidenceThreshold={0.99} />,
    );
    expect(flags()).toEqual(["true", "true"]);
    expect(isLowConfidenceWord(0.99, true, 0.1)).toBe(true);
  });

  it("renders OCR text as text, never as markup", () => {
    const evil: Page = JSON.parse(JSON.stringify(page));
    evil.blocks[0]!.lines[0]!.text = '<img src=x onerror="alert(1)">';
    const { container } = render(
      <PolygonOverlay page={evil} displayWidth={500} displayHeight={250} layers={{ blocks: false, lines: true, words: false }} lowConfidenceThreshold={0.5} />,
    );
    expect(container.querySelector("img")).toBeNull();
    expect(container.querySelector("title")!.textContent).toContain('<img src=x onerror="alert(1)">');
  });
});
