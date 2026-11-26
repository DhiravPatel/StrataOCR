import type { Page, Point } from "../api/types";
import { blockType, blockTypeStyle } from "../lib/document";
import { pageScale, scalePolygon, toSvgPoints } from "../lib/geometry";

export interface OverlayLayers {
  blocks: boolean;
  lines: boolean;
  words: boolean;
}

export interface PolygonOverlayProps {
  page: Page;
  /** Rendered size of the page image in CSS pixels. */
  displayWidth: number;
  displayHeight: number;
  layers: OverlayLayers;
  /** Words with a recognizer score below this (or in a low_confidence line) are highlighted. */
  lowConfidenceThreshold: number;
  selectedLineId?: string | null;
  onSelectLine?: (lineId: string) => void;
  selectedBlockId?: string | null;
  /** Polygons to emphasize (e.g. a selected table cell or field source), drawn on top. */
  highlight?: { label: string; polygons: Point[][] } | null;
}

export function isLowConfidenceWord(score: number, lineLowConfidence: boolean, threshold: number): boolean {
  return lineLowConfidence || score < threshold;
}

/**
 * SVG overlay of OCR polygons. Result coordinates are original page pixels; they are scaled
 * to the displayed image size per axis (see lib/geometry.ts). Colors are paired with dash
 * patterns so layers are distinguishable without color.
 */
export function PolygonOverlay({
  page,
  displayWidth,
  displayHeight,
  layers,
  lowConfidenceThreshold,
  selectedLineId,
  onSelectLine,
  selectedBlockId,
  highlight,
}: PolygonOverlayProps) {
  const scale = pageScale(page.width, page.height, displayWidth, displayHeight);
  const wordCount = page.blocks.reduce((n, b) => n + b.lines.reduce((m, l) => m + l.words.length, 0), 0);
  return (
    <svg
      className="pointer-events-none absolute left-0 top-0"
      width={displayWidth}
      height={displayHeight}
      viewBox={`0 0 ${displayWidth} ${displayHeight}`}
      role="img"
      aria-label={`OCR overlay for page ${page.index + 1}: ${page.blocks.length} blocks, ${wordCount} words`}
      data-testid="polygon-overlay"
    >
      {layers.blocks
        ? page.blocks.map((b) => {
            const type = blockType(b);
            const style = blockTypeStyle(type);
            const figure = type === "figure";
            const selected = b.id === selectedBlockId;
            return (
              <polygon
                key={b.id}
                data-kind="block"
                data-id={b.id}
                data-block-type={type}
                points={toSvgPoints(scalePolygon(b.polygon, scale))}
                // Figure blocks carry no text: draw them as a solid outlined, lightly tinted region.
                fill={figure ? "rgba(161,98,7,0.10)" : selected ? "rgba(106,76,226,0.12)" : "none"}
                stroke={style.color}
                strokeWidth={figure || selected ? 3 : 2}
                strokeDasharray={figure ? undefined : style.dash}
              >
                <title>{`Block ${b.reading_order + 1}: ${type}${b.layout_score != null ? ` (raw score ${b.layout_score.toFixed(3)})` : ""}`}</title>
              </polygon>
            );
          })
        : null}
      {layers.lines
        ? page.blocks.flatMap((b) =>
            b.lines.map((l) => {
              const selected = l.id === selectedLineId;
              return (
                <polygon
                  key={l.id}
                  data-kind="line"
                  data-id={l.id}
                  points={toSvgPoints(scalePolygon(l.polygon, scale))}
                  fill={selected ? "rgba(37,125,224,0.18)" : "transparent"}
                  stroke={selected ? "#1757ac" : "#257de0"}
                  strokeWidth={selected ? 3 : 1.5}
                  className={onSelectLine ? "pointer-events-auto cursor-pointer" : undefined}
                  onClick={onSelectLine ? () => onSelectLine(l.id) : undefined}
                >
                  <title>{`Line ${l.reading_order + 1} (score ${l.score.toFixed(3)}): ${l.text}`}</title>
                </polygon>
              );
            }),
          )
        : null}
      {layers.words
        ? page.blocks.flatMap((b) =>
            b.lines.flatMap((l) =>
              l.words.map((w, i) => {
                const low = isLowConfidenceWord(w.score, l.low_confidence, lowConfidenceThreshold);
                return (
                  <polygon
                    key={`${l.id}-w${i}`}
                    data-kind="word"
                    data-low-confidence={low ? "true" : "false"}
                    points={toSvgPoints(scalePolygon(w.polygon, scale))}
                    fill={low ? "rgba(236,70,71,0.22)" : "none"}
                    stroke={low ? "#b91c1c" : "#008a17"}
                    strokeWidth={low ? 2 : 1}
                    strokeDasharray={low ? undefined : "3 2"}
                  >
                    <title>{`${w.text} (score ${w.score.toFixed(3)}${low ? ", low confidence" : ""})`}</title>
                  </polygon>
                );
              }),
            ),
          )
        : null}
      {highlight
        ? highlight.polygons.map((poly, i) => (
            <polygon
              key={`hl-${i}`}
              data-kind="highlight"
              points={toSvgPoints(scalePolygon(poly, scale))}
              fill="rgba(250,204,21,0.35)"
              stroke="#a16207"
              strokeWidth={3}
            >
              <title>{highlight.label}</title>
            </polygon>
          ))
        : null}
    </svg>
  );
}
