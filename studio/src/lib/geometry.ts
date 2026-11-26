import type { Point } from "../api/types";

export interface Scale {
  sx: number;
  sy: number;
}

/**
 * Scale factors from original page pixels (OCRResult coordinates) to displayed pixels.
 * Polygons in the result are in the original page's pixel space (origin top-left), so a page
 * shown at a different size must be scaled independently on each axis.
 */
export function pageScale(pageWidth: number, pageHeight: number, displayWidth: number, displayHeight: number): Scale {
  if (pageWidth <= 0 || pageHeight <= 0) return { sx: 1, sy: 1 };
  return { sx: displayWidth / pageWidth, sy: displayHeight / pageHeight };
}

export function scalePolygon(polygon: Point[], scale: Scale): Point[] {
  return polygon.map(([x, y]) => [x * scale.sx, y * scale.sy]);
}

/** SVG `points` attribute value, rounded to 0.01px. */
export function toSvgPoints(polygon: Point[]): string {
  return polygon.map(([x, y]) => `${round2(x)},${round2(y)}`).join(" ");
}

function round2(v: number): number {
  return Math.round(v * 100) / 100;
}
