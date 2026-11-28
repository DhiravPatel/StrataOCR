import { useCallback, useEffect, useRef, useState, type PointerEvent as ReactPointerEvent } from "react";
import type { AnnotationContent, AnnRegion, Point, RegionLevel } from "../api/types";
import { LEVEL_STYLE, MIN_DRAW_SIDE, clampPoint, rectPolygon } from "../lib/annotation";
import { pageScale, scalePolygon, toSvgPoints } from "../lib/geometry";

const BLANK_MAX_WIDTH = 900;
const LEVEL_ORDER: Record<RegionLevel, number> = { block: 0, line: 1, word: 2 };

export interface AnnotationCanvasProps {
  content: AnnotationContent;
  /** Object URL of the server-rendered page image, or null (a blank page outline is drawn). */
  imageUrl: string | null;
  imageAlt: string;
  /** Regions to draw (e.g. filtered by level); the selected region is always drawn. */
  visible: AnnRegion[];
  selectedId: string | null;
  /** Regions to emphasise in addition to the selection (e.g. the selected table cells). */
  highlightIds?: ReadonlySet<string>;
  onSelect: (id: string | null) => void;
  readOnly: boolean;
  /** When set, dragging on the page draws a new rectangle region at this level. */
  drawLevel: RegionLevel | null;
  onDrawn: (polygon: Point[]) => void;
  onMoveVertex: (regionId: string, index: number, point: Point) => void;
}

type Drag = { kind: "draw"; start: Point; cur: Point } | { kind: "vertex"; id: string; index: number };

/**
 * Page image with an SVG overlay of annotation regions. Colour and stroke width encode the level; ignored
 * regions are dashed; the selected region is filled and gets vertex handles that can be dragged (clamped to
 * the page). Keyboard users edit the same geometry with the vertex inputs in the region panel.
 */
export function AnnotationCanvas({
  content,
  imageUrl,
  imageAlt,
  visible,
  selectedId,
  highlightIds,
  onSelect,
  readOnly,
  drawLevel,
  onDrawn,
  onMoveVertex,
}: AnnotationCanvasProps) {
  const [size, setSize] = useState({ w: 0, h: 0 });
  const [drag, setDrag] = useState<Drag | null>(null);
  const imgRef = useRef<HTMLImageElement>(null);
  const boxRef = useRef<HTMLDivElement>(null);
  const svgRef = useRef<SVGSVGElement>(null);

  const measure = useCallback(() => {
    if (imageUrl && imgRef.current) {
      setSize({ w: imgRef.current.clientWidth, h: imgRef.current.clientHeight });
    } else if (!imageUrl) {
      const w = Math.min(boxRef.current?.clientWidth || BLANK_MAX_WIDTH, BLANK_MAX_WIDTH);
      setSize({ w, h: (w * content.height) / Math.max(1, content.width) });
    }
  }, [imageUrl, content.width, content.height]);

  useEffect(() => {
    measure();
    if (typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver(() => measure());
    if (boxRef.current) ro.observe(boxRef.current);
    return () => ro.disconnect();
  }, [measure]);

  const scale = pageScale(content.width, content.height, size.w, size.h);

  /** Pointer position in page pixels, clamped to the page. */
  function toPage(e: ReactPointerEvent): Point {
    const r = svgRef.current?.getBoundingClientRect();
    if (!r || r.width === 0 || r.height === 0) return [0, 0];
    return clampPoint([((e.clientX - r.left) * content.width) / r.width, ((e.clientY - r.top) * content.height) / r.height], content.width, content.height);
  }

  function capture(e: ReactPointerEvent) {
    try {
      svgRef.current?.setPointerCapture?.(e.pointerId);
    } catch {
      /* synthetic events (tests) have no active pointer */
    }
  }

  function onPointerDown(e: ReactPointerEvent<SVGSVGElement>) {
    if (readOnly || !drawLevel || e.button !== 0) return;
    e.preventDefault();
    const p = toPage(e);
    capture(e);
    setDrag({ kind: "draw", start: p, cur: p });
  }

  function onPointerMove(e: ReactPointerEvent<SVGSVGElement>) {
    if (!drag) return;
    const p = toPage(e);
    if (drag.kind === "draw") setDrag({ ...drag, cur: p });
    else onMoveVertex(drag.id, drag.index, p);
  }

  function onPointerUp(e: ReactPointerEvent<SVGSVGElement>) {
    if (!drag) return;
    if (drag.kind === "draw") {
      const end = toPage(e);
      if (Math.abs(end[0] - drag.start[0]) >= MIN_DRAW_SIDE && Math.abs(end[1] - drag.start[1]) >= MIN_DRAW_SIDE) {
        onDrawn(rectPolygon(drag.start, end, content.width, content.height));
      }
    }
    setDrag(null);
  }

  const selected = content.regions.find((r) => r.id === selectedId) ?? null;
  const drawn = [...visible.filter((r) => r.id !== selectedId)].sort((a, b) => LEVEL_ORDER[a.level] - LEVEL_ORDER[b.level]);
  const interactive = !drawLevel;

  const overlay =
    size.w > 0 ? (
      <svg
        ref={svgRef}
        className={`absolute left-0 top-0 ${drawLevel && !readOnly ? "cursor-crosshair" : ""}`}
        style={{ touchAction: drawLevel || drag ? "none" : undefined }}
        width={size.w}
        height={size.h}
        viewBox={`0 0 ${size.w} ${size.h}`}
        role="img"
        aria-label={`Annotation overlay: ${content.regions.length} regions${drawLevel && !readOnly ? `; drag to draw a new ${drawLevel} region` : ""}`}
        data-testid="annotation-overlay"
        onPointerDown={onPointerDown}
        onPointerMove={onPointerMove}
        onPointerUp={onPointerUp}
        onPointerCancel={() => setDrag(null)}
      >
        {drawn.map((r) => {
          const st = LEVEL_STYLE[r.level];
          return (
            <polygon
              key={r.id}
              data-id={r.id}
              data-level={r.level}
              data-ignore={r.ignore ? "true" : "false"}
              points={toSvgPoints(scalePolygon(r.polygon, scale))}
              fill="transparent"
              stroke={st.color}
              strokeWidth={st.width}
              strokeDasharray={r.ignore ? "6 4" : undefined}
              className={interactive ? "cursor-pointer" : undefined}
              style={{ pointerEvents: interactive ? "visiblePainted" : "none" }}
              onClick={interactive ? () => onSelect(r.id) : undefined}
            >
              <title>{`${r.level} ${r.id}${r.ignore ? " (ignored)" : ""}${r.text ? `: ${r.text}` : ""}`}</title>
            </polygon>
          );
        })}
        {highlightIds && highlightIds.size > 0
          ? content.regions
              .filter((r) => highlightIds.has(r.id))
              .map((r) => (
                <polygon
                  key={`hl-${r.id}`}
                  data-id={r.id}
                  data-table-selected="true"
                  points={toSvgPoints(scalePolygon(r.polygon, scale))}
                  fill="rgba(234,88,12,0.18)"
                  stroke="#c2410c"
                  strokeWidth={2.5}
                  style={{ pointerEvents: "none" }}
                >
                  <title>{`Selected table cell ${r.id}`}</title>
                </polygon>
              ))
          : null}
        {selected ? (
          <polygon
            data-id={selected.id}
            data-level={selected.level}
            data-selected="true"
            data-ignore={selected.ignore ? "true" : "false"}
            points={toSvgPoints(scalePolygon(selected.polygon, scale))}
            fill="rgba(250,204,21,0.25)"
            stroke="#a16207"
            strokeWidth={3}
            strokeDasharray={selected.ignore ? "6 4" : undefined}
            style={{ pointerEvents: "none" }}
          >
            <title>{`Selected ${selected.level} ${selected.id}`}</title>
          </polygon>
        ) : null}
        {selected && !readOnly && !drawLevel
          ? scalePolygon(selected.polygon, scale).map(([x, y], i) => (
              <circle
                key={`h${i}`}
                data-testid={`vertex-handle-${i}`}
                cx={x}
                cy={y}
                r={6}
                fill="#ffffff"
                stroke="#a16207"
                strokeWidth={2}
                className="cursor-move"
                onPointerDown={(e) => {
                  if (e.button !== 0) return;
                  e.stopPropagation();
                  e.preventDefault();
                  capture(e);
                  setDrag({ kind: "vertex", id: selected.id, index: i });
                }}
              >
                <title>{`Vertex ${i + 1} of ${selected.id} (drag to move)`}</title>
              </circle>
            ))
          : null}
        {drag?.kind === "draw" ? (
          <polygon
            data-testid="draw-preview"
            points={toSvgPoints(scalePolygon(rectPolygon(drag.start, drag.cur, content.width, content.height), scale))}
            fill="rgba(37,125,224,0.12)"
            stroke="#1757ac"
            strokeWidth={2}
            strokeDasharray="4 3"
            style={{ pointerEvents: "none" }}
          />
        ) : null}
      </svg>
    ) : null;

  return (
    <div ref={boxRef} className="w-full">
      {imageUrl ? (
        <div className="relative inline-block max-w-full select-none">
          <img ref={imgRef} src={imageUrl} alt={imageAlt} className="block h-auto max-w-full" draggable={false} onLoad={measure} />
          {overlay}
        </div>
      ) : (
        <>
          <p className="mb-2 rounded bg-slate-100 p-2 text-xs text-slate-800">
            The page image could not be loaded from the server. Regions are drawn on a blank page outline of the same proportions.
          </p>
          <div className="relative select-none border border-slate-300 bg-white" style={{ width: size.w || undefined, height: size.h || undefined }}>
            {overlay}
          </div>
        </>
      )}
    </div>
  );
}
