import { memo, useEffect, useMemo, useRef, useState, type DragEvent, type ReactNode } from "react";
import Konva from "konva";
import type { KonvaEventObject } from "konva/lib/Node";
import type { Box } from "konva/lib/shapes/Transformer";
import { Circle, Image as KImage, Label, Layer, Rect, Shape, Stage, Tag, Text, Transformer } from "react-konva";
import { imageFiles, strokeBounds, type Region, type Stroke, type Tool, type WorkspaceImage } from "./model";
import { RegionList, noteInputId } from "./RegionList";
import {
  NO_SMOOTHING_MIN_SCALE,
  PIXEL_GRID_MIN_SCALE,
  clampRectPosition,
  fitView,
  imageRectToScreen,
  imageToScreen,
  pixelAt,
  rectFromImagePoints,
  screenRectToImage,
  screenToImage,
  snapRect,
  visiblePixelRange,
  zoomAt,
  zoomTo,
  type Point,
  type Rect as IRect,
  type View,
} from "./transform";

export interface WorkspaceProps {
  images: WorkspaceImage[];
  currentImageId: string | null;
  regions: Region[];
  selectedRegionId: string | null;
  onSelectRegion: (id: string | null) => void;
  onCreateRegion: (imageId: string, rect: IRect, strokes?: Stroke[]) => void;
  onUpdateRegion: (id: string, patch: Partial<Pick<Region, "rect" | "note" | "strokes">>) => void;
  onDeleteRegion: (id: string) => void;
  onLoadFiles: (files: File[], append: boolean) => void;
  /** Rendered under the stage (candidate strip). */
  strip?: ReactNode;
}

/** Debug/test hook, exposed as window.__workspace. */
export interface WorkspaceDebug {
  regions(): Region[];
  view(): View;
  image(): { id: string; name: string; width: number; height: number } | null;
  imageSrc(): string | null;
  stageSize(): { width: number; height: number };
  selectedRegionId(): string | null;
  setView(v: View): void;
  screenToImage(p: Point): Point;
  imageToScreen(p: Point): Point;
}

declare global {
  interface Window {
    __workspace?: WorkspaceDebug;
  }
}

const REGION_COLOR = "#f5c542";
const SELECTED_COLOR = "#4da3ff";

function makeChecker(): HTMLCanvasElement {
  const c = document.createElement("canvas");
  c.width = c.height = 16;
  const ctx = c.getContext("2d")!;
  ctx.fillStyle = "#4a4a4a";
  ctx.fillRect(0, 0, 16, 16);
  ctx.fillStyle = "#3a3a3a";
  ctx.fillRect(0, 0, 8, 8);
  ctx.fillRect(8, 8, 8, 8);
  return c;
}

export function isTyping(target: EventTarget | null): boolean {
  const el = target as HTMLElement | null;
  if (!el) return false;
  return el.tagName === "INPUT" || el.tagName === "TEXTAREA" || el.tagName === "SELECT" || el.isContentEditable;
}

/** Megapixels, one decimal; pixel counts below 0.1 MP stay in pixels. */
const mp = (px: number) => (px >= 100_000 ? `${(px / 1_000_000).toFixed(1)} MP` : `${px.toLocaleString("en-US")} px`);

export const Workspace = memo(function Workspace(props: WorkspaceProps) {
  const { images, currentImageId, regions, selectedRegionId } = props;
  const image = images.find((i) => i.id === currentImageId) ?? null;
  const imageRegions = useMemo(() => regions.filter((r) => r.imageId === currentImageId), [regions, currentImageId]);
  const selected = imageRegions.find((r) => r.id === selectedRegionId) ?? null;

  const containerRef = useRef<HTMLDivElement>(null);
  const trRef = useRef<Konva.Transformer>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const checker = useMemo(makeChecker, []);

  const [size, setSize] = useState({ width: 0, height: 0 });
  const [view, setView] = useState<View>({ scale: 1, x: 0, y: 0 });
  const [tool, setTool] = useState<Tool>("select");
  const [shiftDown, setShiftDown] = useState(false);
  const [panning, setPanning] = useState(false);
  const [draft, setDraft] = useState<{ a: Point; b: Point } | null>(null);
  const [paint, setPaint] = useState<Stroke | null>(null);
  /** Brush radius in image pixels. */
  const [brush, setBrush] = useState(() => Number(localStorage.getItem("editor.brush")) || 12);
  const [cursor, setCursor] = useState<Point | null>(null);
  const [dropActive, setDropActive] = useState(false);

  // Latest values for window-level handlers registered once.
  const latest = useRef({ props, image, view, size, tool, shiftDown, selected, brush });
  latest.current = { props, image, view, size, tool, shiftDown, selected, brush };
  useEffect(() => localStorage.setItem("editor.brush", String(brush)), [brush]);
  const cancelGesture = useRef<(() => void) | null>(null);

  // Stage follows the pane size.
  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const ro = new ResizeObserver(([entry]) => {
      const { width, height } = entry.contentRect;
      setSize({ width: Math.floor(width), height: Math.floor(height) });
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  // Fit when a different image becomes the main view.
  const fittedFor = useRef<string | null>(null);
  useEffect(() => {
    if (!image || size.width === 0 || size.height === 0) return;
    if (fittedFor.current === image.id) return;
    fittedFor.current = image.id;
    setView(fitView(image.width, image.height, size.width, size.height));
  }, [image, size.width, size.height]);

  function fit() {
    const { image: img, size: s } = latest.current;
    if (img && s.width > 0) setView(fitView(img.width, img.height, s.width, s.height));
  }

  function actualSize() {
    const { size: s } = latest.current;
    setView((v) => zoomTo(v, { x: s.width / 2, y: s.height / 2 }, 1));
  }

  function stagePoint(e: MouseEvent): Point {
    const b = containerRef.current!.getBoundingClientRect();
    return { x: e.clientX - b.left, y: e.clientY - b.top };
  }

  // Window-level gesture helper: follows the mouse even outside the stage.
  function track(onMove: (e: MouseEvent) => void, onUp: (e: MouseEvent) => void, onCancel: () => void) {
    const up = (e: MouseEvent) => {
      cleanup();
      onUp(e);
    };
    const cleanup = () => {
      window.removeEventListener("mousemove", onMove);
      window.removeEventListener("mouseup", up);
      cancelGesture.current = null;
    };
    window.addEventListener("mousemove", onMove);
    window.addEventListener("mouseup", up);
    cancelGesture.current = () => {
      cleanup();
      onCancel();
    };
  }

  function startPan(e: MouseEvent) {
    const start = { x: e.clientX, y: e.clientY, view: latest.current.view };
    setPanning(true);
    track(
      (ev) => setView({ ...start.view, x: start.view.x + ev.clientX - start.x, y: start.view.y + ev.clientY - start.y }),
      () => setPanning(false),
      () => setPanning(false),
    );
  }

  function startDraw(e: MouseEvent) {
    const img = latest.current.image;
    if (!img) return;
    const toImage = (ev: MouseEvent) => screenToImage(latest.current.view, stagePoint(ev));
    const a = toImage(e);
    setDraft({ a, b: a });
    track(
      (ev) => setDraft({ a, b: toImage(ev) }),
      (ev) => {
        setDraft(null);
        const r = rectFromImagePoints(a, toImage(ev), img.width, img.height);
        if (r) latest.current.props.onCreateRegion(img.id, r);
      },
      () => setDraft(null),
    );
  }

  /** Brush: a drag paints one stroke. It is added to the selected painted region, or starts a new region. */
  function startPaint(e: MouseEvent, target: Region | null) {
    const img = latest.current.image;
    if (!img) return;
    const r = latest.current.brush;
    const at = (ev: MouseEvent): [number, number] => {
      const p = screenToImage(latest.current.view, stagePoint(ev));
      return [Math.round(Math.min(img.width, Math.max(0, p.x)) * 2) / 2, Math.round(Math.min(img.height, Math.max(0, p.y)) * 2) / 2];
    };
    const points: [number, number][] = [at(e)];
    setPaint({ points: [...points], r });
    track(
      (ev) => {
        const p = at(ev);
        const last = points[points.length - 1]!;
        if (Math.hypot(p[0] - last[0], p[1] - last[1]) < Math.max(1, r / 4)) return;
        points.push(p);
        setPaint({ points: [...points], r });
      },
      () => {
        setPaint(null);
        const stroke = { points, r };
        const strokes = target ? [...target.strokes!, stroke] : [stroke];
        const rect = strokeBounds(strokes, img.width, img.height);
        if (!rect) return;
        if (target) latest.current.props.onUpdateRegion(target.id, { strokes, rect });
        else latest.current.props.onCreateRegion(img.id, rect, strokes);
      },
      () => setPaint(null),
    );
  }

  function onStageMouseDown(e: KonvaEventObject<MouseEvent>) {
    const evt = e.evt;
    if (evt.button === 1 || (evt.button === 0 && evt.shiftKey)) {
      evt.preventDefault();
      startPan(evt);
      return;
    }
    if (evt.button !== 0) return;
    const t = e.target;
    if (tool === "brush" && image) {
      startPaint(evt, selected?.strokes ? selected : null);
      return;
    }
    if (t.hasName("region") || t.getParent() instanceof Konva.Transformer) return;
    props.onSelectRegion(null);
    if (tool === "rect" && image) startDraw(evt);
    else if (tool === "select") startPan(evt); // Select tool: drag on the image or empty canvas pans

  }

  function onWheel(e: KonvaEventObject<WheelEvent>) {
    e.evt.preventDefault();
    const stage = e.target.getStage();
    const p = stage?.getPointerPosition();
    if (!p) return;
    const { deltaY, deltaMode, ctrlKey } = e.evt;
    const lines = deltaMode === 1 ? deltaY * 33 : deltaY;
    const factor = Math.exp(-lines * (ctrlKey ? 0.01 : 0.0015));
    setView((v) => zoomAt(v, p, factor));
  }

  // Keyboard shortcuts.
  useEffect(() => {
    function onKeyDown(e: KeyboardEvent) {
      if (isTyping(e.target)) return;
      const { props: p, selected: sel } = latest.current;
      // Ctrl+Z on a painted region: remove its last stroke (the region goes when none is left).
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z" && sel?.strokes && latest.current.image) {
        e.preventDefault();
        const strokes = sel.strokes.slice(0, -1);
        const rect = strokeBounds(strokes, latest.current.image.width, latest.current.image.height);
        if (rect) p.onUpdateRegion(sel.id, { strokes, rect });
        else p.onDeleteRegion(sel.id);
        return;
      }
      if (e.ctrlKey || e.metaKey || e.altKey) return;
      switch (e.key) {
        case "Shift":
          setShiftDown(true);
          break;
        case "f":
        case "F":
          fit();
          break;
        case "1":
          actualSize();
          break;
        case "r":
        case "R":
          setTool("rect");
          break;
        case "v":
        case "V":
          setTool("select");
          break;
        case "b":
        case "B":
          setTool("brush");
          break;
        case "[":
          setBrush((b) => Math.max(1, Math.round(b / 1.25)));
          break;
        case "]":
          setBrush((b) => Math.min(256, Math.max(b + 1, Math.round(b * 1.25))));
          break;
        case "Delete":
        case "Backspace":
          if (sel) {
            e.preventDefault();
            p.onDeleteRegion(sel.id);
          }
          break;
        case "Escape":
          if (cancelGesture.current) cancelGesture.current();
          else p.onSelectRegion(null);
          break;
      }
    }
    function onKeyUp(e: KeyboardEvent) {
      if (e.key === "Shift") setShiftDown(false);
    }
    function onBlur() {
      setShiftDown(false);
    }
    window.addEventListener("keydown", onKeyDown);
    window.addEventListener("keyup", onKeyUp);
    window.addEventListener("blur", onBlur);
    return () => {
      window.removeEventListener("keydown", onKeyDown);
      window.removeEventListener("keyup", onKeyUp);
      window.removeEventListener("blur", onBlur);
    };
  }, []);

  // Attach the transformer to the selected region.
  useEffect(() => {
    const tr = trRef.current;
    if (!tr) return;
    const node = selected && !selected.strokes ? tr.getLayer()?.findOne(`#${selected.id}`) : undefined;
    tr.nodes(node ? [node] : []);
    tr.getLayer()?.batchDraw();
  }, [selected?.id, image?.id, size.width > 0]);

  // Debug hook for tests and the console.
  useEffect(() => {
    window.__workspace = {
      regions: () => latest.current.props.regions.map((r) => ({ ...r, rect: { ...r.rect } })),
      view: () => ({ ...latest.current.view }),
      image: () => {
        const img = latest.current.image;
        return img ? { id: img.id, name: img.name, width: img.width, height: img.height } : null;
      },
      imageSrc: () => latest.current.image?.src ?? null,
      stageSize: () => ({ ...latest.current.size }),
      selectedRegionId: () => latest.current.props.selectedRegionId,
      setView: (v) => setView(v),
      screenToImage: (p) => screenToImage(latest.current.view, p),
      imageToScreen: (p) => imageToScreen(latest.current.view, p),
    };
    return () => {
      delete window.__workspace;
    };
  }, []);

  function regionBoundBox(oldBox: Box, newBox: Box): Box {
    const img = latest.current.image;
    if (!img) return oldBox;
    const v = latest.current.view;
    const a = screenToImage(v, { x: newBox.x, y: newBox.y });
    const b = screenToImage(v, { x: newBox.x + newBox.width, y: newBox.y + newBox.height });
    const r = rectFromImagePoints(a, b, img.width, img.height);
    if (!r) return oldBox;
    const s = imageRectToScreen(v, r);
    return { x: s.x, y: s.y, width: s.w, height: s.h, rotation: 0 };
  }

  function onRegionMoved(region: Region, node: Konva.Node) {
    if (!image) return;
    const p = screenToImage(view, { x: node.x(), y: node.y() });
    const clamped = clampRectPosition({ x: p.x, y: p.y, w: region.rect.w, h: region.rect.h }, image.width, image.height);
    if (clamped.x === region.rect.x && clamped.y === region.rect.y) return;
    const dx = clamped.x - region.rect.x, dy = clamped.y - region.rect.y;
    if (region.strokes) {
      const strokes = region.strokes.map((s) => ({ r: s.r, points: s.points.map(([x, y]) => [x + dx, y + dy] as [number, number]) }));
      const rect = strokeBounds(strokes, image.width, image.height) ?? clamped;
      props.onUpdateRegion(region.id, { rect, strokes });
    } else {
      props.onUpdateRegion(region.id, { rect: clamped });
    }
  }

  function onRegionTransformed(region: Region, node: Konva.Node) {
    if (!image) return;
    const w = node.width() * node.scaleX();
    const h = node.height() * node.scaleY();
    node.setAttrs({ scaleX: 1, scaleY: 1, width: w, height: h });
    const rect = snapRect(screenRectToImage(view, { x: node.x(), y: node.y(), w, h }), image.width, image.height);
    if (rect) props.onUpdateRegion(region.id, { rect });
  }

  function onDrop(e: DragEvent<HTMLDivElement>) {
    e.preventDefault();
    setDropActive(false);
    const files = imageFiles(e.dataTransfer.files);
    if (files.length) props.onLoadFiles(files, e.shiftKey);
  }

  // Pixel grid lines for the visible part of the image.
  const showGrid = image !== null && view.scale >= PIXEL_GRID_MIN_SCALE;
  const drawGrid = (ctx: Konva.Context, shape: Konva.Shape) => {
    if (!image) return;
    const { x0, y0, x1, y1 } = visiblePixelRange(view, size.width, size.height, image.width, image.height);
    if (x0 >= x1 || y0 >= y1) return;
    const top = view.y + y0 * view.scale;
    const bottom = view.y + y1 * view.scale;
    const left = view.x + x0 * view.scale;
    const right = view.x + x1 * view.scale;
    ctx.beginPath();
    for (let i = x0; i <= x1; i++) {
      const x = Math.round(view.x + i * view.scale) + 0.5;
      ctx.moveTo(x, top);
      ctx.lineTo(x, bottom);
    }
    for (let j = y0; j <= y1; j++) {
      const y = Math.round(view.y + j * view.scale) + 0.5;
      ctx.moveTo(left, y);
      ctx.lineTo(right, y);
    }
    ctx.strokeShape(shape);
  };

  const imageScreen = image ? imageRectToScreen(view, { x: 0, y: 0, w: image.width, h: image.height }) : null;
  const draftRect = draft && image ? rectFromImagePoints(draft.a, draft.b, image.width, image.height) : null;
  const draftScreen = draftRect ? imageRectToScreen(view, draftRect) : null;
  const cursorStyle = panning ? "grabbing" : shiftDown || tool === "select" ? "grab" : tool === "brush" ? "none" : "crosshair";
  const maskCanvasRef = useRef<HTMLCanvasElement | null>(null);
  // Painted masks: strokes drawn opaque offscreen, then composited once at partial opacity (no darker overlaps).
  const masks = image ? imageRegions.filter((r) => r.strokes) : [];
  const drawMasks = (ctx: Konva.Context) => {
    const list: { stroke: Stroke; color: string }[] = masks.flatMap((r) => r.strokes!.map((stroke) => ({ stroke, color: r.id === selectedRegionId ? SELECTED_COLOR : REGION_COLOR })));
    if (paint) list.push({ stroke: paint, color: selected?.strokes ? SELECTED_COLOR : REGION_COLOR });
    if (!list.length) return;
    // Offscreen at device resolution; drawn back in stage (CSS) pixels through Konva's own transform, which
    // includes the device pixel ratio (resetting it put the mask at 1/dpr of its position on scaled displays).
    const dpr = Konva.pixelRatio || 1;
    const targetW = Math.max(1, Math.ceil(size.width * dpr));
    const targetH = Math.max(1, Math.ceil(size.height * dpr));
    let off = maskCanvasRef.current;
    if (!off) {
      off = document.createElement("canvas");
      maskCanvasRef.current = off;
    }
    if (off.width !== targetW || off.height !== targetH) {
      off.width = targetW;
      off.height = targetH;
    }
    const o = off.getContext("2d")!;
    o.setTransform(1, 0, 0, 1, 0, 0);
    o.clearRect(0, 0, off.width, off.height);
    o.scale(dpr, dpr);
    o.lineCap = o.lineJoin = "round";
    for (const { stroke, color } of list) {
      o.strokeStyle = color;
      o.lineWidth = 2 * stroke.r * view.scale;
      o.beginPath();
      stroke.points.forEach(([x, y], i) => {
        const s = imageToScreen(view, { x, y });
        if (i === 0) o.moveTo(s.x, s.y);
        else o.lineTo(s.x, s.y);
      });
      if (stroke.points.length === 1) o.lineTo(imageToScreen(view, { x: stroke.points[0]![0], y: stroke.points[0]![1] }).x + 0.01, imageToScreen(view, { x: stroke.points[0]![0], y: stroke.points[0]![1] }).y);
      o.stroke();
    }
    const c = ctx._context;
    c.save();
    c.globalAlpha = 0.4;
    c.drawImage(off, 0, 0, off.width, off.height, 0, 0, size.width, size.height);
    c.restore();
  };
  const cursorPixel = cursor ? pixelAt(view, cursor) : null;
  const cursorInside =
    cursorPixel && image ? cursorPixel.x >= 0 && cursorPixel.y >= 0 && cursorPixel.x < image.width && cursorPixel.y < image.height : false;

  return (
    <section
      className={`workspace${dropActive ? " workspace-drop" : ""}`}
      aria-label="Workspace"
      onDragOver={(e) => {
        e.preventDefault();
        e.dataTransfer.dropEffect = "copy";
        setDropActive(true);
      }}
      onDragLeave={(e) => {
        if (!e.currentTarget.contains(e.relatedTarget as Node | null)) setDropActive(false);
      }}
      onDrop={onDrop}
    >
      <div className="toolbar" role="toolbar">
        <button type="button" onClick={() => fileInputRef.current?.click()}>
          Open…
        </button>
        <input
          ref={fileInputRef}
          type="file"
          accept="image/*"
          multiple
          hidden
          onChange={(e) => {
            const files = imageFiles(e.target.files);
            if (files.length) props.onLoadFiles(files, false);
            e.target.value = "";
          }}
        />
        {image && (
          <a className="button" href={image.src} download={`${image.id}.png`} title="Save the current image at full resolution">
            Save
          </a>
        )}
        <span className="sep" />
        <button type="button" className={tool === "select" ? "active" : ""} onClick={() => setTool("select")} title="Select (V): click a box to select, move or resize it; drag elsewhere to pan">
          Select <kbd>V</kbd>
        </button>
        <button type="button" className={tool === "rect" ? "active" : ""} onClick={() => setTool("rect")} title="Region (R): drag to draw a box around what should change">
          Region <kbd>R</kbd>
        </button>
        <button type="button" className={tool === "brush" ? "active" : ""} onClick={() => setTool("brush")} title="Brush (B): paint over what should change. A stroke adds to the selected painted region, otherwise starts a new one. [ ] size, Ctrl+Z removes the last stroke">
          Brush <kbd>B</kbd>
        </button>
        {tool === "brush" && (
          <label className="brush-size" title="Brush radius in image pixels ([ and ])">
            <input type="range" min={1} max={128} value={brush} onChange={(e) => setBrush(Number(e.target.value))} data-testid="brush-size" />
            {brush}px
          </label>
        )}
        <span className="sep" />
        <button type="button" onClick={fit} title="Fit to view (F)">
          Fit <kbd>F</kbd>
        </button>
        <button type="button" onClick={actualSize} title="100% (1)">
          100% <kbd>1</kbd>
        </button>
        <span className="zoom" data-testid="zoom">
          {Math.round(view.scale * 100)}%
        </span>
        <span className="toolbar-hint">Wheel: zoom · drag (Select) / Shift+drag / middle-drag: pan · Del: delete region</span>
      </div>

      <div className="stage-wrap">
        <div
          ref={containerRef}
          className="stage"
          data-testid="stage"
          style={{ cursor: cursorStyle }}
          onMouseMove={(e) => {
            const b = e.currentTarget.getBoundingClientRect();
            setCursor({ x: e.clientX - b.left, y: e.clientY - b.top });
          }}
          onMouseLeave={() => setCursor(null)}
          onMouseDown={() => {
            // The canvas is not focusable; release text inputs so shortcuts work again.
            if (isTyping(document.activeElement)) (document.activeElement as HTMLElement).blur();
          }}
          onAuxClick={(e) => e.preventDefault()}
          onContextMenu={(e) => e.preventDefault()}
        >
          {size.width > 0 && size.height > 0 && (
            <Stage width={size.width} height={size.height} onMouseDown={onStageMouseDown} onWheel={onWheel}>
              <Layer listening={false} imageSmoothingEnabled={view.scale < NO_SMOOTHING_MIN_SCALE}>
                {image && imageScreen && (
                  <>
                    <Rect
                      x={imageScreen.x}
                      y={imageScreen.y}
                      width={imageScreen.w}
                      height={imageScreen.h}
                      fillPatternImage={checker as unknown as HTMLImageElement}
                      fillPatternRepeat="repeat"
                    />
                    <KImage image={image.element} x={imageScreen.x} y={imageScreen.y} width={imageScreen.w} height={imageScreen.h} />
                    {showGrid && <Shape sceneFunc={drawGrid} stroke="rgba(255,255,255,0.18)" strokeWidth={1} />}
                  </>
                )}
              </Layer>
              <Layer listening={false}>
                <Shape sceneFunc={drawMasks} />
                {tool === "brush" && cursor && image && !panning && (
                  <Circle x={cursor.x} y={cursor.y} radius={Math.max(1, brush * view.scale)} stroke="#fff" strokeWidth={1} shadowColor="#000" shadowBlur={2} shadowOpacity={0.9} />
                )}
              </Layer>
              <Layer>
                {image &&
                  imageRegions.map((r) => {
                    const s = imageRectToScreen(view, r.rect);
                    const isSel = r.id === selectedRegionId;
                    const color = isSel ? SELECTED_COLOR : REGION_COLOR;
                    return (
                      <Rect
                        key={r.id}
                        id={r.id}
                        name="region"
                        x={s.x}
                        y={s.y}
                        width={s.w}
                        height={s.h}
                        stroke={color}
                        strokeWidth={r.strokes ? 1 : isSel ? 2 : 1.5}
                        dash={r.strokes ? [4, 4] : undefined}
                        fill={r.strokes ? "rgba(0,0,0,0.001)" : isSel ? "rgba(77,163,255,0.12)" : "rgba(245,197,66,0.10)"}
                        listening={tool !== "brush"}
                        draggable={!shiftDown}
                        dragBoundFunc={(pos) => {
                          const v = latest.current.view;
                          const p = screenToImage(v, pos);
                          const c = clampRectPosition({ x: p.x, y: p.y, w: r.rect.w, h: r.rect.h }, image.width, image.height);
                          return imageToScreen(v, c);
                        }}
                        onMouseDown={(e) => {
                          if (e.evt.button === 0 && !shiftDown) props.onSelectRegion(r.id);
                        }}
                        onDragMove={(e) => onRegionMoved(r, e.target)}
                        onDragEnd={(e) => onRegionMoved(r, e.target)}
                        onTransform={(e) => onRegionTransformed(r, e.target)}
                        onTransformEnd={(e) => onRegionTransformed(r, e.target)}
                        onDblClick={() => document.getElementById(noteInputId(r.id))?.focus()}
                      />
                    );
                  })}
                {image &&
                  imageRegions.map((r) => {
                    const s = imageRectToScreen(view, r.rect);
                    const isSel = r.id === selectedRegionId;
                    const inside = s.y < 20;
                    const text = r.note ? `${r.label} · ${r.note.length > 28 ? r.note.slice(0, 27) + "…" : r.note}` : r.label;
                    return (
                      <Label key={`label-${r.id}`} x={s.x} y={inside ? s.y + 2 : s.y - 20} listening={false}>
                        <Tag fill={isSel ? SELECTED_COLOR : REGION_COLOR} cornerRadius={3} />
                        <Text text={text} fontSize={12} fontStyle="bold" padding={4} fill="#111" />
                      </Label>
                    );
                  })}
                {draftScreen && (
                  <Rect
                    x={draftScreen.x}
                    y={draftScreen.y}
                    width={draftScreen.w}
                    height={draftScreen.h}
                    stroke={REGION_COLOR}
                    strokeWidth={1.5}
                    dash={[6, 4]}
                    listening={false}
                  />
                )}
                <Transformer
                  ref={trRef}
                  rotateEnabled={false}
                  flipEnabled={false}
                  keepRatio={false}
                  ignoreStroke
                  anchorSize={8}
                  anchorStroke={SELECTED_COLOR}
                  borderStroke={SELECTED_COLOR}
                  borderDash={[4, 3]}
                  boundBoxFunc={regionBoundBox}
                />
              </Layer>
            </Stage>
          )}
          {!image && <div className="stage-empty">Open, drop or paste an image to start.</div>}
        </div>
        <RegionList
          regions={imageRegions}
          selectedId={selectedRegionId}
          onSelect={props.onSelectRegion}
          onNoteChange={(id, note) => props.onUpdateRegion(id, { note })}
          onDelete={props.onDeleteRegion}
        />
      </div>

      {props.strip}

      <div className="statusbar" data-testid="statusbar">
        <span data-testid="status-cursor">
          Cursor: {cursorPixel && image ? `${cursorPixel.x}, ${cursorPixel.y} px${cursorInside ? "" : " (outside)"}` : "—"}
        </span>
        <span>Zoom: {Math.round(view.scale * 1000) / 10}%</span>
        <span>{image ? `Image: ${image.width}×${image.height} (${mp(image.width * image.height)})` : "No image"}</span>
        <span data-testid="status-region">
          {selected
            ? `${selected.label}${selected.strokes ? ` (painted, ${selected.strokes.length} stroke${selected.strokes.length > 1 ? "s" : ""})` : ""}: x=${selected.rect.x} y=${selected.rect.y} w=${selected.rect.w} h=${selected.rect.h} · ${mp(selected.rect.w * selected.rect.h)}${image ? ` (${((100 * selected.rect.w * selected.rect.h) / (image.width * image.height)).toFixed(1)}% of image)` : ""}`
            : "No region selected"}
        </span>
        <span className="status-tool">Tool: {tool === "rect" ? "Region (R)" : tool === "brush" ? `Brush (B) r=${brush}px` : "Select (V)"}</span>
      </div>
    </section>
  );
});
