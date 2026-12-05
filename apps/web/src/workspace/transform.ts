// Pure image <-> screen coordinate math for the workspace.
//
// Convention: a View maps image pixel space to screen (stage) space as
//   screen = image * scale + (x, y)
// Image space has its origin at the top-left corner of pixel (0, 0); pixel
// (i, j) covers [i, i+1) x [j, j+1). Region rects are integer pixel-edge
// rects in image space: { x, y, w, h } with 0 <= x, x + w <= imageWidth.

export interface Point {
  x: number;
  y: number;
}

export interface Rect {
  x: number;
  y: number;
  w: number;
  h: number;
}

export interface View {
  scale: number;
  x: number;
  y: number;
}

export const MIN_SCALE = 0.05;
export const MAX_SCALE = 32;
/** Zoom level from which the pixel grid is drawn. */
export const PIXEL_GRID_MIN_SCALE = 4;
/** Zoom level from which image smoothing is disabled. */
export const NO_SMOOTHING_MIN_SCALE = 2;

export function clampScale(scale: number, min = MIN_SCALE, max = MAX_SCALE): number {
  return Math.min(max, Math.max(min, scale));
}

export function screenToImage(view: View, p: Point): Point {
  return { x: (p.x - view.x) / view.scale, y: (p.y - view.y) / view.scale };
}

export function imageToScreen(view: View, p: Point): Point {
  return { x: p.x * view.scale + view.x, y: p.y * view.scale + view.y };
}

export function imageRectToScreen(view: View, r: Rect): Rect {
  const p = imageToScreen(view, r);
  return { x: p.x, y: p.y, w: r.w * view.scale, h: r.h * view.scale };
}

/** Continuous (unrounded) conversion of a screen rect into image space. */
export function screenRectToImage(view: View, r: Rect): Rect {
  const p = screenToImage(view, r);
  return { x: p.x, y: p.y, w: r.w / view.scale, h: r.h / view.scale };
}

/** The integer pixel under a screen point (may lie outside the image). */
export function pixelAt(view: View, p: Point): Point {
  const q = screenToImage(view, p);
  return { x: Math.floor(q.x), y: Math.floor(q.y) };
}

/**
 * Scale the view to `scale` (clamped) while keeping the image point under
 * `anchor` (screen coordinates) fixed on screen.
 */
export function zoomTo(view: View, anchor: Point, scale: number, min = MIN_SCALE, max = MAX_SCALE): View {
  const s = clampScale(scale, min, max);
  const img = screenToImage(view, anchor);
  return { scale: s, x: anchor.x - img.x * s, y: anchor.y - img.y * s };
}

/** Multiply the zoom by `factor` around `anchor` (screen coordinates). */
export function zoomAt(view: View, anchor: Point, factor: number, min = MIN_SCALE, max = MAX_SCALE): View {
  return zoomTo(view, anchor, view.scale * factor, min, max);
}

export function panBy(view: View, dx: number, dy: number): View {
  return { scale: view.scale, x: view.x + dx, y: view.y + dy };
}

/** Fit and centre an image of imgW x imgH into a viewport of viewW x viewH. */
export function fitView(
  imgW: number,
  imgH: number,
  viewW: number,
  viewH: number,
  padding = 24,
  min = MIN_SCALE,
  max = MAX_SCALE,
): View {
  const availW = Math.max(1, viewW - 2 * padding);
  const availH = Math.max(1, viewH - 2 * padding);
  const scale = clampScale(Math.min(availW / imgW, availH / imgH), min, max);
  return { scale, x: (viewW - imgW * scale) / 2, y: (viewH - imgH * scale) / 2 };
}

function clamp(v: number, lo: number, hi: number): number {
  return Math.min(hi, Math.max(lo, v));
}

/**
 * Snap a continuous image-space box (given by two corners) to integer pixel
 * edges by rounding, clamp it to the image bounds, and return null when the
 * result is empty (less than 1 px in either dimension).
 */
export function rectFromImagePoints(a: Point, b: Point, imgW: number, imgH: number): Rect | null {
  const x0 = clamp(Math.round(Math.min(a.x, b.x)), 0, imgW);
  const x1 = clamp(Math.round(Math.max(a.x, b.x)), 0, imgW);
  const y0 = clamp(Math.round(Math.min(a.y, b.y)), 0, imgH);
  const y1 = clamp(Math.round(Math.max(a.y, b.y)), 0, imgH);
  if (x1 - x0 < 1 || y1 - y0 < 1) return null;
  return { x: x0, y: y0, w: x1 - x0, h: y1 - y0 };
}

/** Snap a continuous image-space rect to pixel edges and clamp it (resize). */
export function snapRect(r: Rect, imgW: number, imgH: number): Rect | null {
  return rectFromImagePoints({ x: r.x, y: r.y }, { x: r.x + r.w, y: r.y + r.h }, imgW, imgH);
}

/**
 * Move a rect to the (rounded) position x, y while keeping its size and
 * keeping it inside the image (move). Sizes larger than the image are
 * clipped to the image.
 */
export function clampRectPosition(r: Rect, imgW: number, imgH: number): Rect {
  const w = clamp(Math.round(r.w), 1, imgW);
  const h = clamp(Math.round(r.h), 1, imgH);
  return {
    x: clamp(Math.round(r.x), 0, imgW - w),
    y: clamp(Math.round(r.y), 0, imgH - h),
    w,
    h,
  };
}

/**
 * Range of image pixel columns/rows (half-open [x0, x1) x [y0, y1)) that are
 * at least partly visible in a viewport of viewW x viewH. Empty when x0 >= x1.
 */
export function visiblePixelRange(
  view: View,
  viewW: number,
  viewH: number,
  imgW: number,
  imgH: number,
): { x0: number; y0: number; x1: number; y1: number } {
  const tl = screenToImage(view, { x: 0, y: 0 });
  const br = screenToImage(view, { x: viewW, y: viewH });
  return {
    x0: clamp(Math.floor(tl.x), 0, imgW),
    y0: clamp(Math.floor(tl.y), 0, imgH),
    x1: clamp(Math.ceil(br.x), 0, imgW),
    y1: clamp(Math.ceil(br.y), 0, imgH),
  };
}
