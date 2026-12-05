import type { Region as StoredRegion } from "@editor/schema";
import type { Rect } from "./transform";

/** An image shown in the workspace (main view or candidate strip). */
export interface WorkspaceImage {
  id: string;
  name: string;
  /** Object URL or public URL; usable as <img src>. */
  src: string;
  element: HTMLImageElement;
  width: number;
  height: number;
}

/**
 * A user region. `rect` is in IMAGE PIXEL COORDINATES of the image it was
 * drawn on: integers, x/y = top-left pixel edge, clamped to the image bounds.
 */
export interface Region {
  id: string;
  label: string;
  imageId: string;
  rect: Rect;
  note: string;
  /** Painted mask (brush tool): the region is the union of these strokes; `rect` is their bounding box. */
  strokes?: Stroke[];
  /** The server stores this region under `label` (loaded from it, or sent and confirmed). Unsynced regions are
   * sent as `fresh`: their label came from the local counter and the server may reassign it. */
  synced?: boolean;
}

/** A brush stroke in image pixel coordinates; `r` is the brush radius in image pixels. */
export interface Stroke {
  points: [number, number][];
  r: number;
}

export type Tool = "select" | "rect" | "brush";

/** Integer bounding box of strokes (including the brush radius), clamped to the image; null if empty. */
export function strokeBounds(strokes: Stroke[], imgW: number, imgH: number): Rect | null {
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  for (const s of strokes)
    for (const [x, y] of s.points) {
      x0 = Math.min(x0, x - s.r);
      y0 = Math.min(y0, y - s.r);
      x1 = Math.max(x1, x + s.r);
      y1 = Math.max(y1, y + s.r);
    }
  const x = Math.max(0, Math.floor(x0)), y = Math.max(0, Math.floor(y0));
  const r = { x, y, w: Math.min(imgW, Math.ceil(x1)) - x, h: Math.min(imgH, Math.ceil(y1)) - y };
  return r.w > 0 && r.h > 0 ? r : null;
}

let regionCounter = 0;

/** Region labels continue from the server's counter, so R-labels are never reused across reloads. */
export function setRegionCounter(next: number) {
  regionCounter = Math.max(regionCounter, next - 1);
}

const labelNumber = (label: string) => Number(label.replace(/^R/i, "")) || 0;

/**
 * Merge the server's regions into the local list; the server's labels win. A server region the UI has not seen
 * (mark_region) is added. A local region that was never sent and holds a label the server has since given to
 * another region gets the next free label (its id, and so chips and selection, stay). Synced local regions are left
 * as they are: local edits win until they are sent. Pure (React may call it twice); returns the list unchanged
 * when nothing changed, and `next`, the counter value the labels used.
 */
export function mergeServerRegions(local: Region[], server: StoredRegion[], nextRegion: number): { regions: Region[]; next: number } {
  let next = Math.max(nextRegion, ...local.map((r) => labelNumber(r.label) + 1));
  const taken = new Set(server.map((r) => r.label.toLowerCase()));
  let changed = false;
  const regions = local.map((r) => {
    if (r.synced || !taken.has(r.label.toLowerCase())) return r;
    changed = true;
    return { ...r, label: `R${next++}` };
  });
  const have = new Set(regions.map((r) => r.label.toLowerCase()));
  for (const s of server) {
    if (have.has(s.label.toLowerCase())) continue;
    changed = true;
    regions.push({ id: `s-${s.label.toLowerCase()}`, label: s.label, imageId: s.version, rect: { x: s.x, y: s.y, w: s.w, h: s.h }, note: s.note ?? "", ...(s.strokes ? { strokes: s.strokes } : {}), synced: true });
  }
  return { regions: changed ? regions : local, next };
}

/** Labels are global (R1, R2, …) so chat references stay unambiguous. */
export function newRegion(imageId: string, rect: Rect, strokes?: Stroke[]): Region {
  regionCounter += 1;
  return { id: `r${regionCounter}`, label: `R${regionCounter}`, imageId, rect, note: "", ...(strokes ? { strokes } : {}) };
}

export function loadImageElement(src: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const el = new Image();
    el.onload = () => resolve(el);
    el.onerror = () => reject(new Error(`failed to load image ${src}`));
    el.src = src;
  });
}

/** `id` is the server's version handle (v12). */
export async function imageFromUrl(id: string, src: string, name: string): Promise<WorkspaceImage> {
  const element = await loadImageElement(src);
  return { id, name, src, element, width: element.naturalWidth, height: element.naturalHeight };
}

export function imageFiles(list: FileList | File[] | null | undefined): File[] {
  return Array.from(list ?? []).filter((f) => f.type.startsWith("image/"));
}
