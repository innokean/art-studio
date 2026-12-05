import sharp from "sharp";
import { blendPatch, weightMap, type BlendOptions, type BlendStats, type Shape } from "./blend.ts";
import { rasterToPng, resizeBilinear, toRaster, type Raster, type Rect } from "./pixels.ts";
import { pyJson } from "./formats.ts";
/** The geometry and note of a region (studio regions and job regions both fit). */
export interface EditRegion {
  x: number;
  y: number;
  w: number;
  h: number;
  note?: string;
  strokes?: { points: [number, number][]; r: number }[];
}
type RegionInput = EditRegion;

/**
 * Direct region edit (pre-agent): the user's boxes are the targets, a padded context crop around them is
 * rendered at the model's pixel budget (recipe `max_pixels`, ~4 MP) so small details (hands, a hat) get the
 * model's full resolution, and the result is composited back only inside the boxes with a feathered edge.
 * Everything outside box + feather stays byte-identical to the source.
 */

/** Default budget for recipes without `max_pixels` (the historical ~1 MP edit resolution). */
export const DEFAULT_PIXELS = 1024 * 1024;
const MAX_UPSCALE = 4;

export interface EditPlan {
  /** Crop of the source sent to the model, in source pixels. */
  context: Rect;
  /** Model resolution (multiples of 16). */
  width: number;
  height: number;
  /** Regions relative to the context crop, in source pixels. */
  local: Rect[];
}

const round16 = (v: number) => Math.max(256, Math.round(v / 16) * 16);

/**
 * Budget `pixels` (the recipe's `max_pixels`) is the resolution the model is asked for: the context crop is
 * resized to at most that many pixels (at most 4× upscaled, so small regions get the model's full resolution).
 */
/** Pixel budget for an edit's render: the conditioner encodes the context plus every
 * reference image (a 4 MP context plus 4 refs crashed sd-server's vision encoder —
 * CUDA "MUL_MAT failed: invalid argument", reproducibly), so the refs eat into the
 * recipe's pixel budget. The context keeps at least the default canvas. */
export function editPixelBudget(maxPixels: number, refs: number): number {
  return Math.max(DEFAULT_PIXELS, maxPixels - refs * DEFAULT_PIXELS);
}

export function planEdit(imgW: number, imgH: number, regions: RegionInput[], pixels: number = DEFAULT_PIXELS): EditPlan {
  let context: Rect;
  if (regions.length === 0) {
    context = { x: 0, y: 0, w: imgW, h: imgH };
  } else {
    const x0 = Math.min(...regions.map((r) => r.x));
    const y0 = Math.min(...regions.map((r) => r.y));
    const x1 = Math.max(...regions.map((r) => r.x + r.w));
    const y1 = Math.max(...regions.map((r) => r.y + r.h));
    // Context: the union plus 35% of its longer side (at least 48 px) on every side, clamped to the image.
    const pad = Math.max(48, Math.round(0.35 * Math.max(x1 - x0, y1 - y0)));
    const cx0 = Math.max(0, x0 - pad);
    const cy0 = Math.max(0, y0 - pad);
    context = { x: cx0, y: cy0, w: Math.min(imgW, x1 + pad) - cx0, h: Math.min(imgH, y1 + pad) - cy0 };
  }
  const s = Math.min(MAX_UPSCALE, Math.sqrt(pixels / (context.w * context.h)));
  return {
    context,
    width: round16(context.w * s),
    height: round16(context.h * s),
    local: regions.map((r) => ({ x: r.x - context.x, y: r.y - context.y, w: r.w, h: r.h })),
  };
}

/** FLUX.3 element-table box: [y_min, x_min, y_max, x_max] on a 0–1000 grid of the image the model sees. */
export function toFluxBox(r: Rect, w: number, h: number): [number, number, number, number] {
  const g = (v: number, size: number) => Math.round((v / size) * 1000);
  return [g(r.y, h), g(r.x, w), g(r.y + r.h, h), g(r.x + r.w, w)];
}

/** The text of a plain edit prompt (the studio's wording; backend jobs bring their own, spec §6.5). */
export interface EditTemplates {
  /** Appended to the instruction. */
  keep: string;
  /** FLUX.3 boxed edits: follows the cited regions. */
  keepBoxed: string;
  /** Reference order, with {items}. */
  refOrder: string;
  /** One reference, with {ordinal}. */
  refItem: string;
}

export const STUDIO_EDIT_TEMPLATES: EditTemplates = {
  keep: "Keep everything else exactly unchanged: the same art style, rendering, lighting, colours, textures and fine details.",
  keepBoxed: "everything else stays identical to the source, with the same style, lighting and detail.",
  refOrder: "The first image is the image being edited; {items}.",
  refItem: "the {ordinal} image is a reference",
};

/** Ordinals for every input a recipe takes (max_input_images is at most 10 today). */
export const ORDINALS = ["first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth", "eleventh", "twelfth"];

/** `refCount` reference images follow the edited image (the instruction refers to them as "the second image", ...). */
export function buildPrompt(model: string, instruction: string, regions: RegionInput[], plan: EditPlan, refCount = 0, t: EditTemplates = STUDIO_EDIT_TEMPLATES): string {
  const sentence = (s: string) => s.trim().replace(/[.\s]+$/, "");
  const order = refCount
    ? ` ${t.refOrder.replace("{items}", Array.from({ length: refCount }, (_, i) => t.refItem.replace("{ordinal}", ORDINALS[i + 1] ?? `${i + 2}th`)).join(", "))}`
    : "";
  const text = [instruction, ...regions.map((r) => r.note ?? "")].map(sentence).filter(Boolean).join(". ");
  if (model !== "flux3-klein" || regions.length === 0) return `${text}. ${t.keep}${order}`;
  // FLUX.3 klein was trained on an instruction paragraph plus an element table (pup system prompt i2i_bbox).
  const rows = fluxRows(instruction, regions, plan);
  const cites = rows.map((r) => `<${r.id}>`).join(" and ");
  return `${sentence(instruction) || "Edit"} in ${cites}; ${t.keepBoxed}${order} ${pyJson(rows)}`;
}

/** FLUX.3 element-table rows for the regions: same box in source (ref_image_0) and target. */
export function fluxRows(instruction: string, regions: RegionInput[], plan: EditPlan) {
  return plan.local.map((r, i) => {
    const box = toFluxBox(r, plan.context.w, plan.context.h);
    return { id: `region_${i + 1}`, from: "ref_image_0", src_bbox: box, tgt_bbox: box, desc: regions[i]!.note?.trim() || instruction.trim() };
  });
}

/** Crop the context and resize it to the model resolution. */
export async function contextInput(source: Raster, plan: EditPlan): Promise<Buffer> {
  const { x, y, w, h } = plan.context;
  return sharp(source.data, { raw: { width: source.width, height: source.height, channels: 4 } })
    .extract({ left: x, top: y, width: w, height: h })
    .resize(plan.width, plan.height, { kernel: "lanczos3", fit: "fill" })
    .png()
    .toBuffer();
}

/** Regions as blend shapes: painted strokes when present, otherwise the box. */
export function shapesOf(regions: RegionInput[]): Shape[] {
  return regions.map((r) => (r.strokes?.length ? { kind: "strokes", strokes: r.strokes, x: r.x, y: r.y, w: r.w, h: r.h } : { kind: "rect", x: r.x, y: r.y, w: r.w, h: r.h }));
}

/** How the model render is resized to the context size when it must be enlarged: Lanczos (default) or bilinear. */
export type BackScale = "lanczos" | "bilinear";

/**
 * Scale a model output back to the context and blend it into the source inside the regions only
 * (tone match + membrane + keep-unchanged, images/blend.ts). Pixels outside region + feather stay byte-identical.
 * `upscaleBack` only applies when the render is smaller than the context (the budget upscaled the crop);
 * downscaling always uses Lanczos. ESRGAN back-scaling happens in the renderer (it needs the sd lease),
 * which then passes the enlarged render here.
 */
export async function compositeResult(
  source: Raster,
  output: Buffer,
  plan: EditPlan,
  regions: RegionInput[],
  opts: BlendOptions & { upscaleBack?: BackScale } = {},
): Promise<{ png: Buffer; stats?: BlendStats }> {
  const { x, y, w, h } = plan.context;
  let back: Raster;
  if (opts.upscaleBack === "bilinear" && plan.width < w) back = resizeBilinear(await toRaster(output), w, h);
  else back = await toRaster(await sharp(output).resize(w, h, { kernel: "lanczos3", fit: "fill" }).png().toBuffer());
  if (regions.length === 0 && w === source.width && h === source.height) return { png: await rasterToPng(back) };
  const crop = cropRaster(source, plan.context);
  const { out, stats } = blendPatch(crop, back, weightMap(plan.context, shapesOf(regions)), opts);
  const result: Raster = { width: source.width, height: source.height, data: Buffer.from(source.data) };
  for (let row = 0; row < h; row++) out.data.copy(result.data, ((y + row) * source.width + x) * 4, row * w * 4, (row + 1) * w * 4);
  return { png: await rasterToPng(result), stats };
}

export function cropRaster(r: Raster, c: Rect): Raster {
  const data = Buffer.alloc(c.w * c.h * 4);
  for (let row = 0; row < c.h; row++) r.data.copy(data, row * c.w * 4, ((c.y + row) * r.width + c.x) * 4, ((c.y + row) * r.width + c.x + c.w) * 4);
  return { width: c.w, height: c.h, data };
}
