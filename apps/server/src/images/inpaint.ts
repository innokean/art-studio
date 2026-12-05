import * as ort from "onnxruntime-node";
import sharp from "sharp";
import { cpuThreads } from "../../../../packages/config/src/index.ts";
import { featherFor, weightMap, type Shape } from "@editor/imaging/blend.ts";
import { pixelPool } from "@editor/imaging/pool.ts";
import type { Raster, Rect } from "@editor/imaging/pixels.ts";

/**
 * LaMa inpainting (Carve/LaMa-ONNX lama_fp32.onnx: image [1,3,512,512] in 0-1, mask [1,1,512,512] with 1 = fill,
 * output [1,3,512,512] in 0-255). Runs on the CPU in about a second, so it needs no GPU lease.
 * Fills a hole from its surroundings; it invents no new content, which is what blemish/spot/object removal wants.
 */
const SIZE = 512;

export class Lama {
  private session: Promise<ort.InferenceSession> | null = null;
  private readonly modelPath: string;
  constructor(modelPath: string) {
    this.modelPath = modelPath;
  }

  private get() {
    this.session ??= ort.InferenceSession.create(this.modelPath, { intraOpNumThreads: cpuThreads() }).catch((e) => {
      this.session = null;
      throw e;
    });
    return this.session;
  }

  /** 512×512 RGBA in, 512×512 RGBA out; `hole` is 512×512 with 1 = fill. */
  async run(rgba: Buffer, hole: Float32Array): Promise<Buffer> {
    const s = await this.get();
    const n = SIZE * SIZE;
    const img = new Float32Array(3 * n);
    for (let i = 0; i < n; i++) for (let c = 0; c < 3; c++) img[c * n + i] = rgba[i * 4 + c]! / 255;
    const out = await s.run({ image: new ort.Tensor("float32", img, [1, 3, SIZE, SIZE]), mask: new ort.Tensor("float32", hole, [1, 1, SIZE, SIZE]) });
    const d = out.output!.data as Float32Array;
    const res = Buffer.alloc(4 * n);
    for (let i = 0; i < n; i++) {
      for (let c = 0; c < 3; c++) res[i * 4 + c] = Math.max(0, Math.min(255, Math.round(d[c * n + i]!)));
      res[i * 4 + 3] = rgba[i * 4 + 3]!;
    }
    return res;
  }
}

/** Square crop around a shape: at least 512 px of context (native resolution for small fixes), inside the image. */
export function healCrop(s: Shape, imgW: number, imgH: number): Rect {
  const f = featherFor(s);
  const side = Math.min(Math.max(SIZE, 3 * (Math.max(s.w, s.h) + 2 * f)), imgW, imgH);
  const cx = s.x + s.w / 2, cy = s.y + s.h / 2;
  const x = Math.round(Math.min(Math.max(0, cx - side / 2), imgW - side));
  const y = Math.round(Math.min(Math.max(0, cy - side / 2), imgH - side));
  return { x, y, w: side, h: side };
}

const resize = async (data: Buffer, w: number, h: number, W: number, H: number) =>
  w === W && h === H ? data : sharp(data, { raw: { width: w, height: h, channels: 4 } }).resize(W, H, { kernel: "lanczos3", fit: "fill" }).raw().toBuffer();

/**
 * Fill each shape from its surroundings, one crop per shape. The fill covers shape + feather; the result is blended
 * with the shape's weights (membrane-corrected, no tone fit: LaMa does not shift tones), so pixels outside
 * shape + feather stay byte-identical. Returns the new raster and the crops used.
 */
export async function heal(lama: Lama, source: Raster, shapes: Shape[]): Promise<{ out: Raster; crops: Rect[] }> {
  const out: Raster = { width: source.width, height: source.height, data: Buffer.from(source.data) };
  const crops: Rect[] = [];
  for (const s of shapes) {
    const c = healCrop(s, source.width, source.height);
    crops.push(c);
    const crop = Buffer.alloc(c.w * c.h * 4);
    for (let row = 0; row < c.h; row++) out.data.copy(crop, row * c.w * 4, ((c.y + row) * out.width + c.x) * 4, ((c.y + row) * out.width + c.x + c.w) * 4);
    const W = weightMap(c, [s]);
    // Hole at model resolution: any pixel with weight > 0 (nearest sampling of the crop-resolution map).
    const hole = new Float32Array(SIZE * SIZE);
    for (let y = 0; y < SIZE; y++)
      for (let x = 0; x < SIZE; x++) hole[y * SIZE + x] = W[Math.min(c.h - 1, Math.floor(((y + 0.5) * c.h) / SIZE)) * c.w + Math.min(c.w - 1, Math.floor(((x + 0.5) * c.w) / SIZE))]! > 0 ? 1 : 0;
    // Dilate by one model pixel so downscaling never leaves a sliver of the defect at the hole's edge.
    const grown = hole.slice();
    for (let y = 0; y < SIZE; y++)
      for (let x = 0; x < SIZE; x++)
        if (!hole[y * SIZE + x] && ((x > 0 && hole[y * SIZE + x - 1]) || (x < SIZE - 1 && hole[y * SIZE + x + 1]) || (y > 0 && hole[(y - 1) * SIZE + x]) || (y < SIZE - 1 && hole[(y + 1) * SIZE + x]))) grown[y * SIZE + x] = 1;
    const filled = await resize(await lama.run(await resize(crop, c.w, c.h, SIZE, SIZE), grown), SIZE, SIZE, c.w, c.h);
    // The membrane blend of a large crop takes seconds; off the event loop, so streams stay live.
    const { out: blended } = await pixelPool().run("blend", { width: c.w, height: c.h, data: crop }, { width: c.w, height: c.h, data: filled }, W, { toneMatch: false, membrane: true, keepUnchanged: false });
    for (let row = 0; row < c.h; row++) blended.data.copy(out.data, ((c.y + row) * out.width + c.x) * 4, row * c.w * 4, (row + 1) * c.w * 4);
  }
  return { out, crops };
}
