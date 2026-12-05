import sharp from "sharp";

/**
 * Internal raster convention (plan §7.1): 8-bit sRGB, straight alpha, RGBA.
 * Every drift check is defined on this raster.
 */
export interface Raster {
  width: number;
  height: number;
  data: Buffer; // RGBA, 4 bytes per pixel
}

/** Decode any input to the internal raster: EXIF orientation applied, converted to sRGB, 8-bit RGBA. */
export async function toRaster(input: Buffer): Promise<Raster> {
  const { data, info } = await sharp(input)
    .rotate()
    .toColourspace("srgb")
    .ensureAlpha()
    .raw({ depth: "uchar" })
    .toBuffer({ resolveWithObject: true });
  return { width: info.width, height: info.height, data };
}

export async function rasterToPng(r: Raster): Promise<Buffer> {
  return sharp(r.data, { raw: { width: r.width, height: r.height, channels: 4 } })
    .png({ compressionLevel: 6 })
    .withIccProfile("srgb")
    .toBuffer();
}

/** Bilinear resize of the internal raster (sharp has no bilinear kernel). Samples pixel centres. */
export function resizeBilinear(src: Raster, w: number, h: number): Raster {
  if (src.width === w && src.height === h) return { width: w, height: h, data: Buffer.from(src.data) };
  const out = Buffer.alloc(w * h * 4);
  const fx = src.width / w, fy = src.height / h;
  for (let y = 0; y < h; y++) {
    const gy = Math.min(src.height, Math.max(0, (y + 0.5) * fy - 0.5));
    const y0 = Math.min(src.height - 1, Math.floor(gy)), y1 = Math.min(src.height - 1, y0 + 1);
    const ty = gy - y0;
    for (let x = 0; x < w; x++) {
      const gx = Math.min(src.width, Math.max(0, (x + 0.5) * fx - 0.5));
      const x0 = Math.min(src.width - 1, Math.floor(gx)), x1 = Math.min(src.width - 1, x0 + 1);
      const tx = gx - x0;
      const o = (y * w + x) * 4;
      const a = (y0 * src.width + x0) * 4, b = (y0 * src.width + x1) * 4, c = (y1 * src.width + x0) * 4, d = (y1 * src.width + x1) * 4;
      for (let ch = 0; ch < 4; ch++) {
        const top = src.data[a + ch]! + (src.data[b + ch]! - src.data[a + ch]!) * tx;
        const bottom = src.data[c + ch]! + (src.data[d + ch]! - src.data[c + ch]!) * tx;
        out[o + ch] = Math.round(top + (bottom - top) * ty);
      }
    }
  }
  return { width: w, height: h, data: out };
}

/** Channels actually stored in the encoded file (3 = RGB, 4 = RGBA). */
export async function fileChannels(input: Buffer): Promise<{ channels: number; hasAlpha: boolean; format?: string }> {
  const m = await sharp(input).metadata();
  return { channels: m.channels ?? 0, hasAlpha: m.hasAlpha ?? false, format: m.format };
}

export interface AlphaStats {
  transparentFrac: number; // alpha == 0
  opaqueFrac: number; // alpha == 255
  partialFrac: number;
}

export function alphaStats(r: Raster): AlphaStats {
  let t = 0;
  let o = 0;
  const n = r.width * r.height;
  for (let i = 3; i < r.data.length; i += 4) {
    const a = r.data[i]!;
    if (a === 0) t++;
    else if (a === 255) o++;
  }
  return { transparentFrac: t / n, opaqueFrac: o / n, partialFrac: (n - t - o) / n };
}

export interface Rect {
  x: number;
  y: number;
  w: number;
  h: number;
}

export interface DiffStats {
  maxAbs: number;
  meanAbs: number;
  changedFrac: number; // any channel differs
}

/** Pixel diff between two equal-size rasters, optionally restricted to inside/outside a rect. */
export function diff(a: Raster, b: Raster, region?: { rect: Rect; mode: "inside" | "outside" }): DiffStats {
  if (a.width !== b.width || a.height !== b.height) throw new Error("diff: size mismatch");
  let maxAbs = 0;
  let sum = 0;
  let changed = 0;
  let count = 0;
  for (let y = 0; y < a.height; y++) {
    for (let x = 0; x < a.width; x++) {
      if (region) {
        const { rect } = region;
        const inside = x >= rect.x && x < rect.x + rect.w && y >= rect.y && y < rect.y + rect.h;
        if ((region.mode === "inside") !== inside) continue;
      }
      count++;
      const i = (y * a.width + x) * 4;
      let px = 0;
      for (let c = 0; c < 4; c++) {
        const d = Math.abs(a.data[i + c]! - b.data[i + c]!);
        if (d > maxAbs) maxAbs = d;
        sum += d;
        px |= d;
      }
      if (px) changed++;
    }
  }
  return { maxAbs, meanAbs: count ? sum / (count * 4) : 0, changedFrac: count ? changed / count : 0 };
}

/** 1-channel mask PNG: white inside the rect(s), black elsewhere. */
export async function rectMaskPng(width: number, height: number, rects: Rect[]): Promise<Buffer> {
  const m = Buffer.alloc(width * height, 0);
  for (const r of rects)
    for (let y = Math.max(0, r.y); y < Math.min(height, r.y + r.h); y++)
      m.fill(255, y * width + Math.max(0, r.x), y * width + Math.min(width, r.x + r.w));
  return sharp(m, { raw: { width, height, channels: 1 } }).png().toBuffer();
}

/**
 * Composite `edited` over `source` through a feathered rect (blend area).
 * Pixels whose blend weight is 0 are copied from `source` byte for byte, so the
 * outside of the blend area is bit-exact by construction (plan §9.1).
 */
export function compositeRect(source: Raster, edited: Raster, rect: Rect, feather: number): Raster {
  if (source.width !== edited.width || source.height !== edited.height) throw new Error("composite: size mismatch");
  const out = Buffer.from(source.data);
  const x0 = Math.max(0, rect.x - feather);
  const y0 = Math.max(0, rect.y - feather);
  const x1 = Math.min(source.width, rect.x + rect.w + feather);
  const y1 = Math.min(source.height, rect.y + rect.h + feather);
  for (let y = y0; y < y1; y++) {
    const dy = y < rect.y ? rect.y - y : y >= rect.y + rect.h ? y - (rect.y + rect.h - 1) : 0;
    for (let x = x0; x < x1; x++) {
      const dx = x < rect.x ? rect.x - x : x >= rect.x + rect.w ? x - (rect.x + rect.w - 1) : 0;
      const d = Math.max(dx, dy);
      const w = feather === 0 ? (d === 0 ? 1 : 0) : Math.max(0, 1 - d / (feather + 1));
      if (w <= 0) continue;
      const i = (y * source.width + x) * 4;
      for (let c = 0; c < 4; c++) out[i + c] = Math.round(source.data[i + c]! * (1 - w) + edited.data[i + c]! * w);
    }
  }
  return { width: source.width, height: source.height, data: out };
}

/**
 * Run an RGB-only operation (ESRGAN upscale: sd-server upscalers ignore alpha) on an RGBA raster.
 * Alpha is snapped (≤4 → 0, ≥251 → 255; Qwen RGBA output has a VAE noise floor of 1–4 in the
 * background), resized separately with Lanczos to the result size, and re-attached.
 * Channels are split and joined explicitly: sharp's removeAlpha/extractChannel/joinChannel
 * ordering silently produced misaligned alpha in phase 0.
 */
export async function withSeparateAlpha(r: Raster, rgbOp: (rgbPng: Buffer) => Promise<Buffer>): Promise<Raster> {
  const n = r.width * r.height;
  const rgb = Buffer.alloc(n * 3);
  const alpha = Buffer.alloc(n);
  const src = r.data;
  for (let p = 0, i = 0, j = 0; p < n; p++, i += 4, j += 3) {
    rgb[j] = src[i]!;
    rgb[j + 1] = src[i + 1]!;
    rgb[j + 2] = src[i + 2]!;
    const a = src[i + 3]!;
    alpha[p] = a <= 4 ? 0 : a >= 251 ? 255 : a;
  }
  const out = await toRaster(await rgbOp(await sharp(rgb, { raw: { width: r.width, height: r.height, channels: 3 } }).png().toBuffer()));
  const resized = await sharp(alpha, { raw: { width: r.width, height: r.height, channels: 1 } })
    .resize(out.width, out.height, { kernel: "lanczos3" })
    .toColourspace("b-w")
    .raw()
    .toBuffer();
  if (resized.length !== out.width * out.height) throw new Error(`withSeparateAlpha: alpha has ${resized.length} bytes, expected ${out.width * out.height}`);
  for (let p = 0; p < resized.length; p++) out.data[p * 4 + 3] = resized[p]!;
  return out;
}

export const b64 = (buf: Buffer) => buf.toString("base64");
export const unb64 = (s: string) => Buffer.from(s.replace(/^data:[^,]+,/, ""), "base64");
