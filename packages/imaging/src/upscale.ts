import sharp from "sharp";
import { rasterToPng, toRaster, withSeparateAlpha, type Raster } from "./pixels.ts";

/** A ×4 upscaler of a PNG (in) → PNG (out), e.g. sd-server's ESRGAN endpoint. */
export type UpscalerX4 = (png: Buffer) => Promise<Buffer>;

/**
 * ×4 ESRGAN of a whole image, tiled when the ×4 result would exceed sd-server's 8192² result cap.
 * Each tile is extracted with a 48 px source margin, so the upscaler's border effects fall outside
 * the core region kept from that tile; the cores tile the image exactly, so no seams are blended.
 */
export async function upscaleTiled(png: Buffer, upscale: UpscalerX4): Promise<Buffer> {
  const src = await toRaster(png);
  if (src.width * 4 <= 8192 && src.height * 4 <= 8192) return upscale(png);
  const MARGIN = 48, MAX_IN = 2048; // core tile + 2×margin ≤ MAX_IN keeps the ×4 result ≤ 8192
  const cols = Math.ceil(src.width / (MAX_IN - 2 * MARGIN));
  const rows = Math.ceil(src.height / (MAX_IN - 2 * MARGIN));
  const cw = Math.ceil(src.width / cols), ch = Math.ceil(src.height / rows);
  const out: Raster = { width: src.width * 4, height: src.height * 4, data: Buffer.alloc(src.width * 4 * src.height * 4 * 4) };
  for (let row = 0; row < rows; row++) {
    for (let col = 0; col < cols; col++) {
      const cx = col * cw, cy = row * ch;
      const x0 = Math.max(0, cx - MARGIN), y0 = Math.max(0, cy - MARGIN);
      const x1 = Math.min(src.width, cx + cw + MARGIN), y1 = Math.min(src.height, cy + ch + MARGIN);
      const tile = await sharp(src.data, { raw: { width: src.width, height: src.height, channels: 4 } })
        .extract({ left: x0, top: y0, width: x1 - x0, height: y1 - y0 })
        .png()
        .toBuffer();
      // ESRGAN is RGB-only (sd-server); alpha goes through Lanczos separately (withSeparateAlpha).
      const up = await withSeparateAlpha(await toRaster(tile), (rgb) => upscale(rgb));
      const sw = Math.min(cw, src.width - cx) * 4;
      const sh = Math.min(ch, src.height - cy) * 4;
      const sx = (cx - x0) * 4, sy = (cy - y0) * 4;
      for (let y = 0; y < sh; y++)
        up.data.copy(out.data, ((cy * 4 + y) * out.width + cx * 4) * 4, ((sy + y) * up.width + sx) * 4, ((sy + y) * up.width + sx + sw) * 4);
    }
  }
  return rasterToPng(out);
}
