import { test } from "node:test";
import assert from "node:assert/strict";
import sharp from "sharp";
import { compositeRect, diff, rasterToPng, toRaster, withSeparateAlpha, type Raster } from "./pixels.ts";

function noise(width: number, height: number, seed: number, alpha = 255): Raster {
  const data = Buffer.alloc(width * height * 4);
  let s = seed;
  for (let i = 0; i < data.length; i++) {
    s = (s * 1103515245 + 12345) >>> 0;
    data[i] = (i & 3) === 3 ? alpha : s >>> 24;
  }
  return { width, height, data };
}

test("composite leaves every pixel outside rect+feather byte-identical", () => {
  const src = noise(64, 48, 1);
  const edited = noise(64, 48, 2);
  const rect = { x: 20, y: 10, w: 15, h: 12 };
  const feather = 4;
  const out = compositeRect(src, edited, rect, feather);
  const band = { x: rect.x - feather - 1, y: rect.y - feather - 1, w: rect.w + 2 * feather + 2, h: rect.h + 2 * feather + 2 };
  assert.equal(diff(src, out, { rect: band, mode: "outside" }).maxAbs, 0);
  // inside the rect the edited pixels are taken verbatim
  assert.equal(diff(edited, out, { rect, mode: "inside" }).maxAbs, 0);
  // the band is a blend: neither all source nor all edited
  const ring = diff(src, out, { rect: band, mode: "inside" });
  assert.ok(ring.changedFrac > 0 && ring.changedFrac < 1);
});

test("composite with zero-area rect returns the source unchanged", () => {
  const src = noise(32, 32, 3);
  const out = compositeRect(src, noise(32, 32, 4), { x: 10, y: 10, w: 0, h: 0 }, 0);
  assert.ok(out.data.equals(src.data));
});

test("PNG round trip of the internal raster is lossless, including partial alpha", async () => {
  const src = noise(40, 30, 5, 77);
  const back = await toRaster(await rasterToPng(src));
  assert.ok(back.data.equals(src.data));
});

test("import applies EXIF orientation", async () => {
  // 4x2 image, left half red; EXIF orientation 6 (rotate 90° CW) -> 2x4, top half red.
  const raw = Buffer.alloc(4 * 2 * 3);
  for (let y = 0; y < 2; y++) for (let x = 0; x < 4; x++) raw.set(x < 2 ? [255, 0, 0] : [0, 0, 255], (y * 4 + x) * 3);
  const png = await sharp(raw, { raw: { width: 4, height: 2, channels: 3 } }).withMetadata({ orientation: 6 }).png().toBuffer();
  const r = await toRaster(png);
  assert.equal(r.width, 2);
  assert.equal(r.height, 4);
  assert.ok(r.data[0]! > 200 && r.data[2]! < 50, "top-left pixel should be red after rotation");
  const last = (r.width * r.height - 1) * 4;
  assert.ok(r.data[last + 2]! > 200 && r.data[last]! < 50, "bottom-right pixel should be blue after rotation");
});

test("alpha survives an RGB-only 4x upscale, aligned with the colour", async () => {
  // Opaque red block in the top-left quadrant, transparent elsewhere (with a noise floor of 3).
  const w = 32, h = 16;
  const src: Raster = { width: w, height: h, data: Buffer.alloc(w * h * 4) };
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++) src.data.set(x < w / 2 && y < h / 2 ? [255, 0, 0, 255] : [0, 0, 255, 3], (y * w + x) * 4);
  const rgbOnly = (png: Buffer) => sharp(png).resize(w * 4, h * 4, { kernel: "nearest" }).removeAlpha().png().toBuffer();
  const out = await withSeparateAlpha(src, rgbOnly);
  assert.equal(out.width, w * 4);
  assert.equal(out.height, h * 4);
  const px = (x: number, y: number) => [...out.data.subarray((y * out.width + x) * 4, (y * out.width + x) * 4 + 4)];
  assert.deepEqual(px(5, 5), [255, 0, 0, 255]); // inside the block: red, opaque
  assert.equal(px(out.width - 3, 5)[3], 0); // right half: transparent (noise floor snapped)
  assert.equal(px(5, out.height - 3)[3], 0); // bottom half: transparent
  assert.equal(px(out.width - 3, out.height - 3)[2], 255); // colour still from the RGB op
});

test("import converts a wide-gamut (P3) tagged file to sRGB values", async () => {
  // Pure P3 green is outside sRGB; after conversion red/blue channels must stay low and green high,
  // and the value must differ from a naive (untagged) read of the same bytes.
  const raw = Buffer.from([0, 255, 0]);
  const p3 = await sharp(raw, { raw: { width: 1, height: 1, channels: 3 } }).withIccProfile("p3").png().toBuffer();
  const naive = await sharp(raw, { raw: { width: 1, height: 1, channels: 3 } }).png().toBuffer();
  const a = await toRaster(p3);
  const b = await toRaster(naive);
  assert.equal(b.data[1], 255);
  assert.ok(a.data[1]! > 200);
  assert.notDeepEqual([...a.data.subarray(0, 3)], [...b.data.subarray(0, 3)]);
});
