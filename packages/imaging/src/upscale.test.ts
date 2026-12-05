import { test } from "node:test";
import assert from "node:assert/strict";
import sharp from "sharp";
import { toRaster } from "./pixels.ts";
import { upscaleTiled } from "./upscale.ts";

/** Nearest-neighbour ×4, the identity for flat images; counts calls. */
function fakeX4() {
  let calls = 0;
  const fn = async (png: Buffer) => {
    calls++;
    const r = await toRaster(png);
    return sharp(r.data, { raw: { width: r.width, height: r.height, channels: 4 } })
      .resize(r.width * 4, r.height * 4, { kernel: "nearest" })
      .png()
      .toBuffer();
  };
  return { fn: fn as (png: Buffer) => Promise<Buffer>, count: () => calls };
}

test("upscaleTiled passes small images through in one call", async () => {
  const flat = await sharp({ create: { width: 256, height: 200, channels: 3, background: "#4488cc" } }).png().toBuffer();
  const u = fakeX4();
  const out = await toRaster(await upscaleTiled(flat, u.fn));
  assert.equal(out.width, 1024);
  assert.equal(out.height, 800);
  assert.equal(u.count(), 1);
  assert.equal(out.data[0], 0x44);
  assert.equal(out.data[out.data.length - 2], 0xcc); // last pixel's B (RGBA)
});

test("upscaleTiled tiles large images: exact size, no seams (flat input stays flat)", async () => {
  // 2400×900: ×4 = 9600 wide > 8192 → must tile into 2 columns.
  const flat = await sharp({ create: { width: 2400, height: 900, channels: 3, background: "#4488cc" } }).png().toBuffer();
  const u = fakeX4();
  const out = await toRaster(await upscaleTiled(flat, u.fn));
  assert.equal(out.width, 9600);
  assert.equal(out.height, 3600);
  assert.ok(u.count() > 1, "expected more than one tile call");
  // Every pixel must be exactly the flat colour — a stitching offset would show at tile seams.
  const px = (x: number, y: number) => [...out.data.subarray((y * out.width + x) * 4, (y * out.width + x) * 4 + 3)];
  for (const [x, y] of [[0, 0], [4799, 1800], [4800, 1800], [4801, 0], [9599, 3599], [4799, 3599], [7200, 901]] as const) {
    assert.deepEqual(px(x, y), [68, 136, 204], `pixel ${x},${y} = ${px(x, y)}`);
  }
});

test("upscaleTiled preserves exact gradient on odd widths that do not divide evenly into tiles", async () => {
  // 2051×32: ×4 = 8204 wide > 8192 → 2 columns with cw = 1026; second column has only 1025 source pixels (clipped).
  const w = 2051, h = 32;
  const raw = Buffer.alloc(w * h * 4);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const i = (y * w + x) * 4;
      raw[i] = x % 256;
      raw[i + 1] = (x >> 4) % 256;
      raw[i + 2] = y * 7;
      raw[i + 3] = 255;
    }
  }
  const png = await sharp(raw, { raw: { width: w, height: h, channels: 4 } }).png().toBuffer();
  const u = fakeX4();
  const out = await toRaster(await upscaleTiled(png, u.fn));
  assert.equal(out.width, w * 4);
  assert.equal(out.height, h * 4);
  // Check row 0 left edge (which an unclipped copy from row 0's last tile used to overwrite!) and right edge.
  for (const sx of [0, 1, 2, 1025, 1026, 2049, 2050]) {
    for (const sy of [0, 15, 31]) {
      const o = ((sy * 4) * out.width + sx * 4) * 4;
      assert.deepEqual(
        [out.data[o], out.data[o + 1], out.data[o + 2]],
        [sx % 256, (sx >> 4) % 256, sy * 7],
        `mismatch at source (${sx},${sy})`,
      );
    }
  }
});
