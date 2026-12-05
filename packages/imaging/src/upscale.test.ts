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
