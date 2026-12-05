import { test } from "node:test";
import assert from "node:assert/strict";
import { featherFor, type Shape } from "@editor/imaging/blend.ts";
import { adjust, clone, straightenPoints, straightenTargets, warp } from "./retouch.ts";
import type { Raster } from "@editor/imaging/pixels.ts";

const make = (w: number, h: number, px: (x: number, y: number) => [number, number, number]): Raster => {
  const data = Buffer.alloc(w * h * 4);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) data.set([...px(x, y), 255], (y * w + x) * 4);
  return { width: w, height: h, data };
};
const at = (r: Raster, x: number, y: number) => [...r.data.subarray((y * r.width + x) * 4, (y * r.width + x) * 4 + 3)];
function assertOutsideUnchanged(a: Raster, b: Raster, s: Shape & { kind: "rect" }) {
  const f = featherFor(s) + 1;
  for (let y = 0; y < a.height; y++)
    for (let x = 0; x < a.width; x++)
      if (x < s.x - f || x >= s.x + s.w + f || y < s.y - f || y >= s.y + s.h + f) assert.deepEqual(at(b, x, y), at(a, x, y), `outside changed at ${x},${y}`);
}

test("warp/straighten moves a kinked line back onto the chord between its ends", () => {
  // dark vertical line at x=50, kinked 6 px right for y 52..68
  const lineX = (y: number) => (y >= 52 && y <= 68 ? 56 : y > 46 && y < 52 ? 50 + (y - 46) : y > 68 && y < 74 ? 56 - (y - 68) : 50);
  const img = make(120, 140, (x, y) => (Math.abs(x - lineX(y)) <= 1 ? [20, 20, 20] : [230, 225, 220]));
  const shape: Shape = { kind: "rect", x: 38, y: 34, w: 32, h: 52 };
  const line: [number, number][] = [[50.5, 40.5], [56.5, 60.5], [50.5, 80.5]];
  const to = straightenTargets(line);
  assert.deepEqual(to[1], [50.5, 60.5]);
  const { out } = warp(img, [shape], line, to);
  const darkest = (r: Raster, y: number) => [...Array(r.width).keys()].reduce((b, x) => (at(r, x, y)[0]! < at(r, b, y)[0]! ? x : b), 0);
  assert.equal(darkest(img, 60), 55); // before: kinked (columns 55-57, first darkest)
  assert.ok(Math.abs(darkest(out, 60) - 50) <= 1, `after: darkest column at y=60 is ${darkest(out, 60)}`);
  assertOutsideUnchanged(img, out, shape);
  // Measured straighten: the inner point is far off the line (as if read off a coarse preview); the bend is
  // found from the image. Taking the given point at face value would move the line 12 px left instead of 6.
  const rough: [number, number][] = [[50.5, 40.5], [62.5, 60.5], [50.5, 80.5]];
  const { from, to: to2 } = straightenPoints(img, rough);
  const mid = from.find((p) => Math.abs(p[1] - 60.5) <= 3)!;
  assert.ok(Math.abs(mid[0] - 56.5) <= 0.5, `measured bend near y=60: ${JSON.stringify(mid)}`);
  const out2 = warp(img, [shape], from, to2).out;
  assert.ok(Math.abs(darkest(out2, 60) - 50) <= 1, `measured: darkest column at y=60 is ${darkest(out2, 60)}`);
});

test("clone without an offset finds matching texture and fills the region seamlessly", () => {
  // periodic texture (period 16) with a slow brightness gradient, and a red blob to remove
  const tex = (x: number, y: number): [number, number, number] => {
    const v = 100 + 40 * Math.sin((2 * Math.PI * x) / 16) * Math.cos((2 * Math.PI * y) / 16) + y / 8;
    return [v, v * 0.9, v * 0.8];
  };
  const clean = make(240, 200, tex);
  const img = make(240, 200, (x, y) => (Math.hypot(x - 120, y - 100) <= 8 ? [220, 30, 30] : tex(x, y)));
  const shape: Shape = { kind: "rect", x: 110, y: 90, w: 21, h: 21 };
  const { out, offset } = clone(img, [shape]);
  assert.ok(offset.dx !== 0 || offset.dy !== 0);
  for (let y = 92; y <= 108; y++) for (let x = 112; x <= 128; x++) for (let c = 0; c < 3; c++) assert.ok(Math.abs(at(out, x, y)[c]! - at(clean, x, y)[c]!) <= 4, `at ${x},${y}: ${at(out, x, y)} vs ${at(clean, x, y)}`);
  assertOutsideUnchanged(img, out, shape);
});

test("adjust brightens inside the region only, and smoothing keeps a hard edge", () => {
  // noisy left half dark, right half light; edge at x=60
  let seed = 7;
  const rnd = () => ((seed = (seed * 1103515245 + 12345) % 2 ** 31) / 2 ** 31 - 0.5) * 30;
  const img = make(120, 100, (x) => (x < 60 ? [60 + rnd(), 60 + rnd(), 60 + rnd()] : [180 + rnd(), 180 + rnd(), 180 + rnd()]));
  const shape: Shape = { kind: "rect", x: 30, y: 30, w: 60, h: 40 };
  const bright = adjust(img, [shape], { brightness: 0.5 }).out;
  const mean = (r: Raster, x0: number, x1: number) => {
    let s = 0, n = 0;
    for (let y = 40; y < 60; y++) for (let x = x0; x < x1; x++) (s += at(r, x, y)[1]!), n++;
    return s / n;
  };
  assert.ok(mean(bright, 35, 55) / mean(img, 35, 55) > 1.3, "brighter inside");
  assertOutsideUnchanged(img, bright, shape);
  const smooth = adjust(img, [shape], { smooth: 1 }).out;
  const sd = (r: Raster) => {
    const m = mean(r, 35, 55);
    let s = 0, n = 0;
    for (let y = 40; y < 60; y++) for (let x = 35; x < 55; x++) (s += (at(r, x, y)[1]! - m) ** 2), n++;
    return Math.sqrt(s / n);
  };
  assert.ok(sd(smooth) < sd(img) / 2, `noise ${sd(img).toFixed(1)} -> ${sd(smooth).toFixed(1)}`);
  assert.ok(at(smooth, 61, 50)[1]! - at(smooth, 58, 50)[1]! > 90, `edge kept: ${at(smooth, 58, 50)} | ${at(smooth, 61, 50)}`);
});

test("histogram median denoise removes an isolated spike and runs cleanly through PixelPool", async () => {
  const { pixelPool } = await import("@editor/imaging/pool.ts");
  const img = make(40, 40, (x, y) => (x === 20 && y === 20 ? [255, 255, 255] : [80, 90, 100]));
  const shape: Shape = { kind: "rect", x: 10, y: 10, w: 20, h: 20 };
  const direct = adjust(img, [shape], { denoise: 0.8 }).out;
  assert.deepEqual(at(direct, 20, 20), [80, 90, 100]);
  assertOutsideUnchanged(img, direct, shape);

  const pooled = await pixelPool().run("adjust", img, [shape], { denoise: 0.8 });
  assert.deepEqual(at(pooled.out, 20, 20), [80, 90, 100]);
  await pixelPool().close();
});
