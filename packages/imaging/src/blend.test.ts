import { test } from "node:test";
import assert from "node:assert/strict";
import { blendPatch, weightMap } from "./blend.ts";
import type { Raster } from "./pixels.ts";

function texture(w: number, h: number): Raster {
  const data = Buffer.alloc(w * h * 4);
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++) {
      const i = (y * w + x) * 4;
      // smooth gradient plus fine detail, mid-range so a shift does not clip
      data[i] = 60 + ((x * 3 + y) % 40) + (x >> 2);
      data[i + 1] = 80 + ((x + y * 5) % 30);
      data[i + 2] = 70 + ((x * 7 + y * 3) % 50) + (y >> 3);
      data[i + 3] = 255;
    }
  return { width: w, height: h, data };
}

test("a patch that came back brighter as a whole is pulled back; new content survives; outside stays exact", () => {
  const w = 160, h = 120;
  const src = texture(w, h);
  const box = { kind: "rect" as const, x: 50, y: 40, w: 60, h: 40 };
  // Model output: the whole crop 12% brighter + 10 (a typical whole-patch shift), with a dark new object in the box.
  const edit: Raster = { width: w, height: h, data: Buffer.from(src.data) };
  for (let i = 0; i < w * h; i++) for (let c = 0; c < 3; c++) edit.data[i * 4 + c] = Math.min(255, Math.round(src.data[i * 4 + c]! * 1.12 + 10));
  for (let y = 55; y < 65; y++) for (let x = 70; x < 90; x++) edit.data.set([20, 20, 200, 255], (y * w + x) * 4);

  const W = weightMap({ x: 0, y: 0, w, h }, [box]);
  const { out, stats } = blendPatch(src, edit, W);
  const px = (r: Raster, x: number, y: number) => [...r.data.subarray((y * w + x) * 4, (y * w + x) * 4 + 3)];
  const maxDiff = (a: number[], b: number[]) => Math.max(...a.map((v, i) => Math.abs(v - b[i]!)));

  assert.ok(stats.marginShift > 15, `margin shift measured: ${stats.marginShift}`);
  // Unchanged parts inside the box: within 2 levels of the source (without correction they would be ~20 off).
  for (const [x, y] of [[52, 42], [108, 78], [60, 70], [100, 45]] as const) assert.ok(maxDiff(px(out, x, y), px(src, x, y)) <= 2, `inside ${x},${y}: ${px(out, x, y)} vs ${px(src, x, y)}`);
  // The new object is kept (close to its own colour, tone-corrected).
  const obj = px(out, 80, 60);
  assert.ok(obj[2]! > 150 && obj[0]! < 60, `object kept: ${obj}`);
  // Outside the box + feather: byte-identical.
  for (const [x, y] of [[0, 0], [30, 30], [140, 100], [50 - 5, 60]] as const) assert.deepEqual(px(out, x, y), px(src, x, y));
});

test("stroke weights: 1 within the brush radius, 0 beyond radius + feather", () => {
  const crop = { x: 100, y: 100, w: 80, h: 60 };
  const W = weightMap(crop, [{ kind: "strokes", strokes: [{ points: [[120, 130], [160, 130]], r: 4 }], x: 116, y: 126, w: 48, h: 8 }]);
  const at = (x: number, y: number) => W[(y - crop.y) * crop.w + (x - crop.x)]!;
  assert.equal(at(140, 130), 1); // on the line
  assert.equal(at(140, 133), 1); // within r
  assert.ok(at(140, 137) > 0 && at(140, 137) < 1); // in the feather (r=4, feather=3)
  assert.equal(at(140, 140), 0); // beyond
  assert.equal(at(110, 130), 0); // past the end cap
});

test("premultiplied blend avoids dark halos when opaque edit feathers into transparent source", () => {
  const w = 40, h = 40;
  // Transparent source with arbitrary black RGB (0, 0, 0, 0) everywhere.
  const src: Raster = { width: w, height: h, data: Buffer.alloc(w * h * 4, 0) };
  // Opaque bright white edit (255, 255, 255, 255) everywhere.
  const edit: Raster = { width: w, height: h, data: Buffer.alloc(w * h * 4, 255) };
  const box = { kind: "rect" as const, x: 10, y: 10, w: 20, h: 20 };
  const W = weightMap({ x: 0, y: 0, w, h }, [box]);
  const { out, stats } = blendPatch(src, edit, W, { keepUnchanged: false });
  // Transparent margin pixels must not pollute marginShift
  assert.equal(stats.marginShift, 0);
  // In the feather (x=8, y=20 where 0 < W < 1): alpha is partial, and RGB must stay 255 (no dark halo!).
  const o = (20 * w + 8) * 4;
  assert.ok(out.data[o + 3]! > 0 && out.data[o + 3]! < 255, `expected partial alpha, got ${out.data[o + 3]}`);
  assert.deepEqual([out.data[o], out.data[o + 1], out.data[o + 2]], [255, 255, 255]);
  // Outside box + feather: stays transparent (0, 0, 0, 0) byte-identical.
  assert.deepEqual([...out.data.subarray(0, 4)], [0, 0, 0, 0]);
});
