import { existsSync } from "node:fs";
import { test } from "node:test";
import assert from "node:assert/strict";
import { loadStudioConfig } from "../config.ts";
import { featherFor, type Shape } from "@editor/imaging/blend.ts";
import { heal, Lama } from "./inpaint.ts";
import type { Raster } from "@editor/imaging/pixels.ts";

const model = loadStudioConfig().lama;

test("heal removes a spot and leaves everything outside mask + feather byte-identical", { skip: !model || !existsSync(model) ? "LaMa model not installed" : false }, async () => {
  const w = 700, h = 600;
  const data = Buffer.alloc(w * h * 4);
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++) data.set([120 + Math.round(40 * Math.sin(x / 37)), 100 + ((x + y) % 7), 90 + Math.round(y / 20), 255], (y * w + x) * 4);
  const src: Raster = { width: w, height: h, data };
  // a dark blemish off-centre, near the right edge so the crop has to clamp
  const spot = (x: number, y: number) => Math.hypot(x - 640, y - 300) <= 6;
  const img: Raster = { width: w, height: h, data: Buffer.from(data) };
  for (let y = 290; y <= 310; y++) for (let x = 630; x <= 650; x++) if (spot(x, y)) img.data.set([20, 15, 15, 255], (y * w + x) * 4);
  const shape: Shape = { kind: "strokes", strokes: [{ points: [[640, 300]], r: 9 }], x: 631, y: 291, w: 18, h: 18 };

  const { out, crops } = await heal(new Lama(model!), img, [shape]);
  assert.ok(crops[0]!.x + crops[0]!.w <= w && crops[0]!.w === 512);
  const reach = 9 + featherFor(shape) + 1;
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++) {
      const i = (y * w + x) * 4;
      if (Math.hypot(x - 640, y - 300) > reach) assert.deepEqual([...out.data.subarray(i, i + 4)], [...img.data.subarray(i, i + 4)], `outside changed at ${x},${y}`);
      else if (spot(x, y)) for (let c = 0; c < 3; c++) assert.ok(Math.abs(out.data[i + c]! - src.data[i + c]!) < 25, `spot not filled at ${x},${y}: ${out.data[i + c]} vs ${src.data[i + c]}`);
    }
});
