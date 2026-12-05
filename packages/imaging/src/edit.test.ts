import { test } from "node:test";
import assert from "node:assert/strict";
import sharp from "sharp";
import { toRaster, type Raster } from "./pixels.ts";
import { compositeResult, editPixelBudget, planEdit, toFluxBox } from "./edit.ts";

test("FLUX.3 boxes are [y_min, x_min, y_max, x_max] on 0-1000 of the context crop", () => {
  // Asymmetric box in a non-square crop: swapping x/y or using the wrong size gives different numbers.
  assert.deepEqual(toFluxBox({ x: 100, y: 50, w: 200, h: 25 }, 400, 200), [250, 250, 375, 750]);
});

test("context crop pads the regions, stays inside the image, and maps regions into it", () => {
  const plan = planEdit(1000, 800, [{ x: 900, y: 20, w: 80, h: 60 }]);
  assert.equal(plan.context.x + plan.context.w <= 1000 && plan.context.y >= 0, true);
  assert.equal(plan.context.y, 0); // clamped at the top
  assert.deepEqual(plan.local[0], { x: 900 - plan.context.x, y: 20, w: 80, h: 60 });
  assert.equal(plan.width % 16, 0);
  assert.equal(plan.height % 16, 0);
});

test("the pixel budget (max_pixels) sets the model resolution; small crops still upscale at most 4x", () => {
  // Whole-image edit of a 4000×3000 photo at the 4M budget: no longer squeezed into 1 MP.
  const big = planEdit(4000, 3000, [], 4194304);
  assert.equal(big.width % 16, 0);
  assert.equal(big.height % 16, 0);
  assert.ok(big.width * big.height <= 4194304 * 1.05, `render is ${big.width}x${big.height}`);
  assert.ok(big.width * big.height > 3_500_000, `render is only ${big.width}x${big.height}`);
  // Default budget stays ~1 MP for recipes without max_pixels.
  const def = planEdit(4000, 3000, []);
  assert.ok(def.width * def.height <= 1024 * 1024 * 1.05);
  // A small region crop caps at 4x, whatever the budget.
  const small = planEdit(1000, 800, [{ x: 100, y: 100, w: 60, h: 40 }], 4194304);
  assert.ok(small.width <= small.context.w * 4 + 16 && small.height <= small.context.h * 4 + 16);
});

test("editPixelBudget: references eat into the recipe's budget; the context keeps at least 1 MP", () => {
  // No refs: the full recipe budget (the lighthouse edit rendered at ~4 MP).
  assert.equal(editPixelBudget(4194304, 0), 4194304);
  // The crash of run 20261105-0404: a 4 MP context + 4 refs overran the conditioner —
  // with refs, the context is capped so context + refs stay inside the budget.
  assert.equal(editPixelBudget(4194304, 4), 1024 * 1024);
  assert.equal(editPixelBudget(4194304, 2), 2 * 1024 * 1024);
});

test("the edited context is pasted back at its offset; only the box and its feather change", async () => {
  const W = 300, H = 200;
  const src: Raster = { width: W, height: H, data: Buffer.alloc(W * H * 4) };
  for (let i = 0; i < W * H; i++) src.data.set([(i * 7) % 256, (i * 13) % 256, (i * 3) % 256, 255], i * 4);
  const region = { x: 200, y: 120, w: 40, h: 30 };
  const plan = planEdit(W, H, [region]);
  const white = await sharp({ create: { width: plan.width, height: plan.height, channels: 3, background: "#ffffff" } }).png().toBuffer();
  // Corrections off: this checks placement only (a solid-white margin would be "corrected" back to the source).
  const out = await toRaster((await compositeResult(src, white, plan, [region], { toneMatch: false, membrane: false, keepUnchanged: false })).png);
  const px = (x: number, y: number) => [...out.data.subarray((y * W + x) * 4, (y * W + x) * 4 + 4)];
  const orig = (x: number, y: number) => [...src.data.subarray((y * W + x) * 4, (y * W + x) * 4 + 4)];
  assert.deepEqual(px(region.x, region.y), [255, 255, 255, 255]); // box corners are fully edited
  assert.deepEqual(px(region.x + region.w - 1, region.y + region.h - 1), [255, 255, 255, 255]);
  const feather = 4; // 6% of 30 px, clamped to >= 4
  for (const [x, y] of [[region.x - feather - 1, region.y + 5], [region.x + 5, region.y + region.h + feather], [plan.context.x, plan.context.y], [0, 0], [W - 1, H - 1]] as const) {
    assert.deepEqual(px(x, y), orig(x, y), `pixel ${x},${y} outside box + feather must be untouched`);
  }
});
