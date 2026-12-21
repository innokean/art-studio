// End-to-end check of the workspace against a studio server with an EMPTY scratch session.
// It never starts a GPU engine: the chat POST is intercepted and asserted.
//
//   npm run build -w apps/web
//   STUDIO_DATA_DIR="$(mktemp -d)" PORT=18091 node apps/server/src/main.ts
//   WEB_URL=http://127.0.0.1:18091 CHROMIUM_PATH=/path/to/chromium npm run e2e -w apps/web
// Use an empty scratch directory and an unused studio port; the backend must already run.
//
// Env: WEB_URL, CHROMIUM_PATH (browser executable; defaults to Playwright's own),
//      SHOTS_DIR (screenshot directory; defaults to <repo>/.amp/in/artifacts).
import { chromium } from "playwright";
import assert from "node:assert/strict";
import { mkdirSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const url = process.env.WEB_URL ?? "http://localhost:5173";
const shots = process.env.SHOTS_DIR ?? resolve(here, "../../../.amp/in/artifacts");
mkdirSync(shots, { recursive: true });

// Same rule as transform.rectFromImagePoints, recomputed independently here.
function expectedRect(view, a, b, W, H) {
  const toImg = (p) => ({ x: (p.x - view.x) / view.scale, y: (p.y - view.y) / view.scale });
  const ia = toImg(a);
  const ib = toImg(b);
  const c = (v, hi) => Math.min(hi, Math.max(0, v));
  const x0 = c(Math.round(Math.min(ia.x, ib.x)), W);
  const x1 = c(Math.round(Math.max(ia.x, ib.x)), W);
  const y0 = c(Math.round(Math.min(ia.y, ib.y)), H);
  const y1 = c(Math.round(Math.max(ia.y, ib.y)), H);
  return { x: x0, y: y0, w: x1 - x0, h: y1 - y0 };
}

const browser = await chromium.launch({ executablePath: process.env.CHROMIUM_PATH || undefined });
const page = await browser.newPage({ viewport: { width: 1600, height: 900 } });
const errors = [];
page.on("pageerror", (e) => errors.push(String(e)));
page.on("console", (m) => m.type() === "error" && errors.push(m.text()));

const ws = (expr) => page.evaluate(expr);
const step = (name) => console.log(`✓ ${name}`);

// Capture chat submissions instead of letting them reach the agent.
const posted = [];
await page.route("**/api/chat", async (route) => {
  if (route.request().method() !== "POST") return route.continue();
  const payload = JSON.parse(route.request().postData());
  posted.push(payload);
  await route.fulfill({ status: 202, contentType: "application/json", body: JSON.stringify({ ok: true, regions: payload.regions.map((r) => r.label) }) });
});

await page.goto(url);
await page.locator('input[type="file"]').setInputFiles(resolve(here, "sample.png"));
await page.waitForFunction(() => window.__workspace?.image() != null);
await page.waitForFunction(() => window.__workspace.view().scale !== 1);
await page.waitForTimeout(200);
// The "upscale back" setting: switching persists to the server.
const imgStatus = await page.locator(".statusbar span").nth(2).textContent();
step(`statusbar image size: "${imgStatus}"`);
await page.selectOption('[data-testid="upscale"]', "bilinear");
await page.waitForTimeout(300);
const saved = await (await fetch(`${url}/api/state`)).json();
assert.equal(saved.upscale, "bilinear", "upscale setting persisted");
await page.selectOption('[data-testid="upscale"]', "lanczos");
await page.waitForTimeout(200);
step("upscale-back select switches and persists (bilinear → state.upscale)");
const img = await ws(() => window.__workspace.image());
assert.ok(img.name.endsWith("sample.png"), img.name);
step(`sample loaded ${img.width}x${img.height}, fit scale ${(await ws(() => window.__workspace.view())).scale.toFixed(3)}`);
await page.screenshot({ path: `${shots}/web-proto-default.png` });

const box = await page.locator('[data-testid="stage"]').boundingBox();
const abs = (p) => ({ x: box.x + p.x, y: box.y + p.y });

// Zoom to ~3x with the wheel around a fixed point; the image point under it must not move.
const P = { x: Math.round(box.width * 0.42), y: Math.round(box.height * 0.45) };
const before = await page.evaluate((p) => window.__workspace.screenToImage(p), P);
await page.mouse.move(abs(P).x, abs(P).y);
for (let i = 0; i < 40 && (await ws(() => window.__workspace.view().scale)) < 2.9; i++) {
  await page.mouse.wheel(0, -100);
  await page.waitForTimeout(30);
}
const zoomed = await ws(() => window.__workspace.view());
assert.ok(zoomed.scale >= 2.9 && zoomed.scale < 3.6, `scale ${zoomed.scale}`);
const after = await page.evaluate((p) => window.__workspace.screenToImage(p), P);
assert.ok(Math.abs(after.x - before.x) < 1e-6 && Math.abs(after.y - before.y) < 1e-6, "zoom anchor moved");
step(`wheel zoom to ${zoomed.scale.toFixed(3)}x around (${P.x},${P.y}); anchor stays at image (${before.x.toFixed(2)}, ${before.y.toFixed(2)})`);

// Draw R1.
await page.keyboard.press("r");
const A = { x: P.x - 61, y: P.y - 43 };
const B = { x: P.x + 97, y: P.y + 71 };
await page.mouse.move(abs(A).x, abs(A).y);
await page.mouse.down();
await page.mouse.move(abs(B).x, abs(B).y, { steps: 8 });
await page.mouse.up();
let regions = await ws(() => window.__workspace.regions());
assert.equal(regions.length, 1);
const exp1 = expectedRect(zoomed, A, B, img.width, img.height);
assert.deepEqual(regions[0].rect, exp1);
assert.equal(regions[0].label, "R1");
for (const k of ["x", "y", "w", "h"]) assert.ok(Number.isInteger(regions[0].rect[k]));
assert.equal(await ws(() => window.__workspace.selectedRegionId()), regions[0].id);
const status = await page.locator('[data-testid="status-region"]').textContent();
const pct = ((100 * exp1.w * exp1.h) / (img.width * img.height)).toFixed(1);
const area = exp1.w * exp1.h >= 100_000 ? `${((exp1.w * exp1.h) / 1e6).toFixed(1)} MP` : `${(exp1.w * exp1.h).toLocaleString("en-US")} px`;
assert.equal(status, `R1: x=${exp1.x} y=${exp1.y} w=${exp1.w} h=${exp1.h} · ${area} (${pct}% of image)`);
step(`R1 drawn from screen (${A.x},${A.y})-(${B.x},${B.y}) -> image ${JSON.stringify(regions[0].rect)} (expected ${JSON.stringify(exp1)})`);
await page.locator('[data-testid="region-list"] input').first().fill("make the sky warmer");
await page.keyboard.press("Enter"); // leaves the note input so shortcuts apply again
await page.mouse.move(abs(P).x + 20, abs(P).y + 10);
await page.screenshot({ path: `${shots}/web-proto-zoomed-region.png` });

// Zoom out and pan (Shift+drag and middle-drag): image coords must be unchanged.
await page.mouse.wheel(0, 300);
await page.waitForTimeout(50);
await page.keyboard.down("Shift");
await page.mouse.move(abs(P).x, abs(P).y);
await page.mouse.down();
await page.mouse.move(abs(P).x - 120, abs(P).y + 50, { steps: 5 });
await page.mouse.up();
await page.keyboard.up("Shift");
const v1 = await ws(() => window.__workspace.view());
await page.mouse.move(abs(P).x, abs(P).y);
await page.mouse.down({ button: "middle" });
await page.mouse.move(abs(P).x + 40, abs(P).y - 30, { steps: 5 });
await page.mouse.up({ button: "middle" });
const v2 = await ws(() => window.__workspace.view());
assert.ok(Math.abs(v2.x - v1.x - 40) < 1e-6 && Math.abs(v2.y - v1.y + 30) < 1e-6, "middle pan");
regions = await ws(() => window.__workspace.regions());
assert.deepEqual(regions[0].rect, exp1);
assert.equal(regions[0].note, "make the sky warmer");
step(`zoom out + Shift-pan + middle-pan leave R1 unchanged (scale ${v2.scale.toFixed(3)})`);

// Move R1 by dragging its centre in the select tool.
await page.keyboard.press("v");
const c = await page.evaluate((r) => window.__workspace.imageToScreen({ x: r.x + r.w / 2, y: r.y + r.h / 2 }), exp1);
await page.mouse.move(abs(c).x, abs(c).y);
await page.mouse.down();
await page.mouse.move(abs(c).x + 30, abs(c).y + 15, { steps: 6 });
await page.mouse.up();
regions = await ws(() => window.__workspace.regions());
const moved = regions[0].rect;
assert.equal(moved.w, exp1.w);
assert.equal(moved.h, exp1.h);
assert.ok(Math.abs(moved.x - exp1.x - 30 / v2.scale) <= 0.5 + 1e-9 && Math.abs(moved.y - exp1.y - 15 / v2.scale) <= 0.5 + 1e-9);
step(`R1 moved by (30,15) screen px at ${v2.scale.toFixed(3)}x -> ${JSON.stringify(moved)}`);

// Resize R1 with the bottom-right transformer anchor.
const br = await page.evaluate((r) => window.__workspace.imageToScreen({ x: r.x + r.w, y: r.y + r.h }), moved);
const brTarget = { x: br.x + 25, y: br.y + 25 };
await page.mouse.move(abs(br).x, abs(br).y);
await page.mouse.down();
await page.mouse.move(abs(brTarget).x, abs(brTarget).y, { steps: 6 });
await page.mouse.up();
regions = await ws(() => window.__workspace.regions());
const resized = regions[0].rect;
const v3 = await ws(() => window.__workspace.view());
const expBr = { x: Math.round((brTarget.x - v3.x) / v3.scale), y: Math.round((brTarget.y - v3.y) / v3.scale) };
assert.equal(resized.x, moved.x);
assert.equal(resized.y, moved.y);
assert.ok(Math.abs(resized.x + resized.w - expBr.x) <= 1 && Math.abs(resized.y + resized.h - expBr.y) <= 1, JSON.stringify({ resized, expBr }));
step(`R1 resized via transformer -> ${JSON.stringify(resized)}`);

// Draw R2 at the image edge to check clamping, then delete it with Delete.
await page.keyboard.press("f");
await page.keyboard.press("r");
const tl = await page.evaluate(() => window.__workspace.imageToScreen({ x: 0, y: 0 }));
await page.mouse.move(abs(tl).x + 30, abs(tl).y + 30);
await page.mouse.down();
await page.mouse.move(Math.max(box.x + 1, abs(tl).x - 50), Math.max(box.y + 1, abs(tl).y - 50), { steps: 4 });
await page.mouse.up();
regions = await ws(() => window.__workspace.regions());
assert.equal(regions.length, 2);
assert.equal(regions[1].rect.x, 0);
assert.equal(regions[1].rect.y, 0);
step(`R2 drawn past the top-left edge is clamped -> ${JSON.stringify(regions[1].rect)}`);
await page.keyboard.press("Delete");
regions = await ws(() => window.__workspace.regions());
assert.equal(regions.length, 1);
assert.equal(await page.locator('[data-testid="composer-chips"] .chip').count(), 1);
step("Delete removes R2 and its chip");

// Fit / 100%.
await page.keyboard.press("1");
assert.equal((await ws(() => window.__workspace.view())).scale, 1);
await page.keyboard.press("f");
const fitScale = (await ws(() => window.__workspace.view())).scale;
step(`'1' -> 100%, 'F' -> fit (${fitScale.toFixed(3)})`);

// Pixel grid at high zoom (visual check).
await page.evaluate((r) => {
  const s = window.__workspace.stageSize();
  const scale = 12;
  window.__workspace.setView({ scale, x: s.width / 2 - (r.x + 4) * scale, y: s.height / 2 - (r.y + 4) * scale });
}, resized);
await page.waitForTimeout(100);
await page.screenshot({ path: `${shots}/web-proto-pixelgrid.png` });
await page.keyboard.press("f");

// Drop a second image: it is uploaded and becomes current; thumbnails switch; the chip returns to R1's image.
const firstId = (await ws(() => window.__workspace.image())).id;
await page.evaluate(async () => {
  const blob = await (await fetch(window.__workspace.imageSrc())).blob();
  const dt = new DataTransfer();
  dt.items.add(new File([blob], "second.png", { type: "image/png" }));
  const target = document.querySelector('[data-testid="stage"]');
  target.dispatchEvent(new DragEvent("drop", { bubbles: true, cancelable: true, dataTransfer: dt, shiftKey: true }));
});
await page.waitForFunction(() => document.querySelectorAll('[data-testid="candidate-strip"] .thumb').length === 2);
await page.waitForFunction((f) => window.__workspace.image() && window.__workspace.image().id !== f, firstId);
const second = await ws(() => window.__workspace.image());
assert.ok(second.name.endsWith("second.png"), second.name);
await page.locator('[data-testid="candidate-strip"] .thumb').nth(0).click();
assert.equal((await ws(() => window.__workspace.image())).id, firstId);
await page.locator('[data-testid="candidate-strip"] .thumb').nth(1).click();
await page.waitForFunction((id) => window.__workspace.image()?.id === id, second.id);
await page.locator('[data-testid="composer-chips"] .chip-label', { hasText: "R1" }).click();
assert.equal((await ws(() => window.__workspace.image())).id, firstId);
assert.equal(await ws(() => window.__workspace.selectedRegionId()), regions[0].id);
step("Dropped image is uploaded and shown; thumbnails switch both ways; chip click selects R1 and returns to its image");

// Attach the second image as a reference (via the "+ ref" button while viewing it), then return to the first.
await page.locator('[data-testid="candidate-strip"] .thumb').nth(1).click();
await page.waitForFunction((id) => window.__workspace.image()?.id === id, second.id);
await page.locator('[data-testid="add-ref"]').click();
assert.equal(await page.locator('[data-testid="ref-chip"]').count(), 1);
await page.locator('[data-testid="candidate-strip"] .thumb').nth(0).click();
await page.waitForFunction((id) => window.__workspace.image()?.id === id, firstId);
step("'+ ref' attaches the viewed image as a reference chip");

// Splitter: dragging it left widens the chat.
const chatBefore = (await page.locator(".pane-chat").boundingBox()).width;
const sp = await page.locator('[data-testid="splitter"]').boundingBox();
await page.mouse.move(sp.x + sp.width / 2, sp.y + 200);
await page.mouse.down();
await page.mouse.move(sp.x - 200, sp.y + 200, { steps: 5 });
await page.mouse.up();
const chatAfter = (await page.locator(".pane-chat").boundingBox()).width;
assert.ok(chatAfter > chatBefore + 150, `chat width ${chatBefore} -> ${chatAfter}`);
step(`splitter drag widens the chat ${Math.round(chatBefore)} -> ${Math.round(chatAfter)} px`);

// Select tool: dragging on the image pans (no region is created).
await page.keyboard.press("v");
const box2 = await page.locator('[data-testid="stage"]').boundingBox();
const pv0 = await ws(() => window.__workspace.view());
const nRegions = (await ws(() => window.__workspace.regions())).length;
await page.mouse.move(box2.x + box2.width / 2, box2.y + box2.height / 2);
await page.mouse.down();
await page.mouse.move(box2.x + box2.width / 2 + 60, box2.y + box2.height / 2 + 30, { steps: 5 });
await page.mouse.up();
const pv1 = await ws(() => window.__workspace.view());
assert.ok(Math.abs(pv1.x - pv0.x - 60) < 1 && Math.abs(pv1.y - pv0.y - 30) < 1, `view ${JSON.stringify(pv0)} -> ${JSON.stringify(pv1)}`);
assert.equal((await ws(() => window.__workspace.regions())).length, nRegions);
step("Select tool drag pans the view by the drag distance");

// Save links point at the full-resolution asset.
const save = await page.locator('a.button', { hasText: "Save" }).getAttribute("href");
assert.match(save, /^\/api\/assets\/[0-9a-f]{64}\.png$/);
step(`Save links the full-resolution image (${save.slice(0, 24)}…)`);

// Send.
await page.locator('[data-testid="composer-text"]').fill("Warm up the sky in R1, keep the horizon.");
await page.locator('[data-testid="send"]').click();
await page.waitForFunction(() => document.querySelectorAll('[data-testid="composer-chips"] .chip').length === 0);
assert.equal(posted.length, 1);
const payload = posted[0];
assert.equal(payload.text, "Warm up the sky in R1, keep the horizon.");
assert.equal(payload.image, firstId);
assert.equal(payload.regions.length, 1);
const { label, version, note, fresh, ...rect } = payload.regions[0];
assert.deepEqual(rect, resized);
assert.equal(label, "R1");
assert.equal(version, firstId);
assert.equal(note, "make the sky warmer");
assert.equal(fresh, true, "unsent local regions must request a fresh stored region");
assert.deepEqual(payload.references, [second.id]);
assert.equal(await page.locator('[data-testid="ref-chip"]').count(), 0);
assert.equal(await page.locator('[data-testid="composer-chips"] .chip').count(), 0);
step(`Send -> payload ${JSON.stringify(payload)}`);
await page.screenshot({ path: `${shots}/web-proto-chat-sent.png` });

// Brush: a dot then a line make one painted region (bbox = strokes ± radius); Ctrl+Z drops the last stroke.
await page.keyboard.press("b");
await page.locator('[data-testid="brush-size"]').fill("10");
await ws(() => window.__workspace.setView({ scale: 4, x: -600, y: -300 })); // integer screen px = exact image px
await page.waitForTimeout(100);
const sbox = await page.locator('[data-testid="stage"]').boundingBox();
const toScreen = async (x, y) => {
  const s = await page.evaluate(([x, y]) => window.__workspace.imageToScreen({ x, y }), [x, y]);
  return { x: sbox.x + s.x, y: sbox.y + s.y };
};
let s0 = await toScreen(200, 150);
await page.mouse.move(s0.x, s0.y);
await page.mouse.down();
await page.mouse.up();
s0 = await toScreen(260, 120);
const s1 = await toScreen(300, 180);
await page.mouse.move(s0.x, s0.y);
await page.mouse.down();
await page.mouse.move(s1.x, s1.y, { steps: 10 });
await page.mouse.up();
let painted = (await ws(() => window.__workspace.regions())).at(-1);
assert.equal(painted.strokes.length, 2);
assert.deepEqual(painted.rect, { x: 190, y: 110, w: 120, h: 80 }); // x 200-10 .. 300+10, y 120-10 .. 180+10
await page.keyboard.press("Control+z");
painted = (await ws(() => window.__workspace.regions())).at(-1);
assert.equal(painted.strokes.length, 1);
assert.deepEqual(painted.rect, { x: 190, y: 140, w: 20, h: 20 });
step(`Brush paints one region from two strokes; Ctrl+Z leaves ${JSON.stringify(painted.rect)}`);

// On a scaled display (device pixel ratio 2) the painted mask is drawn under the cursor, not at 1/dpr of it.
{
  const hi = await browser.newPage({ viewport: { width: 1200, height: 800 }, deviceScaleFactor: 2 });
  await hi.goto(url);
  await hi.waitForFunction(() => window.__workspace?.image());
  await hi.keyboard.press("b");
  const hb = await hi.locator('[data-testid="stage"]').boundingBox();
  const P = { x: hb.width * 0.6, y: hb.height * 0.6 };
  await hi.mouse.move(hb.x + P.x, hb.y + P.y);
  await hi.mouse.down();
  await hi.mouse.up();
  await hi.waitForTimeout(100);
  // layer canvases: image, masks, regions; read the mask layer at device resolution
  const alpha = await hi.evaluate(([x, y]) => {
    const c = document.querySelectorAll('[data-testid="stage"] canvas')[1];
    const d = c.getContext("2d").getImageData(Math.round(x * 2), Math.round(y * 2), 1, 1).data;
    return d[3];
  }, [P.x, P.y]);
  assert.ok(alpha > 0, "mask drawn under the cursor at dpr 2");
  await hi.close();
  step("Brush mask is drawn under the cursor at device pixel ratio 2");
}

// Strip: hide a thumbnail, show hidden, unhide; New chat blanks the canvas and keeps the gallery available.
{
  const thumbs = () => page.locator('[data-testid="candidate-strip"] .thumb').evaluateAll((els) => els.map((e) => e.dataset.version));
  const all = await thumbs();
  assert.ok(all.length >= 2, `strip has ${all.length} images`);
  const victim = all[0];
  await page.locator(`.thumb[data-version="${victim}"]`).hover();
  await page.locator(`.thumb[data-version="${victim}"] [data-testid="thumb-hide"]`).click();
  await page.waitForFunction((v) => !document.querySelector(`.thumb[data-version="${v}"]`), victim);
  await page.locator('[data-testid="show-hidden"]').click();
  await page.waitForSelector(`.thumb-hidden[data-version="${victim}"]`);
  await page.locator(`.thumb[data-version="${victim}"] [data-testid="thumb-hide"]`).click();
  await page.waitForFunction((v) => document.querySelector(`.thumb[data-version="${v}"]`) && !document.querySelector(`.thumb-hidden[data-version="${v}"]`), victim);
  assert.equal(await page.locator('[data-testid="show-hidden"]').count(), 0);
  step(`Strip: ${victim} hidden, shown dimmed under Hidden (1), restored`);

  const viewed = await ws(() => window.__workspace.image().id);
  await page.locator('[data-testid="add-ref"]').click();
  assert.equal(await page.locator('[data-testid="ref-chip"]').count(), 1, "ref attached before New chat");
  assert.ok((await page.locator('[data-testid="composer-chips"] .chip').count()) >= 2, "both region and ref chips attached before New chat");
  await page.getByRole("button", { name: "New chat" }).click();
  await page.waitForFunction(() => window.__workspace.image() === null);
  assert.equal(await ws(() => window.__workspace.image()), null, "New chat leaves a blank canvas");
  assert.deepEqual(await ws(() => window.__workspace.regions()), [], "New chat clears regions");
  assert.equal(await page.locator('[data-testid="composer-chips"] .chip').count(), 0, "New chat clears attached regions and references");
  await page.waitForFunction(() => document.querySelectorAll('[data-testid="candidate-strip"] .thumb').length === 0);
  assert.deepEqual(await thumbs(), [], "This chat starts without images");

  // The blank canvas survives a reload; All still exposes every old image, and one can be attached explicitly.
  await page.reload();
  await page.getByRole("button", { name: "All", exact: true }).waitFor();
  assert.equal(await ws(() => window.__workspace.image()), null, "reload preserves the blank canvas");
  await page.getByRole("button", { name: "All", exact: true }).click();
  assert.deepEqual(await thumbs(), all);
  await page.locator(`.thumb[data-version="${viewed}"]`).click();
  await page.waitForFunction((id) => window.__workspace.image()?.id === id, viewed);
  await page.locator('[data-testid="add-ref"]').click();
  assert.equal(await page.locator('[data-testid="ref-chip"]').count(), 1);
  assert.match(await page.locator('[data-testid="ref-chip"]').textContent(), new RegExp(viewed));
  step(`New chat: blank canvas and attachments; All retains ${all.length} images and ${viewed} can be attached as a ref`);
}

assert.deepEqual(errors, [], `page errors: ${errors.join("\n")}`);
step("no page/console errors");
await browser.close();
console.log(`screenshots in ${shots}`);
