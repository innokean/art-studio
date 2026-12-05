import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import assert from "node:assert/strict";
import { StudioStore } from "./store.ts";

test("putRegions: a label never changes meaning, and an adjusted region keeps its label", () => {
  const dir = mkdtempSync(join(tmpdir(), "studio-store-"));
  try {
    const store = new StudioStore(dir);
    // mark_region created R5 while the UI's counter was stale.
    store.putRegions([{ label: "R5", version: "v1", x: 0, y: 0, w: 30, h: 30, task: "12" }]);
    // The UI draws a new box and calls it R5 too: it becomes R6, the model's R5 keeps its meaning.
    const stored = store.putRegions([{ label: "R5", version: "v1", x: 100, y: 100, w: 10, h: 10, fresh: true }]);
    assert.deepEqual(stored.map((r) => r.label), ["R6"]);
    assert.equal(store.region("R5")!.w, 30);
    assert.equal(store.region("R6")!.x, 100);
    assert.equal("fresh" in store.region("R6")!, false);
    // Re-sending R6 unchanged is idempotent.
    assert.deepEqual(store.putRegions([{ label: "R6", version: "v1", x: 100, y: 100, w: 10, h: 10 }]).map((r) => r.label), ["R6"]);
    // The user moves R5 (a region the UI already knew) and sends it: R5 is updated in place, no new label.
    assert.deepEqual(store.putRegions([{ label: "R5", version: "v1", x: 5, y: 5, w: 40, h: 40 }]).map((r) => r.label), ["R5"]);
    assert.equal(store.region("R5")!.w, 40);
    assert.equal(store.region("R5")!.task, "12"); // mark_region's receipt survives the adjustment
    // A fresh region re-sent with exactly the stored geometry (the first POST's response was lost) keeps its label.
    assert.deepEqual(store.putRegions([{ label: "R5", version: "v1", x: 5, y: 5, w: 40, h: 40, fresh: true }]).map((r) => r.label), ["R5"]);
    assert.equal(store.state.regions.length, 2);
    assert.equal(store.state.nextRegion, 7);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});
