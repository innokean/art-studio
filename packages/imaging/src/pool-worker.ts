import { parentPort } from "node:worker_threads";
import { blendPatch } from "./blend.ts";
import { compositeResult } from "./edit.ts";
import { fromWire } from "./pool.ts";
import { adjust, clone, warp } from "./retouch.ts";

/** The worker side of PixelPool: runs one job at a time and transfers the output buffers back. */

const jobs: Record<string, (...args: never[]) => unknown> = {
  composite: compositeResult as never,
  blend: blendPatch as never,
  adjust: adjust as never,
  clone: clone as never,
  warp: warp as never,
};

/** ArrayBuffers of the result that can be moved instead of copied. */
function transferables(v: unknown, out = new Set<ArrayBuffer>()): ArrayBuffer[] {
  if (ArrayBuffer.isView(v)) {
    if (v.buffer instanceof ArrayBuffer && v.byteOffset === 0 && v.byteLength === v.buffer.byteLength) out.add(v.buffer);
  } else if (v && typeof v === "object") for (const x of Object.values(v)) transferables(x, out);
  return [...out];
}

parentPort!.on("message", async (m: { job: string; args: unknown[] }) => {
  try {
    const value = await jobs[m.job]!(...(fromWire(m.args) as never[]));
    try {
      parentPort!.postMessage({ ok: true, value }, transferables(value));
    } catch {
      // Buffers backed by native memory (sharp's output) cannot be moved; copy them instead.
      parentPort!.postMessage({ ok: true, value });
    }
  } catch (e) {
    parentPort!.postMessage({ ok: false, error: (e as Error).message });
  }
});
