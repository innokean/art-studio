import { availableParallelism } from "node:os";
import { Worker } from "node:worker_threads";
import type { BlendOptions, BlendStats, Shape } from "./blend.ts";
import type { EditPlan, EditRegion } from "./edit.ts";
import type { Raster, Rect } from "./pixels.ts";
import type { Adjustments, Pt } from "./retouch.ts";

/**
 * A small pool of worker threads for pixel loops (compositing, membrane blending, retouching)
 * that would otherwise block the HTTP/SSE event loop for seconds on large images.
 * Inputs are copied (callers keep using them); outputs are transferred when possible.
 */

export interface PoolJobs {
  composite: {
    args: [source: Raster, output: Buffer, plan: EditPlan, regions: EditRegion[], opts: BlendOptions & { upscaleBack?: "lanczos" | "bilinear" }];
    result: { png: Buffer; stats?: BlendStats };
  };
  blend: {
    args: [source: Raster, edit: Raster, weights: Float32Array, opts: BlendOptions];
    result: { out: Raster; stats: BlendStats };
  };
  adjust: {
    args: [source: Raster, shapes: Shape[], a: Adjustments];
    result: { out: Raster; crop: Rect };
  };
  clone: {
    args: [source: Raster, shapes: Shape[], offset?: { dx: number; dy: number }];
    result: { out: Raster; crop: Rect; offset: { dx: number; dy: number } };
  };
  warp: {
    args: [source: Raster, shapes: Shape[], from: Pt[], to: Pt[]];
    result: { out: Raster; crop: Rect };
  };
}

interface Pending {
  resolve: (v: unknown) => void;
  reject: (e: Error) => void;
}

export class PixelPool {
  private readonly size: number;
  private readonly maxQueue: number;
  private readonly idle: Worker[] = [];
  private readonly all = new Set<Worker>();
  private readonly queue: { job: string; args: unknown[]; p: Pending }[] = [];
  private readonly busy = new Map<Worker, Pending>();

  constructor(size = Math.max(1, Math.min(2, availableParallelism() - 1)), maxQueue = 64) {
    this.size = size;
    this.maxQueue = maxQueue;
  }

  run<K extends keyof PoolJobs>(job: K, ...args: PoolJobs[K]["args"]): Promise<PoolJobs[K]["result"]> {
    if (this.queue.length >= this.maxQueue) {
      return Promise.reject(new Error(`PixelPool queue full (max ${this.maxQueue})`));
    }
    return new Promise((resolve, reject) => {
      this.queue.push({ job, args, p: { resolve: resolve as (v: unknown) => void, reject } });
      this.next();
    });
  }

  private removeWorker(w: Worker, err?: Error) {
    const p = this.busy.get(w);
    if (p) {
      this.busy.delete(w);
      p.reject(err ?? new Error("PixelPool worker exited unexpectedly"));
    }
    const idx = this.idle.indexOf(w);
    if (idx >= 0) this.idle.splice(idx, 1);
    this.all.delete(w);
  }

  private spawn(): Worker {
    const w = new Worker(new URL("./pool-worker.ts", import.meta.url));
    w.on("message", (m: { ok: boolean; value?: unknown; error?: string }) => {
      const p = this.busy.get(w);
      this.busy.delete(w);
      if (this.all.has(w)) {
        this.idle.push(w);
        w.unref(); // an idle worker does not keep the process alive
      }
      if (m.ok) p?.resolve(fromWire(m.value));
      else p?.reject(new Error(m.error));
      this.next();
    });
    w.on("error", (e) => {
      this.removeWorker(w, e);
      this.next();
    });
    w.on("exit", (code) => {
      this.removeWorker(w, new Error(`PixelPool worker exited (code ${code})`));
      this.next();
    });
    this.all.add(w);
    return w;
  }

  private next() {
    while (this.queue.length) {
      const w = this.idle.pop() ?? (this.all.size < this.size ? this.spawn() : null);
      if (!w) return;
      const { job, args, p } = this.queue.shift()!;
      this.busy.set(w, p);
      w.ref();
      try {
        w.postMessage({ job, args });
      } catch (e) {
        this.busy.delete(w);
        this.idle.push(w);
        w.unref();
        p.reject(e instanceof Error ? e : new Error(String(e)));
      }
    }
  }

  async close() {
    const err = new Error("PixelPool closed");
    while (this.queue.length) this.queue.shift()!.p.reject(err);
    for (const p of this.busy.values()) p.reject(err);
    this.busy.clear();
    const workers = [...this.all];
    this.all.clear();
    this.idle.length = 0;
    await Promise.all(workers.map((w) => w.terminate()));
  }
}

/** Buffers arrive as Uint8Arrays after structured cloning; restore Buffer views (no copy). */
export function fromWire(v: unknown): unknown {
  if (v instanceof Uint8Array && !Buffer.isBuffer(v)) return Buffer.from(v.buffer, v.byteOffset, v.byteLength);
  if (Array.isArray(v)) return v.map(fromWire);
  if (v && typeof v === "object" && !(v instanceof Float32Array) && !ArrayBuffer.isView(v))
    return Object.fromEntries(Object.entries(v).map(([k, x]) => [k, fromWire(x)]));
  return v;
}

let shared: PixelPool | null = null;
/** The process-wide pool. */
export function pixelPool(): PixelPool {
  shared ??= new PixelPool();
  return shared;
}
