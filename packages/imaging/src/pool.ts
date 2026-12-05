import { availableParallelism } from "node:os";
import { Worker } from "node:worker_threads";
import type { BlendOptions, BlendStats } from "./blend.ts";
import type { EditPlan, EditRegion } from "./edit.ts";
import type { Raster } from "./pixels.ts";

/**
 * A small pool of worker threads for the pixel loops (compositing, membrane blending) that would
 * otherwise block a service's event loop for seconds on large images: 0.4 s at 1 MP, 5 s at 16 MP.
 * While it is blocked, chat and audio streams stall and watchdog timers fire late. Inputs are
 * copied (callers keep using them); outputs are transferred.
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
}

interface Pending {
  resolve: (v: unknown) => void;
  reject: (e: Error) => void;
}

export class PixelPool {
  private readonly size: number;
  private readonly idle: Worker[] = [];
  private readonly all = new Set<Worker>();
  private readonly queue: { job: string; args: unknown[]; p: Pending }[] = [];
  private readonly busy = new Map<Worker, Pending>();

  constructor(size = Math.max(1, Math.min(2, availableParallelism() - 1))) {
    this.size = size;
  }

  run<K extends keyof PoolJobs>(job: K, ...args: PoolJobs[K]["args"]): Promise<PoolJobs[K]["result"]> {
    return new Promise((resolve, reject) => {
      this.queue.push({ job, args, p: { resolve: resolve as (v: unknown) => void, reject } });
      this.next();
    });
  }

  private spawn(): Worker {
    const w = new Worker(new URL("./pool-worker.ts", import.meta.url));
    w.on("message", (m: { ok: boolean; value?: unknown; error?: string }) => {
      const p = this.busy.get(w);
      this.busy.delete(w);
      this.idle.push(w);
      w.unref(); // an idle worker does not keep the process alive
      if (m.ok) p?.resolve(fromWire(m.value));
      else p?.reject(new Error(m.error));
      this.next();
    });
    w.on("error", (e) => {
      this.busy.get(w)?.reject(e);
      this.busy.delete(w);
      this.all.delete(w);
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
      w.postMessage({ job, args });
    }
  }

  async close() {
    await Promise.all([...this.all].map((w) => w.terminate()));
    this.all.clear();
    this.idle.length = 0;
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
