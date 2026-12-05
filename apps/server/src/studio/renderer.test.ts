/** Sampling precedence, and op -> model-service /api/tasks -> finalized versions round trip. */
import { createHash } from "node:crypto";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import assert from "node:assert/strict";
import sharp from "sharp";
import { BackendError, catalogOf, withRetry503, type BackendClient, type RegistryView, type TaskView } from "../backend.ts";
import { RenderBudget } from "./budget.ts";
import { runImageOp } from "./ops.ts";
import { Renderer, samplingOverrides } from "./renderer.ts";
import { StudioStore } from "./store.ts";

const sampleRegistry: RegistryView = {
  schemaVersion: 2,
  devices: [{ id: "gpu0", kind: "gpu", home: "qwen3.8" }],
  runtimes: [{ id: "sd-main", adapter: "sd", devices: ["gpu0"], unavailable: null }],
  profiles: [{ id: "qwen3.8", name: "Qwen 3.8", devices: ["gpu0"], context: 65536, slots: 2, persist: true, unavailable: null }],
  recipes: [
    {
      id: "qwen-image-21",
      runtime: "sd-main",
      generate: true,
      edit: true,
      family: "qwen",
      enhanceDefault: false,
      maxPixels: 1024 * 1024,
      maxInputImages: 2,
      sample: { sample_steps: 20, sample_method: "euler", guidance: { txt_cfg: 4 } },
      unavailable: null,
    },
    {
      id: "qwen-image-21-turbo",
      runtime: "sd-main",
      generate: true,
      edit: false,
      family: "qwen",
      enhanceDefault: false,
      maxPixels: 1024 * 1024,
      maxInputImages: 0,
      sample: { sample_steps: 8 },
      unavailable: null,
    },
  ],
  endpoints: {
    openai: { chat: { "qwen3.8-27b": "qwen3.8" }, stt: {}, tts: {} },
    upstream: { sd: "sd-main" },
    roles: {},
  },
  limits: { maxQueuedTasks: 64, maxImagePixels: 67_108_864 },
};

test("samplingOverrides: recipe defaults stay untouched when nothing overrides", () => {
  assert.deepEqual(samplingOverrides(undefined, undefined), {});
  assert.deepEqual(samplingOverrides({}, undefined), {});
});

test("samplingOverrides: the user's settings pass through", () => {
  assert.deepEqual(samplingOverrides({ sample_steps: 30, txt_cfg: 2.5, sample_method: "euler" }, undefined), {
    sample_steps: 30,
    sample_method: "euler",
    txt_cfg: 2.5,
  });
});

test("samplingOverrides: the tool's per-call overrides win (a sweep), user settings elsewhere", () => {
  assert.deepEqual(samplingOverrides({ sample_steps: 30, txt_cfg: 2.5, sample_method: "euler" }, { sample_steps: 40, txt_cfg: 6 }), {
    sample_steps: 40,
    sample_method: "euler",
    txt_cfg: 6,
  });
  assert.deepEqual(samplingOverrides(undefined, { sample_steps: 20 }), { sample_steps: 20 });
  assert.deepEqual(samplingOverrides({ sample_steps: 30 }, { txt_cfg: 1 }), { sample_steps: 30, txt_cfg: 1 });
});

test("an edit op submits one model-service sd task, composites locally keeping outside pixels identical, and resumes without re-submitting", async () => {
  const dir = mkdtempSync(join(tmpdir(), "studio-renderer-"));
  try {
    const store = new StudioStore(dir);
    const solid = (w: number, h: number, r: number, g: number, b: number) =>
      sharp({ create: { width: w, height: h, channels: 4, background: { r, g, b, alpha: 1 } } }).png().toBuffer();
    const src = store.addVersion({ sha: store.putAsset(await solid(128, 96, 10, 20, 30)), width: 128, height: 96, name: "src" });
    const ref1 = store.addVersion({ sha: store.putAsset(await solid(64, 64, 40, 50, 60)), width: 64, height: 64, name: "r1" });
    const ref2 = store.addVersion({ sha: store.putAsset(await solid(64, 64, 70, 80, 90)), width: 64, height: 64, name: "r2" });

    const blobs = new Map<string, Buffer>();
    const sha = (b: Buffer) => createHash("sha256").update(b).digest("hex");
    const bodies: Record<string, unknown>[] = [];
    let taskGets = 0;
    let savedTask: TaskView | null = null;

    const backend = {
      putBlob: async (b: Buffer) => {
        const s = sha(b);
        blobs.set(s, b);
        return s;
      },
      submitTask: async (b: Record<string, unknown>) => {
        bodies.push(b);
        const rendered = await solid(b.width as number, b.height as number, 220, 40, 40);
        const rSha = sha(rendered);
        blobs.set(rSha, rendered);
        savedTask = {
          id: "task-1",
          state: "committed",
          error: null,
          result: {
            recipe: b.recipe as string,
            width: b.width as number,
            height: b.height as number,
            sample: (b.sample as Record<string, unknown>) ?? {},
            images: [{ seed: b.seed as number, blob: rSha, renderMs: 900 }],
          },
        };
        return { id: "task-1", state: "running", error: null };
      },
      waitTask: async () => savedTask!,
      task: async () => {
        taskGets++;
        return savedTask!;
      },
      getBlob: async (s: string) => blobs.get(s)!,
      cancelTask: async () => ({ cancelled: true }),
    } as unknown as BackendClient;

    const catalog = catalogOf(sampleRegistry);
    const renderer = new Renderer(store, backend, catalog, {}, "sess");
    const op = store.addOp({
      kind: "edit",
      model: "qwen-image-21",
      prompt: "make it red",
      n: 1,
      seed: -3,
      source: src.id,
      regions: [{ label: "R1", version: src.id, x: 40, y: 30, w: 32, h: 32, note: "the cup", task: "t" }],
      references: [ref1.id, ref2.id],
      pixels: 2 * 1024 * 1024,
    });
    delete op.idempotencyKey;
    await renderer.run(op);

    assert.equal(op.status, "done", op.error);
    const b = bodies[0]!;
    assert.equal(b.kind, "sd");
    assert.equal(b.recipe, "qwen-image-21");
    assert.equal(b.seed, 2 ** 32 - 3, "negative studio seed maps into uint32 range");
    assert.equal(b.sessionId, "sess");
    assert.match(String(b.idempotencyKey), /^[0-9a-f]{12}:op1$/);
    // maxInputImages=2 => 1 context crop + 1 rotated reference
    assert.equal((b.references as string[]).length, 2);

    const v = store.version(op.candidates[0]!)!;
    assert.equal(v.parent, src.id);
    assert.equal(v.width, 128);
    assert.equal(v.height, 96);
    assert.ok(v.raw, "edit keeps raw model crop");
    assert.equal(v.name, "op1·1");
    assert.equal((op.params?.references as string[] | undefined)?.length, 1);
    assert.equal(op.jobId, "task-1");

    // Verify corner pixel (0,0) far outside R1(40,30,32,32) stays byte-identical to source (10,20,30)
    const { data } = await sharp(store.assetPath(v.sha)).ensureAlpha().raw().toBuffer({ resolveWithObject: true });
    assert.deepEqual([data[0], data[1], data[2]], [10, 20, 30]);

    // A resumed op checks its task instead of submitting again, and does not duplicate versions.
    op.status = "running";
    await renderer.run(op);
    assert.equal(bodies.length, 1);
    assert.equal(taskGets, 1);
    assert.equal(op.candidates.length, 1);
    assert.equal(store.state.versions.filter((x) => x.opId === op.id).length, 1);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test("fresh state at the same path gets a new idempotency key; lost submission responses remain retryable", async () => {
  const dir = mkdtempSync(join(tmpdir(), "studio-renderer-"));
  try {
    const tasks = new Map<string, { body: string; task: TaskView }>();
    let loseResponse = true;
    const backend = {
      submitTask: async (body: { idempotencyKey: string }) => {
        const saved = tasks.get(body.idempotencyKey);
        if (saved) {
          if (saved.body !== JSON.stringify(body)) throw new Error("idempotencyKey was used for a different task");
          return saved.task;
        }
        const task: TaskView = { id: `task-${tasks.size + 1}`, state: "cancelled", error: null };
        tasks.set(body.idempotencyKey, { body: JSON.stringify(body), task });
        if (loseResponse) {
          loseResponse = false;
          throw new Error("submission response lost");
        }
        return task;
      },
    } as unknown as BackendClient;

    const catalog = catalogOf(sampleRegistry);
    let store = new StudioStore(dir);
    const original = store.addOp({ kind: "generate", model: "qwen-image-21", prompt: "a bottle", n: 1, seed: 42, regions: [] });
    await new Renderer(store, backend, catalog, {}, "sess").run(original);
    assert.equal(original.error, "submission response lost");
    assert.equal(original.jobId, undefined);

    store = new StudioStore(dir);
    const resumed = store.op(original.id)!;
    await new Renderer(store, backend, catalog, {}, "sess").run(resumed);
    assert.equal(resumed.status, "cancelled", resumed.error);
    assert.equal(resumed.jobId, "task-1");
    assert.equal(tasks.size, 1, "retry recovers the accepted task rather than submitting a duplicate");

    rmSync(dir, { recursive: true, force: true });
    store = new StudioStore(dir);
    const fresh = store.addOp({ kind: "generate", model: "qwen-image-21-turbo", prompt: "a kitten", n: 1, seed: 42, regions: [] });
    assert.equal(fresh.id, original.id);
    await new Renderer(store, backend, catalog, {}, "sess").run(fresh);
    assert.equal(fresh.status, "cancelled", fresh.error);
    assert.equal(fresh.jobId, "task-2");
    assert.equal(tasks.size, 2);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test("resume reuses persisted submittedTask without re-running prompt enhancer, and ackTask runs after import", async () => {
  const dir = mkdtempSync(join(tmpdir(), "studio-renderer-enh-"));
  try {
    const reg: RegistryView = {
      ...sampleRegistry,
      endpoints: {
        ...sampleRegistry.endpoints,
        roles: { "enhance:qwen-t2i": "qwen3.8" },
      },
    };
    const png = await sharp({ create: { width: 64, height: 64, channels: 4, background: { r: 20, g: 120, b: 220, alpha: 1 } } }).png().toBuffer();
    const rSha = createHash("sha256").update(png).digest("hex");
    let chatCalls = 0;
    let submitCalls = 0;
    let failFirstSubmit = true;
    const acked: string[] = [];
    const seenPrompts: string[] = [];

    const backend = {
      chat: async () => {
        chatCalls++;
        return JSON.stringify({ choices: [{ message: { content: JSON.stringify({ rewritten_prompt: `enhanced-${chatCalls}` }) } }] });
      },
      submitTask: async (body: Record<string, unknown>) => {
        submitCalls++;
        seenPrompts.push(String(body.prompt));
        if (failFirstSubmit) {
          failFirstSubmit = false;
          throw new Error("submit response lost");
        }
        return {
          id: "task-enh-1",
          state: "committed",
          error: null,
          result: { recipe: "qwen-image-21", width: 64, height: 64, sample: {}, images: [{ seed: 1, blob: rSha, renderMs: 50 }] },
        } satisfies TaskView;
      },
      getBlob: async () => png,
      ackTask: async (id: string) => {
        acked.push(id);
        return { acked: true };
      },
    } as unknown as BackendClient;

    const catalog = catalogOf(reg);
    const store = new StudioStore(dir);
    const renderer = new Renderer(store, backend, catalog, { "qwen-t2i": "sys" }, "sess");
    const op = store.addOp({ kind: "generate", model: "qwen-image-21", prompt: "a lamp", n: 1, seed: 1, regions: [], enhance: true });
    await renderer.run(op);
    assert.equal(op.status, "failed");
    assert.equal(chatCalls, 1);
    assert.ok(op.submittedTask, "submittedTask must be persisted before submitTask");

    // Resume: must NOT rerun prompt enhancer, must send exact same prompt, and must ack after import.
    await renderer.run(op);
    assert.equal(op.status, "done", op.error);
    assert.equal(chatCalls, 1, "enhancer must not run again on resume");
    assert.equal(submitCalls, 2);
    assert.deepEqual(seenPrompts, ["enhanced-1", "enhanced-1"]);
    assert.deepEqual(acked, ["task-enh-1"]);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test("cancelCurrent aborts prompt enhancement before submitTask is ever called", async () => {
  const dir = mkdtempSync(join(tmpdir(), "studio-renderer-cancel-"));
  try {
    const reg: RegistryView = {
      ...sampleRegistry,
      endpoints: { ...sampleRegistry.endpoints, roles: { "enhance:qwen-t2i": "qwen3.8" } },
    };
    let submitCalled = false;
    let enhanceStarted!: () => void;
    const ready = new Promise<void>((r) => {
      enhanceStarted = r;
    });
    const backend = {
      chat: async (_body: Record<string, unknown>, opts?: { signal?: AbortSignal }) => {
        enhanceStarted();
        return new Promise<string>((_resolve, reject) => {
          opts?.signal?.addEventListener("abort", () => reject(opts.signal!.reason ?? new Error("aborted")), { once: true });
        });
      },
      submitTask: async () => {
        submitCalled = true;
        throw new Error("should not submit after cancel");
      },
    } as unknown as BackendClient;

    const store = new StudioStore(dir);
    const renderer = new Renderer(store, backend, catalogOf(reg), { "qwen-t2i": "sys" }, "sess");
    const op = store.addOp({ kind: "generate", model: "qwen-image-21", prompt: "a tree", n: 1, seed: 1, regions: [], enhance: true });
    const running = renderer.run(op);
    await ready;
    const cancelledId = await renderer.cancelCurrent();
    assert.equal(cancelledId, op.id);
    await running;
    assert.equal(op.status, "cancelled");
    assert.equal(submitCalled, false, "submitTask must not run after cancelling during prepare");
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test("withRetry503 retries resource_busy using retryAfterMs and runImageOp does not double-count budget on resume", async () => {
  let attempts = 0;
  const val = await withRetry503(async () => {
    attempts++;
    if (attempts === 1) throw new BackendError(503, "busy", { type: "resource_busy", retryAfterMs: 10 });
    return "ok";
  });
  assert.equal(val, "ok");
  assert.equal(attempts, 2);

  // Budget non-double-count on resume:
  const dir = mkdtempSync(join(tmpdir(), "studio-budget-resume-"));
  try {
    const png = await sharp({ create: { width: 32, height: 32, channels: 4, background: { r: 10, g: 20, b: 30, alpha: 1 } } }).png().toBuffer();
    const rSha = createHash("sha256").update(png).digest("hex");
    let fail = true;
    const backend = {
      submitTask: async () => {
        if (fail) {
          fail = false;
          throw new Error("transient");
        }
        return {
          id: "t-b1",
          state: "committed",
          error: null,
          result: { recipe: "qwen-image-21", width: 32, height: 32, sample: {}, images: [{ seed: 1, blob: rSha, renderMs: 5 }] },
        } satisfies TaskView;
      },
      getBlob: async () => png,
      ackTask: async () => ({ acked: true }),
    } as unknown as BackendClient;

    const store = new StudioStore(dir);
    const renderer = new Renderer(store, backend, catalogOf(sampleRegistry), {}, "sess");
    const budget = new RenderBudget(1);
    const make = () => ({ kind: "generate" as const, taskId: "task-x", model: "qwen-image-21", prompt: "cube", n: 1, seed: 1, regions: [] });

    const first = await runImageOp({ store, renderer, budget }, "task-x", make);
    assert.equal(first.status, "failed");
    assert.equal(budget.spent, 1);

    // Resuming the same taskId must NOT charge budget again!
    const second = await runImageOp({ store, renderer, budget }, "task-x", make);
    assert.equal(second.status, "done", second.error);
    assert.equal(budget.spent, 1);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});
