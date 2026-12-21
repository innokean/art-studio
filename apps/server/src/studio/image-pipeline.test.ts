import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { createServer } from "node:http";
import type { AddressInfo } from "node:net";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import sharp from "sharp";
import { BackendClient, catalogOf, type RegistryView } from "../backend.ts";
import { llmOf, openStudio } from "./app.ts";
import { finalizeCandidate, prepareRender } from "./image-pipeline.ts";

test("catalogOf & llmOf map model-service v2 profiles, enhancers, and prewarm overlap cleanly", async () => {
  const reg: RegistryView = {
    schemaVersion: 2,
    devices: [
      { id: "gpu0", kind: "gpu", home: "qwen3.8" },
      { id: "gpu1", kind: "gpu", home: "pe-vl" },
    ],
    runtimes: [{ id: "sd-main", adapter: "sd", devices: ["gpu0"], unavailable: null }],
    profiles: [
      { id: "qwen3.8", name: "Qwen 3.8 27B", devices: ["gpu0"], context: 65536, slots: 2, persist: true, unavailable: null },
      { id: "pe-vl", name: "Qwen VL PE", devices: ["gpu1"], context: 16384, slots: 1, persist: false, unavailable: null },
    ],
    recipes: [
      {
        id: "qwen-image-21",
        runtime: "sd-main",
        generate: true,
        edit: true,
        family: "qwen",
        enhanceDefault: true,
        maxPixels: 1024 * 1024,
        maxInputImages: 3,
        sample: { sample_steps: 20 },
        unavailable: null,
      },
    ],
    http: [
      { id: "maya-glm53", devices: ["gpu0", "gpu1"], protocols: ["upstream", "openai-chat"], unavailable: null },
    ],
    endpoints: {
      openai: {
        chat: { "qwen3.8-27b": "qwen3.8", "qwen-vl-pe": "pe-vl", "glm-5.3-flash-maya": "maya-glm53" },
        stt: {},
        tts: {},
      },
      upstream: { sd: "sd-main" },
      roles: { "pe-qwen": "pe-vl" },
    },
    limits: { maxQueuedTasks: 64, maxImagePixels: 67_108_864 },
  };

  assert.equal(llmOf(reg, "qwen3.8", "orchestrator").id, "qwen3.8-27b");
  assert.equal(llmOf(reg, "qwen3.8", "orchestrator", { baseUrl: "https://foundry-name.services.ai.azure.com" }).id, "qwen3.8-27b");
  assert.equal(llmOf(reg, "qwen3.8-27b", "orchestrator").id, "qwen3.8-27b");
  assert.equal(llmOf(reg, "maya-glm53", "orchestrator").id, "glm-5.3-flash-maya");
  assert.equal(llmOf(reg, "glm-5.3-flash-maya", "orchestrator").id, "glm-5.3-flash-maya");

  const cat = catalogOf(reg);
  assert.equal(cat.family["qwen-image-21"], "qwen");
  assert.equal(cat.enhancers.qwen?.modelId, "qwen-vl-pe");

  // Verify enhance sends X-Prewarm-Target: sd-main because pe-vl runs on gpu1 while sd-main runs on gpu0
  let capturedPrewarm: string | undefined;
  const fakeBackend = {
    chat: async (_body: Record<string, unknown>, opts: { prewarmTarget?: string }) => {
      capturedPrewarm = opts.prewarmTarget;
      return JSON.stringify({ choices: [{ message: { content: JSON.stringify({ rewritten_prompt: "a vibrant red apple", wh_ratio: "16:9" }) } }] });
    },
  } as unknown as BackendClient;

  const prepared = await prepareRender(
    {
      kind: "generate",
      recipeId: "qwen-image-21",
      prompt: "apple",
      n: 1,
      seed: 1,
      idempotencyKey: "k1",
      label: "test",
      sessionId: "s1",
      priority: "interactive",
      references: [],
      regions: [],
    },
    cat,
    fakeBackend,
    { "qwen-t2i": "Rewrite the prompt as JSON." },
  );

  assert.equal(capturedPrewarm, "sd-main");
  assert.equal(prepared.promptSent, "a vibrant red apple");
  assert.equal(prepared.taskBody.recipe, "qwen-image-21");
  assert.ok((prepared.width as number) > (prepared.height as number), "16:9 ratio applied from enhancer");

  // Plain generate skips redundant PNG re-encode (returns exact input buffer)
  const rawPng = await sharp({ create: { width: 64, height: 64, channels: 4, background: { r: 1, g: 2, b: 3, alpha: 1 } } }).png().toBuffer();
  const fin = await finalizeCandidate(rawPng, {});
  assert.equal(fin.png, rawPng);
  assert.equal(fin.width, 64);
  assert.equal(fin.height, 64);
});

test("openStudio connects to a live HTTP model-service v2 stub, renders via /api/tasks, and releases exclusivity on close", async () => {
  const blobs = new Map<string, Buffer>();
  const samplePng = await sharp({ create: { width: 64, height: 64, channels: 4, background: { r: 100, g: 150, b: 200, alpha: 1 } } }).png().toBuffer();
  const sampleSha = createHash("sha256").update(samplePng).digest("hex");
  blobs.set(sampleSha, samplePng);

  const clientIds = new Set<string>();
  let releasedClient: string | null = null;

  const reg: RegistryView = {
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
        maxInputImages: 3,
        sample: { sample_steps: 20 },
        unavailable: null,
      },
    ],
    audio: { stt: [], tts: [] },
    endpoints: { openai: { chat: { "qwen3.8-27b": "qwen3.8" }, stt: {}, tts: {} }, upstream: { sd: "sd-main" }, roles: {} },
    limits: { maxQueuedTasks: 64, maxImagePixels: 67_108_864 },
  };

  const server = createServer((req, res) => {
    const cid = req.headers["x-client-id"];
    if (typeof cid === "string") clientIds.add(cid);
    const url = new URL(req.url ?? "/", "http://127.0.0.1");
    if (req.method === "GET" && url.pathname === "/api/registry") {
      res.writeHead(200, { "Content-Type": "application/json" });
      return void res.end(JSON.stringify(reg));
    }
    if (req.method === "GET" && url.pathname === "/api/status") {
      res.writeHead(200, { "Content-Type": "application/json" });
      return void res.end(
        JSON.stringify({
          pid: process.pid,
          devices: [{ device: "gpu0", kind: "gpu", state: "ready", current: "llama:qwen3.8", transitioning: false, running: [], transitions: [] }],
          activeTasks: 0,
        }),
      );
    }
    if (req.method === "POST" && url.pathname === "/api/tasks") {
      res.writeHead(202, { "Content-Type": "application/json" });
      return void res.end(
        JSON.stringify({
          id: "00000000-0000-4000-8000-000000000001",
          state: "committed",
          error: null,
          result: { recipe: "qwen-image-21", width: 64, height: 64, sample: {}, images: [{ seed: 7, blob: sampleSha, renderMs: 50 }] },
        }),
      );
    }
    if (req.method === "GET" && url.pathname === `/api/blobs/${sampleSha}`) {
      res.writeHead(200, { "Content-Type": "application/octet-stream" });
      return void res.end(samplePng);
    }
    if (req.method === "POST" && url.pathname === "/api/client/release") {
      releasedClient = typeof cid === "string" ? cid : null;
      res.writeHead(200, { "Content-Type": "application/json" });
      return void res.end(JSON.stringify({ released: true, previous: releasedClient }));
    }
    res.writeHead(404);
    res.end();
  });
  await new Promise<void>((r) => server.listen(0, "127.0.0.1", () => r()));
  const base = `http://127.0.0.1:${(server.address() as AddressInfo).port}`;

  const dataDir = mkdtempSync(join(tmpdir(), "art-studio-e2e-"));
  const prevBackend = process.env.STUDIO_BACKEND_URL;
  process.env.STUDIO_BACKEND_URL = base;
  try {
    const studio = await openStudio({ dataDir });
    const op = studio.store.addOp({ kind: "generate", model: "qwen-image-21", prompt: "a blue cube", n: 1, seed: 7, width: 64, height: 64, regions: [] });
    await studio.renderer.run(op);
    assert.equal(op.status, "done", op.error);
    assert.equal(op.candidates.length, 1);
    assert.match(studio.state().gpu, /gpu0 llama:qwen3\.8/);

    await studio.close();
    assert.equal(releasedClient, studio.backend.clientId);
    assert.equal(clientIds.size, 1, "every call from Studio shared the exact same X-Client-Id");
  } finally {
    if (prevBackend === undefined) delete process.env.STUDIO_BACKEND_URL;
    else process.env.STUDIO_BACKEND_URL = prevBackend;
    await new Promise<void>((r) => server.close(() => r()));
    rmSync(dataDir, { recursive: true, force: true });
  }
});
