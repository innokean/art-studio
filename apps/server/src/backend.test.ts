import assert from "node:assert/strict";
import { createServer } from "node:http";
import type { AddressInfo } from "node:net";
import { test } from "node:test";
import { BackendClient, BackendError, catalogOf, formatDeviceStatus, isRetryable503, type RegistryView } from "./backend.ts";

test("catalogOf resolves routerModels enhancer devices so remote prewarm overlap triggers", () => {
  const reg: RegistryView = {
    schemaVersion: 2,
    devices: [
      { id: "gpu0", kind: "gpu", sharing: "exclusive", capacityMiB: 32095, home: null },
      { id: "gpu1", kind: "gpu", sharing: "budget", capacityMiB: 15500, home: null },
    ],
    runtimes: [
      { id: "sd-main", adapter: "sd", devices: ["gpu0"], unavailable: null },
      { id: "aux", adapter: "llama-router", devices: ["gpu1"], swapIdleUnloadMs: 300000, unavailable: null },
    ],
    profiles: [],
    routerModels: [
      { id: "qwen-pe-t2i", runtime: "aux", devices: ["gpu1"], residency: "swap", memMiB: 10200, chat: true, context: 32768, unavailable: null },
      { id: "qwen-pe-down", runtime: "aux", devices: ["gpu1"], residency: "swap", memMiB: 11000, chat: true, context: 32768, unavailable: "missing" },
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
        sample: {},
        unavailable: null,
      },
    ],
    endpoints: {
      openai: { chat: { "qwen-pe-t2i": "qwen-pe-t2i", "qwen-pe-down": "qwen-pe-down" }, stt: {}, tts: {} },
      upstream: { sd: "sd-main" },
      roles: { "enhance:qwen-t2i": "qwen-pe-t2i", "enhance:qwen-i2i": "qwen-pe-down" },
    },
    limits: { maxQueuedTasks: 64 },
  };

  const cat = catalogOf(reg);
  assert.deepEqual(cat.enhancers["qwen-t2i"], { modelId: "qwen-pe-t2i", devices: ["gpu1"] });
  assert.equal(cat.enhancers["qwen-i2i"], undefined, "unavailable routerModel enhancer is excluded");
});

test("formatDeviceStatus shows multi-resident budgeted devices with sub-models and budget", () => {
  assert.equal(
    formatDeviceStatus({
      device: "gpu1",
      kind: "gpu",
      sharing: "budget",
      capacityMiB: 15500,
      usedBudgetMiB: 4856,
      state: "ready",
      current: "runtime:aux",
      residents: [
        { key: "runtime:aux", sharing: "budget", memMiB: 256, subModels: [{ id: "lfm3", memMiB: 2400, pinned: true }] },
        { key: "http:maya-glm53", sharing: "budget", memMiB: 2200 },
      ],
      transitioning: false,
      running: [],
      transitions: [],
    }),
    "gpu1 runtime:aux(lfm3)+http:maya-glm53 4.7/15.1G",
  );

  assert.equal(
    formatDeviceStatus({
      device: "gpu0",
      kind: "gpu",
      sharing: "exclusive",
      state: "ready",
      current: "llama:qwen3.8",
      transitioning: false,
      running: [{ label: "chat", ms: 2400 }],
      transitions: [],
    }),
    "gpu0 llama:qwen3.8 · chat 2 s",
  );
});

test("BackendClient /api/pins create, list, renew, SSE hold abort, and immediate release", async () => {
  const seen: string[] = [];
  let holdDisconnected = false;
  const server = createServer((req, res) => {
    seen.push(`${req.method} ${req.url} [${req.headers["x-client-id"]}]`);
    if (req.method === "POST" && req.url === "/api/pins") {
      res.writeHead(201, { "Content-Type": "application/json" });
      return res.end(
        JSON.stringify({
          id: "00000000-0000-0000-0000-000000000001",
          client: "studio-test",
          entryId: "lfm3",
          key: "runtime:aux",
          modelId: "lfm3",
          devices: ["gpu1"],
          memMiB: 2400,
          onRelease: "immediate",
          ttlMs: 120000,
          createdAt: 1,
          expiresAt: 120001,
          expiresInMs: 120000,
          holding: false,
        }),
      );
    }
    if (req.method === "GET" && req.url === "/api/pins") {
      res.writeHead(200, { "Content-Type": "application/json" });
      return res.end(JSON.stringify({ pins: [{ id: "00000000-0000-0000-0000-000000000001" }] }));
    }
    if (req.method === "POST" && req.url === "/api/pins/00000000-0000-0000-0000-000000000001/renew") {
      res.writeHead(200, { "Content-Type": "application/json" });
      return res.end(JSON.stringify({ id: "00000000-0000-0000-0000-000000000001", expiresAt: 240001 }));
    }
    if (req.method === "GET" && req.url === "/api/pins/00000000-0000-0000-0000-000000000001/hold") {
      res.writeHead(200, { "Content-Type": "text/event-stream" });
      res.write("event: pinned\ndata: {}\n\n");
      req.on("close", () => {
        holdDisconnected = true;
      });
      return;
    }
    if (req.method === "DELETE" && req.url === "/api/pins/00000000-0000-0000-0000-000000000001?unload=immediate") {
      res.writeHead(200, { "Content-Type": "application/json" });
      return res.end(JSON.stringify({ released: true, id: "00000000-0000-0000-0000-000000000001" }));
    }
    res.writeHead(404);
    res.end();
  });

  await new Promise<void>((r) => server.listen(0, "127.0.0.1", () => r()));
  const base = `http://127.0.0.1:${(server.address() as AddressInfo).port}`;
  try {
    const client = new BackendClient(base, "studio-test");
    const pin = await client.createPin("lfm3", { onRelease: "immediate" });
    assert.equal(pin.id, "00000000-0000-0000-0000-000000000001");
    assert.equal((await client.listPins()).pins.length, 1);
    assert.equal((await client.renewPin(pin.id, 60_000)).expiresAt, 240001);

    const ac = new AbortController();
    const holdDone = client.holdPin(pin.id, ac.signal);
    await new Promise((r) => setTimeout(r, 30));
    ac.abort();
    await holdDone;
    await new Promise((r) => setTimeout(r, 30));
    assert.equal(holdDisconnected, true);

    const del = await client.releasePin(pin.id, "immediate");
    assert.deepEqual(del, { released: true, id: pin.id });
    assert.ok(seen.every((s) => s.includes("[studio-test]")));
  } finally {
    server.close();
  }
});

test("isRetryable503 retries transient conflicts but fails fast on insufficient_vram", () => {
  assert.equal(isRetryable503(new BackendError(503, "busy", { type: "resource_busy", retryAfterMs: 2000 })), true);
  assert.equal(isRetryable503(new BackendError(503, "pinned full", { type: "insufficient_vram", retryAfterMs: 5000 })), false);
});
