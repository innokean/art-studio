import assert from "node:assert/strict";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import { BackendError } from "./backend.ts";
import { allowedHosts, guard, snapThumbSize, startHttp } from "./http.ts";
import { StudioStore } from "./studio/store.ts";
import type { Studio } from "./studio/app.ts";

test("guard blocks DNS rebinding, cross-origin CSRF/no-cors POSTs, and OPTIONS, while allowing same-origin and dev origins", () => {
  const hosts = allowedHosts(["studio.local"]);

  // Unknown Host (DNS rebinding) -> 421
  assert.equal(guard({ method: "GET", url: "/api/state", headers: { host: "evil.example:8090" } }, hosts, 5173)?.[0], 421);

  // Cross-origin no-cors POST with text/plain -> 403 (Origin) and without Origin -> 415 (Content-Type)
  assert.equal(
    guard(
      { method: "POST", url: "/api/chat", headers: { host: "127.0.0.1:8090", origin: "https://evil.example", "content-type": "text/plain" } },
      hosts,
      5173,
    )?.[0],
    403,
  );
  assert.equal(
    guard({ method: "POST", url: "/api/chat", headers: { host: "127.0.0.1:8090", "content-type": "text/plain" } }, hosts, 5173)?.[0],
    415,
  );
  assert.equal(guard({ method: "POST", url: "/api/stop", headers: { host: "127.0.0.1:8090" } }, hosts, 5173)?.[0], 415);

  // OPTIONS -> 405
  assert.equal(guard({ method: "OPTIONS", url: "/api/chat", headers: { host: "127.0.0.1:8090" } }, hosts, 5173)?.[0], 405);

  // Same-origin (including custom SSH tunnel port and extraHost) -> allowed
  assert.equal(
    guard(
      { method: "POST", url: "/api/chat", headers: { host: "localhost:18090", origin: "http://localhost:18090", "content-type": "application/json" } },
      hosts,
      5173,
    ),
    null,
  );
  assert.equal(
    guard(
      { method: "GET", url: "/api/state", headers: { host: "studio.local:8090", origin: "https://studio.local:8090" } },
      hosts,
      5173,
    ),
    null,
  );

  // Vite dev origin -> allowed
  assert.equal(
    guard(
      { method: "POST", url: "/api/chat", headers: { host: "127.0.0.1:8090", origin: "http://localhost:5173", "content-type": "application/json" } },
      hosts,
      5173,
    ),
    null,
  );

  // Upload & utterance binary/media content types -> allowed; text/plain -> rejected
  assert.equal(guard({ method: "POST", url: "/api/upload", headers: { host: "127.0.0.1:8090", "content-type": "image/png" } }, hosts, 5173), null);
  assert.equal(guard({ method: "POST", url: "/api/upload", headers: { host: "127.0.0.1:8090", "content-type": "application/octet-stream" } }, hosts, 5173), null);
  assert.equal(guard({ method: "POST", url: "/api/upload", headers: { host: "127.0.0.1:8090", "content-type": "text/plain" } }, hosts, 5173)?.[0], 415);
  assert.equal(guard({ method: "POST", url: "/api/voice/utterance", headers: { host: "127.0.0.1:8090", "content-type": "audio/wav" } }, hosts, 5173), null);
});

test("snapThumbSize snaps arbitrary/invalid query values to fixed buckets", () => {
  assert.equal(snapThumbSize(null), 256);
  assert.equal(snapThumbSize("abc"), 256);
  assert.equal(snapThumbSize("-10"), 256);
  assert.equal(snapThumbSize("64"), 128);
  assert.equal(snapThumbSize("256"), 256);
  assert.equal(snapThumbSize("300"), 512);
  assert.equal(snapThumbSize("9999"), 1024);
});

test("startHttp serves ETags (304 on unchanged state), maps bad JSON to 400 and unreachable BackendError(0) to 502", async () => {
  const dir = mkdtempSync(join(tmpdir(), "studio-http-"));
  const store = new StudioStore(dir);
  let stateRev = 1;
  const fakeStudio = {
    store,
    state: () => ({ versions: [], regions: [], nextRegion: 1, activeModel: "qwen", ops: [], gpu: `idle-${stateRev}`, models: { generate: [], edit: [], enhance: [] }, thinking: "low", upscale: "lanczos", modelParams: {}, recipeDefaults: {}, samplers: [], voice: { speak: false, voice: null, autoSend: true, stt: null, tts: null, voices: [], sampleRate: 24000 } }),
    agent: {
      view: async () => ({ items: [], busy: false, tools: [] }),
      submit: async () => {
        throw new BackendError(0, "model-service unreachable");
      },
      reset: async () => {},
      stop: async () => {},
    },
    resolveModel: (m?: string) => m ?? "qwen",
    voice: { subscribe: () => () => {}, interrupt: () => {}, transcribe: async () => "" },
    hide: () => {},
    score: async () => ({ id: "p1", image: "v1", score: 5, at: "" }),
    updateSettings: async () => ({ thinking: "low", modelParams: {}, voice: { speak: false, voice: null, autoSend: true } }),
    importImage: async () => {
      throw new Error("unused");
    },
  } as unknown as Studio;

  const server = startHttp(fakeStudio, { host: "127.0.0.1", port: 0, devPort: 5173 });
  await new Promise<void>((resolve) => server.once("listening", () => resolve()));
  const addr = server.address();
  const port = typeof addr === "object" && addr ? addr.port : 0;
  const base = `http://127.0.0.1:${port}`;
  try {
    // ETag + 304 Not Modified
    const r1 = await fetch(`${base}/api/state`);
    assert.equal(r1.status, 200);
    const etag = r1.headers.get("etag");
    assert.ok(etag, "expected ETag header");
    const r2 = await fetch(`${base}/api/state`, { headers: { "If-None-Match": etag! } });
    assert.equal(r2.status, 304);
    stateRev = 2;
    const r3 = await fetch(`${base}/api/state`, { headers: { "If-None-Match": etag! } });
    assert.equal(r3.status, 200);

    // Malformed JSON -> 400
    const badJson = await fetch(`${base}/api/chat`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: "{not-json",
    });
    assert.equal(badJson.status, 400);

    // Reset reports the new chat start so the caller can avoid re-clearing later actions.
    store.state.chatStart = "2026-12-21T00:00:00.000Z";
    const reset = await fetch(`${base}/api/reset`, { method: "POST", headers: { "Content-Type": "application/json" }, body: "{}" });
    assert.equal(reset.status, 200);
    assert.deepEqual(await reset.json(), { ok: true, chatStart: store.state.chatStart });

    // BackendError(0) -> 502 (not 500)
    const down = await fetch(`${base}/api/chat`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ requestId: "req1", text: "hi", image: null }),
    });
    assert.equal(down.status, 502);
  } finally {
    await new Promise<void>((resolve) => server.close(() => resolve()));
    rmSync(dir, { recursive: true, force: true });
  }
});
