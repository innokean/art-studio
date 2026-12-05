import assert from "node:assert/strict";
import { createServer } from "node:http";
import { mkdtemp, readFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { setTimeout as delay } from "node:timers/promises";
import { test } from "node:test";
import { launch, probeBackend, type LaunchOptions } from "./start.ts";

const registry = {
  schemaVersion: 2,
  devices: [{ id: "gpu0", kind: "gpu", home: "qwen3.8" }],
  runtimes: [],
  recipes: [{ id: "fake", runtime: "sd-main", generate: true, edit: true, family: null, enhanceDefault: false, maxPixels: 1048576, maxInputImages: 3, sample: {}, unavailable: null }],
  profiles: [{ id: "qwen3.8", name: "Qwen 3.8", devices: ["gpu0"], context: 65536, slots: 2, persist: true, unavailable: null }],
  endpoints: { openai: { chat: { "qwen3.8-27b": "qwen3.8" }, stt: {}, tts: {} }, upstream: {}, roles: {} },
  limits: { maxQueuedTasks: 64 },
};
const status = { pid: process.pid, devices: [], activeTasks: 0 };

async function fixture(t: { after: (fn: () => Promise<void>) => void }, valid = true) {
  const server = createServer((req, res) => {
    res.setHeader("Content-Type", "application/json");
    res.end(JSON.stringify(!valid ? { unrelated: true } : req.url === "/api/registry" ? registry : status));
  });
  await new Promise<void>((res) => server.listen(0, "127.0.0.1", res));
  const port = (server.address() as { port: number }).port;
  t.after(async () => {
    await new Promise<void>((res) => server.close(() => res()));
  });
  return { server, url: `http://127.0.0.1:${port}`, port };
}

function options(url: string): LaunchOptions {
  return {
    root: process.cwd(),
    backendUrl: url,
    services: [{ name: "studio", args: ["-e", "process.exit(7)"] }],
    probeTimeoutMs: 100,
  };
}

async function scratch(t: { after: (fn: () => Promise<void>) => void }) {
  const dir = await mkdtemp(join(tmpdir(), "studio-launch-test-"));
  t.after(() => rm(dir, { recursive: true, force: true }));
  return dir;
}

async function waitFile(path: string) {
  for (let i = 0; i < 200; i++) {
    try {
      return await readFile(path, "utf8");
    } catch {
      await delay(10);
    }
  }
  throw new Error(`Timed out waiting for ${path}`);
}

test("attachment verifies model-service v2 registry/status and leaves the backend alive after client failure", async (t) => {
  const f = await fixture(t);
  await assert.rejects(launch(options(f.url)), /studio exited unexpectedly \(code 7\)/);
  assert.equal(await probeBackend(f.url), true);
});

test("an unrelated listener is refused rather than replaced", async (t) => {
  const f = await fixture(t, false);
  await assert.rejects(launch(options(f.url)), /not a model-service v2 registry/);
  assert.equal(f.server.listening, true);
});

test("registry HTTP errors and unhealthy status are refused", async (t) => {
  const f = await fixture(t);
  f.server.removeAllListeners("request");
  f.server.on("request", (_req, res) => {
    res.writeHead(503);
    res.end("unavailable");
  });
  await assert.rejects(launch(options(f.url)), /HTTP 503/);
  f.server.removeAllListeners("request");
  f.server.on("request", (req, res) => {
    res.end(JSON.stringify(req.url === "/api/registry" ? registry : { ok: true }));
  });
  await assert.rejects(launch(options(f.url)), /not a healthy model-service response/);
});

test("a nonresponding listener is not treated as an absent backend", async (t) => {
  const f = await fixture(t);
  f.server.removeAllListeners("request");
  t.after(async () => {
    f.server.closeAllConnections();
  });
  await assert.rejects(probeBackend(f.url, 20), /Cannot verify model-service/);
  f.server.closeAllConnections();
});

test("a missing backend fails without starting front-end children or a replacement backend", async (t) => {
  const f = await fixture(t);
  await new Promise<void>((res) => f.server.close(() => res()));
  await assert.rejects(launch(options(f.url)), /start it first/);
  assert.equal(await probeBackend(f.url), false);
});

test("studio children receive the verified backend URL", async (t) => {
  const f = await fixture(t);
  const config = options(f.url);
  config.services[0]!.args = [
    "-e",
    `
    if (process.env.STUDIO_BACKEND_URL !== ${JSON.stringify(f.url)}) process.exit(8);
    fetch(process.env.STUDIO_BACKEND_URL + '/api/registry').then(r => process.exit(r.ok ? 7 : 8));
  `,
  ];
  await assert.rejects(launch(config), /studio exited unexpectedly \(code 7\)/);
  assert.equal(await probeBackend(f.url), true);
});

test("spawn errors fail clearly", async (t) => {
  const f = await fixture(t);
  const dir = await scratch(t);
  const config = options(f.url);
  config.services[0]!.cwd = join(dir, "does-not-exist");
  await assert.rejects(launch(config), /studio failed to start/);
});

for (const signal of ["SIGINT", "SIGTERM"] as const) {
  test(`${signal} shuts down and awaits studio/Vite, but not the attached model-service`, async (t) => {
    const f = await fixture(t);
    const dir = await scratch(t);
    const config = options(f.url);
    config.services = ["studio", "Vite"].map((name) => ({
      name,
      args: [
        "-e",
        `
      const { writeFileSync } = require('node:fs');
      process.on('SIGTERM', () => setTimeout(() => {
        writeFileSync(${JSON.stringify(join(dir, name + "-stopped"))}, 'stopped'); process.exit(0);
      }, 50));
      writeFileSync(${JSON.stringify(join(dir, name + "-ready"))}, 'ready');
      setInterval(() => {}, 1000);
    `,
      ],
    }));
    const running = launch(config);
    await Promise.all(config.services.map((s) => waitFile(join(dir, s.name + "-ready"))));
    process.emit(signal);
    await running;
    for (const service of config.services) assert.equal(await readFile(join(dir, service.name + "-stopped"), "utf8"), "stopped");
    assert.equal(await probeBackend(f.url), true);
  });
}
