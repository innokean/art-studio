import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { copyFileSync, mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { pathToFileURL } from "node:url";
import { test } from "node:test";
import { loadStudioConfig } from "../../../apps/server/src/config.ts";
import { repoRoot } from "./index.ts";

test("checkout dotenv loads from outside cwd, actual environment wins, and empty paths fail", (t) => {
  const dir = mkdtempSync(join(tmpdir(), "studio-env-test-"));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const target = join(dir, "packages/config/src/index.ts");
  mkdirSync(join(dir, "packages/config/src"), { recursive: true });
  copyFileSync(join(import.meta.dirname, "index.ts"), target);
  writeFileSync(join(dir, "package.json"), '{"type":"module"}');
  writeFileSync(join(dir, ".env"), "STUDIO_MODELS_DIR=dotenv-models\nSTUDIO_CONFIG=private/studio.json\n");
  const env = { ...process.env };
  delete env.NODE_TEST_CONTEXT;
  delete env.STUDIO_NO_DOTENV;
  delete env.STUDIO_MODELS_DIR;
  delete env.STUDIO_CONFIG;
  const run = (extra = {}) =>
    spawnSync(
      process.execPath,
      [
        "--input-type=module",
        "-e",
        `const c = await import(${JSON.stringify(pathToFileURL(target).href)}); console.log(JSON.stringify([c.modelsDir(), c.studioConfigPath()]));`,
      ],
      { cwd: tmpdir(), env: { ...env, ...extra }, encoding: "utf8" },
    );
  let child = run();
  assert.equal(child.status, 0, child.stderr);
  assert.deepEqual(JSON.parse(child.stdout), [join(dir, "dotenv-models"), join(dir, "private/studio.json")]);
  child = run({ STUDIO_MODELS_DIR: "environment-models", STUDIO_CONFIG: "environment-studio.json" });
  assert.equal(child.status, 0, child.stderr);
  assert.equal(JSON.parse(child.stdout)[0], join(dir, "environment-models"));
  assert.equal(JSON.parse(child.stdout)[1], join(dir, "environment-studio.json"));
  child = run({ STUDIO_MODELS_DIR: "" });
  assert.notEqual(child.status, 0);
  assert.match(child.stderr, /STUDIO_MODELS_DIR must not be empty/);
  child = run({ STUDIO_CONFIG: "" });
  assert.notEqual(child.status, 0);
  assert.match(child.stderr, /STUDIO_CONFIG must not be empty/);
});

test("studio settings resolve source prompts and HF resources, honoring new names over aliases", (t) => {
  const dir = mkdtempSync(join(tmpdir(), "studio-config-test-"));
  const env = { ...process.env };
  t.after(() => {
    for (const key of Object.keys(process.env)) if (!(key in env)) delete process.env[key];
    Object.assign(process.env, env);
    rmSync(dir, { recursive: true, force: true });
  });
  process.env.STUDIO_MODELS_DIR = join(dir, "models");
  process.env.STUDIO_DATA = "";
  process.env.STUDIO_DATA_DIR = "configured-data";
  process.env.STUDIO_BACKEND = "";
  process.env.STUDIO_BACKEND_URL = "http://127.0.0.1:18195";
  const path = join(dir, "studio.json");
  writeFileSync(path, JSON.stringify({ prompts: { qwenT2I: "config/prompts/test.txt" }, lama: "hf://example/lama/lama.onnx" }));
  process.env.STUDIO_CONFIG = path;
  const cfg = loadStudioConfig();
  assert.equal(cfg.backend, "http://127.0.0.1:18195");
  assert.equal(cfg.dataDir, join(repoRoot, "configured-data"));
  assert.equal(cfg.prompts.qwenT2I, join(repoRoot, "config/prompts/test.txt"));
  assert.equal(cfg.lama, join(dir, "models/hf/example/lama/lama.onnx"));
  const explicit = join(dir, "explicit.json");
  writeFileSync(explicit, JSON.stringify({ lama: "hf://example/other/explicit.onnx" }));
  assert.equal(loadStudioConfig(explicit).lama, join(dir, "models/hf/example/other/explicit.onnx"));
});
