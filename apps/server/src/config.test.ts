import assert from "node:assert/strict";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import { loadStudioConfig } from "./config.ts";

function withoutAzureEnv(t: { after: (fn: () => void) => void }) {
  const saved = new Map<string, string | undefined>();
  for (const key of Object.keys(process.env)) {
    if (key.startsWith("AZURE_") || key.startsWith("STUDIO_AZURE_")) {
      saved.set(key, process.env[key]);
      delete process.env[key];
    }
  }
  t.after(() => {
    for (const key of Object.keys(process.env)) {
      if ((key.startsWith("AZURE_") || key.startsWith("STUDIO_AZURE_")) && !saved.has(key)) delete process.env[key];
    }
    for (const [key, value] of saved) {
      if (value === undefined) delete process.env[key];
      else process.env[key] = value;
    }
  });
}

test("Azure config reads the API key only from AZURE_OPENAI_API_KEY", (t) => {
  withoutAzureEnv(t);
  const dir = mkdtempSync(join(tmpdir(), "studio-azure-config-"));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const path = join(dir, "studio.json");
  writeFileSync(
    path,
    JSON.stringify({
      orchestrator: "qwen3.8",
      judge: "azure/critic",
      azure: {
        resourceName: "foundry",
        api: "chat",
        apiVersion: "2024-10-21",
        contextWindow: 64000,
        reasoning: true,
      },
    }),
  );
  process.env.AZURE_OPENAI_API_KEY = "environment-secret";
  process.env.STUDIO_AZURE_API_KEY = "must-not-be-used";
  const cfg = loadStudioConfig(path);
  assert.equal(cfg.judge, "azure/critic");
  assert.deepEqual(cfg.azure, {
    resourceName: "foundry",
    apiKey: "environment-secret",
    apiVersion: "2024-10-21",
    contextWindow: 64000,
    api: "chat",
    reasoning: true,
  });
});

test("Azure config ignores alternate key files and STUDIO_AZURE_API_KEY", (t) => {
  withoutAzureEnv(t);
  const dir = mkdtempSync(join(tmpdir(), "studio-azure-key-"));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const keyFile = join(dir, "foundry.key");
  writeFileSync(keyFile, "file-secret\n");
  const path = join(dir, "studio.json");
  writeFileSync(path, JSON.stringify({ azure: { resourceName: "foundry", apiKeyFile: keyFile } }));
  process.env.STUDIO_AZURE_API_KEY = "alternate-secret";
  const cfg = loadStudioConfig(path);
  assert.equal(cfg.azure?.apiKey, undefined);
});

test("Azure environment settings override file settings", (t) => {
  withoutAzureEnv(t);
  const dir = mkdtempSync(join(tmpdir(), "studio-azure-env-"));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const path = join(dir, "studio.json");
  writeFileSync(path, JSON.stringify({ azure: { resourceName: "file-resource", baseUrl: "https://file-resource.openai.azure.com", api: "chat" } }));
  process.env.AZURE_OPENAI_API_KEY = "environment-secret";
  process.env.AZURE_OPENAI_RESOURCE_NAME = "environment-resource";
  process.env.STUDIO_AZURE_API = "responses";
  process.env.STUDIO_AZURE_CONTEXT_WINDOW = "32000";
  const cfg = loadStudioConfig(path);
  assert.deepEqual(cfg.azure, {
    resourceName: "environment-resource",
    apiKey: "environment-secret",
    contextWindow: 32000,
    api: "responses",
    reasoning: false,
  });
});

test("Azure Foundry base URL environment variables are recognized", (t) => {
  withoutAzureEnv(t);
  const dir = mkdtempSync(join(tmpdir(), "studio-azure-url-"));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const path = join(dir, "studio.json");
  writeFileSync(path, JSON.stringify({ azure: { api: "responses" } }));
  process.env.AZURE_OPENAI_BASE_URL = "https://foundry-name.services.ai.azure.com";
  process.env.AZURE_OPENAI_API_KEY = "environment-secret";
  const cfg = loadStudioConfig(path);
  assert.equal(cfg.azure?.baseUrl, "https://foundry-name.services.ai.azure.com");
  assert.equal(cfg.azure?.apiKey, "environment-secret");
});

test("empty Azure env vars do not shadow fallbacks", (t) => {
  withoutAzureEnv(t);
  const dir = mkdtempSync(join(tmpdir(), "studio-azure-empty-"));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const path = join(dir, "studio.json");
  writeFileSync(path, JSON.stringify({ judge: "azure/critic", azure: { resourceName: "file-resource" } }));
  process.env.AZURE_OPENAI_BASE_URL = "   ";
  process.env.AZURE_OPENAI_ENDPOINT = "https://foundry-name.services.ai.azure.com/openai/v1";
  process.env.AZURE_OPENAI_API_KEY = "environment-secret";
  const cfg = loadStudioConfig(path);
  assert.equal(cfg.azure?.baseUrl, "https://foundry-name.services.ai.azure.com/openai/v1");
  assert.equal(cfg.azure?.resourceName, undefined);
});

test("Azure settings are validated only when an azure/ role is selected", (t) => {
  withoutAzureEnv(t);
  const dir = mkdtempSync(join(tmpdir(), "studio-azure-validate-"));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const localPath = join(dir, "local.json");
  writeFileSync(localPath, JSON.stringify({ orchestrator: "qwen3.8", judge: "none", azure: { resourceName: "foundry" } }));
  process.env.STUDIO_AZURE_API = "invalid";
  process.env.STUDIO_AZURE_CONTEXT_WINDOW = "nope";
  process.env.STUDIO_AZURE_REASONING = "yes";
  const localCfg = loadStudioConfig(localPath);
  assert.equal(localCfg.azure?.api, "responses");
  assert.equal(localCfg.azure?.contextWindow, 128000);
  assert.equal(localCfg.azure?.reasoning, false);

  const azurePath = join(dir, "azure.json");
  writeFileSync(azurePath, JSON.stringify({ orchestrator: "qwen3.8", judge: "azure/critic", azure: { resourceName: "foundry" } }));
  assert.throws(() => loadStudioConfig(azurePath), /AZURE_OPENAI_API_KEY/);

  process.env.AZURE_OPENAI_API_KEY = "secret";
  assert.throws(() => loadStudioConfig(azurePath), /STUDIO_AZURE_API/);
  process.env.STUDIO_AZURE_API = "responses";
  assert.throws(() => loadStudioConfig(azurePath), /STUDIO_AZURE_CONTEXT_WINDOW/);
  process.env.STUDIO_AZURE_CONTEXT_WINDOW = "128000";
  assert.throws(() => loadStudioConfig(azurePath), /STUDIO_AZURE_REASONING/);
  process.env.STUDIO_AZURE_REASONING = "true";
  assert.equal(loadStudioConfig(azurePath).azure?.reasoning, true);
});
