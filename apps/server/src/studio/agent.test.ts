import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import assert from "node:assert/strict";
import { BACKGROUND_CONTEXT } from "@earendil-works/chord/context";
import { compile } from "@earendil-works/pi-schema";
import { AZURE_PROVIDER, azureBackendModel, createBackendModels } from "../engines/llm-provider.ts";
import { StudioAgent, groundBox, modelFor, type AgentSetup } from "./agent.ts";
import type { Renderer } from "./renderer.ts";
import { StudioStore } from "./store.ts";

/** The agent against a backend address nothing listens on (port 9). */
function setup(llm?: AgentSetup["llm"]): AgentSetup {
  const m = { id: "qwen3.8-27b", name: "Qwen3.8", contextWindow: 131072 - 16384 };
  return {
    llm: llm ?? createBackendModels("http://127.0.0.1:9", "test", m, m),
    catalog: {
      generate: ["qwen-image-21"],
      edit: ["qwen-image-21"],
      family: {},
      enhanceDefault: {},
      sample: {},
      recipes: {},
      runtimeDevices: {},
      enhancers: {},
      maxImagePixels: 67_108_864,
    },
    defaults: { generateCandidates: 1, editCandidates: 1, editMegapixels: 1 },
  };
}

test("the generate tool accepts native dimensions above 2048 while retaining dimension alignment", async () => {
  const dir = mkdtempSync(join(tmpdir(), "studio-agent-size-"));
  const agent = new StudioAgent(new StudioStore(dir), {} as Renderer);
  try {
    await agent.open(setup());
    const tools = (await agent.root.agent(BACKGROUND_CONTEXT)).tools;
    const generate = tools.find((tool) => tool.name === "generate")!;
    const parameters = compile(generate.parameters);
    assert.equal(parameters.check({ prompt: "a kitten", width: 4096, height: 4096 }), true);
    assert.equal(parameters.check({ prompt: "a panorama", width: 8192, height: 2048 }), true);
    assert.equal(parameters.check({ prompt: "a kitten", width: 4097, height: 4096 }), false);
    assert.equal(parameters.check({ prompt: "a kitten", width: 496, height: 4096 }), false);
  } finally {
    await agent.harness?.close(BACKGROUND_CONTEXT);
    rmSync(dir, { recursive: true, force: true });
  }
});

test("a remote orchestrator configures the root conversation and judge on Azure", async () => {
  const dir = mkdtempSync(join(tmpdir(), "studio-agent-azure-"));
  const azure = { resourceName: "foundry", apiKey: "secret", contextWindow: 128000 };
  const remote = azureBackendModel("azure/planner", azure);
  const llm = createBackendModels("http://127.0.0.1:9", "test", remote, remote, undefined, "client", azure);
  const agent = new StudioAgent(new StudioStore(dir), {} as Renderer);
  try {
    await agent.open(setup(llm));
    const root = await agent.root.agent(BACKGROUND_CONTEXT);
    assert.equal(root.model?.provider, AZURE_PROVIDER);
    assert.equal(root.model?.modelId, "planner-orchestrator");
    assert.equal(agent.judge.provider, AZURE_PROVIDER);
    assert.equal(agent.judge.id, "planner-judge");
  } finally {
    await agent.harness?.close(BACKGROUND_CONTEXT);
    rmSync(dir, { recursive: true, force: true });
  }
});

test("the transcript keeps messages from before a head marker (new chat; compaction works the same way)", async () => {
  const dir = mkdtempSync(join(tmpdir(), "studio-agent-"));
  // No backend listens: the model call fails, but the user's message is committed first.
  const store = new StudioStore(dir);
  const agent = new StudioAgent(store, { cancelCurrent: async () => null } as unknown as Renderer);
  try {
    await agent.open(setup());
    const version = store.addVersion({ sha: "old", width: 1, height: 1, name: "old.png" });
    store.putRegions([{ label: "R1", version: version.id, x: 0, y: 0, w: 1, h: 1, note: "" }]);
    await agent.submit("req-1", "first message", null, [], "qwen-image-21");
    await agent.stop(); // the model call retries; end the run so the reset lands
    for (let i = 0; i < 50 && (await agent.view()).busy; i++) await new Promise((r) => setTimeout(r, 100));
    await agent.reset();
    const v = await agent.view();
    assert.deepEqual(
      v.items.filter((i) => i.role === "user" || i.role === "reset").map((i) => i.role === "user" ? i.text : "reset"),
      ["first message", "reset"],
    );
    assert.deepEqual(store.state.regions, [], "new chat clears stored regions");
    assert.equal(store.version(version.id), version, "new chat keeps gallery images");
  } finally {
    await agent.harness?.close(BACKGROUND_CONTEXT);
    rmSync(dir, { recursive: true, force: true });
  }
});

test("a run that ends without an answer shows a run-failure item in the chat view", async () => {
  const dir = mkdtempSync(join(tmpdir(), "studio-agent-failure-"));
  const agent = new StudioAgent(new StudioStore(dir), { cancelCurrent: async () => null } as unknown as Renderer);
  try {
    await agent.open(setup());
    await agent.submit("req-1", "first message", null, [], "qwen-image-21");
    await agent.stop(); // the model call retries; end the run without an answer
    for (let i = 0; i < 50 && (await agent.view()).busy; i++) await new Promise((r) => setTimeout(r, 100));
    const v = await agent.view();
    const failures = v.items.filter((i) => i.role === "error");
    assert.equal(failures.length, 1);
    assert.ok(failures[0]!.text.length > 0);
    assert.ok(["aborted", "model_error", "interrupted", "restart_limit"].includes(v.runFailure?.reason ?? ""));
  } finally {
    await agent.harness?.close(BACKGROUND_CONTEXT);
    rmSync(dir, { recursive: true, force: true });
  }
});

test("the transcript keeps all messages as Pi's window moves across resets", async () => {
  const dir = mkdtempSync(join(tmpdir(), "studio-agent-window-"));
  const agent = new StudioAgent(new StudioStore(dir), { cancelCurrent: async () => null } as unknown as Renderer);
  const expected: string[] = [];
  try {
    await agent.open(setup());
    for (let i = 0; i < 130; i++) {
      if (i === 60) {
        await agent.reset();
        expected.push("reset");
      }
      const text = `message ${i}`;
      await agent.root.submit({ type: "write", entry: { kind: "app.user", data: { text } } }, BACKGROUND_CONTEXT);
      expected.push(text);
      if (i === 75 || i === 100 || i === 129) {
        const view = await agent.view();
        assert.deepEqual(view.items.map((item) => item.role === "reset" ? "reset" : item.text), expected);
      }
    }
  } finally {
    await agent.harness?.close(BACKGROUND_CONTEXT);
    rmSync(dir, { recursive: true, force: true });
  }
});

test("groundBox turns a 0-1000 grounding answer into padded, clamped image pixels", () => {
  // 1024x768: x coords scale by W, y coords by H; 20 px padding (2% of the long side).
  assert.deepEqual(groundBox('{"bbox_2d": [100, 200, 300, 400]}', 1024, 768), { x: 82, y: 134, w: 245, h: 193 });
  // Padded and clamped at the edges.
  assert.deepEqual(groundBox('{"bbox_2d": [0, 0, 10, 10]}', 1024, 1024), { x: 0, y: 0, w: 30, h: 30 });
  assert.deepEqual(groundBox('{"bbox_2d": [990, 990, 1000, 1000]}', 1024, 1024), { x: 994, y: 994, w: 30, h: 30 });
  // Junk answers give no box.
  assert.equal(groundBox("I cannot find it", 1024, 768), undefined);
  assert.equal(groundBox('{"bbox_2d": [400, 400, 400, 400]}', 1024, 768), undefined);
  assert.equal(groundBox('{"bbox_2d": "somewhere"}', 1024, 768), undefined);
  // Qwen often answers with a list of labelled matches (fenced or not): the first match wins.
  assert.deepEqual(groundBox('```json\n[{"label": "left hand", "bbox_2d": [100, 200, 300, 400]}, {"label": "right hand", "bbox_2d": [500, 200, 700, 400]}]\n```', 1024, 768), { x: 82, y: 134, w: 245, h: 193 });
  assert.deepEqual(groundBox('[{"label": "left hand", "bbox_2d": [100, 200, 300, 400]}]', 1024, 768), { x: 82, y: 134, w: 245, h: 193 });
  // A plain object answer still parses (its bbox array must not be mistaken for the list form).
  assert.deepEqual(groundBox('{"bbox_2d": [100, 200, 300, 400]}', 1024, 768), { x: 82, y: 134, w: 245, h: 193 });
  // A list whose first match is junk falls through to the first usable one.
  assert.deepEqual(groundBox('[{"label": "nothing"}, {"bbox_2d": [100, 200, 300, 400]}]', 1024, 768), { x: 82, y: 134, w: 245, h: 193 });
});

test("modelFor: the tool's model, else the active one; a model without the capability is an error, never a substitute", () => {
  const edit = ["qwen-image-21", "flux3-klein"];
  assert.equal(modelFor("edit", edit, "flux3-klein", "z-image"), "flux3-klein");
  assert.equal(modelFor("edit", edit, undefined, "qwen-image-21"), "qwen-image-21");
  assert.throws(() => modelFor("edit", edit, undefined, "z-image"), /z-image cannot edit \(it is the active model\); pass model as one of: qwen-image-21, flux3-klein/);
  assert.throws(() => modelFor("edit", edit, "z-image", "qwen-image-21"), /z-image cannot edit; pass model/);
});
