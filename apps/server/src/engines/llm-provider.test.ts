import assert from "node:assert/strict";
import { test } from "node:test";
import { normalizeContext } from "@earendil-works/pi-ai";
import {
  AZURE_PROVIDER,
  LOCAL_PROVIDER,
  azureBackendModel,
  azureBaseUrl,
  createBackendModels,
  validateAzureAccess,
  type BackendModel,
} from "./llm-provider.ts";

const local: BackendModel = { id: "local", name: "Local", contextWindow: 131072 };
const azure = { resourceName: "foundry", apiKey: "secret", contextWindow: 128000 };

function context() {
  return normalizeContext({
    systemPrompt: "Judge the image",
    messages: [{ role: "user", timestamp: Date.now(), content: "review" }],
  });
}

test("a local orchestrator can use an Azure judge without registering a local judge", () => {
  const llm = createBackendModels("http://127.0.0.1:9", "session", local, azureBackendModel("azure/critic", azure), undefined, "client", azure);
  assert.equal(llm.orchestrator.provider, LOCAL_PROVIDER);
  assert.equal(llm.judge.provider, AZURE_PROVIDER);
  assert.equal(llm.judge.id, "critic-judge");
  assert.equal(llm.orchestrator.headers?.["X-Session-Id"], "session");
  assert.deepEqual(llm.models.getProvider(LOCAL_PROVIDER)?.getModels().map((m) => m.id).sort(), ["local", "local-side"]);
  assert.deepEqual(llm.models.getProvider(AZURE_PROVIDER)?.getModels().map((m) => m.id), ["critic-judge"]);
  assert.equal(llm.judgeApi, llm.models, "one-shot reviews use the same auth-aware models collection");
});

test("a remote orchestrator can use a local judge", () => {
  const remote = azureBackendModel("azure/planner", azure);
  const llm = createBackendModels("http://127.0.0.1:9", "session", remote, local, undefined, "client", azure);
  assert.equal(llm.orchestrator.provider, AZURE_PROVIDER);
  assert.equal(llm.judge.provider, LOCAL_PROVIDER);
  assert.equal(llm.judge.headers?.["X-Session-Id"], "session:judge");
  assert.deepEqual(llm.models.getProvider(LOCAL_PROVIDER)?.getModels().map((m) => m.id), ["local-judge"]);
  assert.deepEqual(llm.models.getProvider(AZURE_PROVIDER)?.getModels().map((m) => m.id).sort(), ["planner-orchestrator", "planner-side"]);
});

test("two remote roles can share a deployment without model id collisions", () => {
  const remote = azureBackendModel("azure/shared", azure);
  const llm = createBackendModels("http://127.0.0.1:9", "session", remote, remote, undefined, "client", azure);
  assert.deepEqual([llm.orchestrator.id, llm.judge.id, llm.side.id], ["shared-orchestrator", "shared-judge", "shared-side"]);
  assert.equal(llm.models.getProvider(AZURE_PROVIDER)?.getModels().length, 3);
  assert.equal(llm.models.getProvider(LOCAL_PROVIDER), undefined);
  assert.equal(llm.orchestrator.headers?.["X-Client-Id"], undefined);
  assert.equal(llm.judge.headers?.["X-Client-Id"], undefined);
});

test("orchestrator and judge can select different Foundry deployments", () => {
  const orchestrator = azureBackendModel("azure/planner", azure);
  const judge = azureBackendModel("azure/critic", azure);
  const llm = createBackendModels("http://127.0.0.1:9", "session", orchestrator, judge, undefined, "client", azure);
  assert.deepEqual([llm.orchestrator.id, llm.judge.id, llm.side.id], ["planner-orchestrator", "critic-judge", "planner-side"]);
  assert.deepEqual(llm.models.getProvider(AZURE_PROVIDER)?.getModels().map((m) => m.id).sort(), ["critic-judge", "planner-orchestrator", "planner-side"]);
});

test("Azure chat requests use the deployment URL, api-key auth, and deployment payload model", async () => {
  const config = { ...azure, api: "chat" as const };
  const llm = createBackendModels("http://127.0.0.1:9", "session", local, azureBackendModel("azure/critic", config), undefined, "client", config);
  let captured: { url: string; method: string; redirect: RequestRedirect; headers: Record<string, string>; body: Record<string, unknown> } | undefined;
  const fetch = async (input: RequestInfo | URL, init?: RequestInit) => {
    const request = input instanceof Request ? input : new Request(input, init);
    captured = { url: request.url, method: request.method, redirect: request.redirect, headers: Object.fromEntries(request.headers), body: JSON.parse(await request.text()) };
    const chunk = (choices: unknown[], usage?: unknown) => `data: ${JSON.stringify({ id: "chatcmpl-1", object: "chat.completion.chunk", created: 1, model: "critic", choices, usage })}\n\n`;
    return new Response(
      chunk([{ index: 0, delta: { role: "assistant", content: "ok" }, finish_reason: null }]) +
        chunk([{ index: 0, delta: {}, finish_reason: "stop" }], { prompt_tokens: 2, completion_tokens: 3, total_tokens: 5 }) +
        "data: [DONE]\n\n",
      { status: 200, headers: { "content-type": "text/event-stream" } },
    );
  };
  const result = await llm.judgeApi.completeSimple(llm.judge, context(), { fetch });
  assert.equal(result.content[0]?.type, "text");
  assert.equal(result.content[0]?.type === "text" ? result.content[0].text : "", "ok");
  assert.equal(result.usage.input, 2);
  assert.equal(result.usage.output, 3);
  assert.ok(captured);
  assert.equal(captured.url, "https://foundry.openai.azure.com/openai/deployments/critic/chat/completions?api-version=2024-10-21");
  assert.equal(captured.method, "POST");
  assert.equal(captured.redirect, "manual");
  assert.equal(captured.headers["api-key"], "secret");
  assert.equal(captured.headers.authorization, undefined);
  assert.equal(captured.headers["x-client-id"], undefined);
  assert.equal(captured.body.model, "critic");
  assert.equal(captured.body.max_completion_tokens, 16384);
  assert.equal("max_tokens" in captured.body, false);
});

test("Azure Responses requests retain the configured endpoint and deployment through streamSimple", async () => {
  const config = { ...azure, api: "responses" as const, apiVersion: "v1" };
  const llm = createBackendModels("http://127.0.0.1:9", "session", local, azureBackendModel("azure/critic", config), undefined, "client", config);
  let captured: { url: string; apiKey?: string; body: Record<string, unknown> } | undefined;
  const fetch = async (input: RequestInfo | URL, init?: RequestInit) => {
    const request = input instanceof Request ? input : new Request(input, init);
    captured = { url: request.url, apiKey: request.headers.get("api-key") ?? undefined, body: JSON.parse(await request.text()) };
    return new Response("stop", { status: 500 });
  };
  for await (const _event of llm.judgeApi.streamSimple(llm.judge, context(), { fetch })) {
    // The response is deliberately invalid; the request is the contract under test.
  }
  assert.ok(captured);
  assert.equal(captured.url, "https://foundry.openai.azure.com/openai/v1/responses?api-version=v1");
  assert.equal(captured.apiKey, "secret");
  assert.equal(captured.body.model, "critic");
});

test("new Foundry resource endpoints use v1 routes without api-version", async () => {
  for (const api of ["responses", "chat"] as const) {
    const config = { baseUrl: "https://foundry-name.services.ai.azure.com", apiKey: "secret", apiVersion: "v1", contextWindow: 128000, api };
    const llm = createBackendModels("http://127.0.0.1:9", "session", local, azureBackendModel("azure/gpt-6-sol", config), undefined, "client", config);
    let captured: { url: string; apiKey?: string; body: Record<string, unknown> } | undefined;
    const fetch = async (input: RequestInfo | URL, init?: RequestInit) => {
      const request = input instanceof Request ? input : new Request(input, init);
      captured = { url: request.url, apiKey: request.headers.get("api-key") ?? undefined, body: JSON.parse(await request.text()) };
      if (api === "chat") {
        const chunk = (choices: unknown[], usage?: unknown) => `data: ${JSON.stringify({ id: "chatcmpl-1", object: "chat.completion.chunk", created: 1, model: "gpt-6-sol", choices, usage })}\n\n`;
        return new Response(
          chunk([{ index: 0, delta: { role: "assistant", content: "ok" }, finish_reason: null }]) +
            chunk([{ index: 0, delta: {}, finish_reason: "stop" }], { prompt_tokens: 2, completion_tokens: 3, total_tokens: 5 }) +
            "data: [DONE]\n\n",
          { status: 200, headers: { "content-type": "text/event-stream" } },
        );
      }
      return new Response("stop", { status: 500 });
    };
    if (api === "chat") await llm.judgeApi.completeSimple(llm.judge, context(), { fetch });
    else for await (const _event of llm.judgeApi.streamSimple(llm.judge, context(), { fetch })) {
      // The request is the contract under test; the response is deliberately invalid.
    }
    assert.ok(captured);
    assert.equal(captured.url, `https://foundry-name.services.ai.azure.com/openai/v1/${api === "chat" ? "chat/completions" : "responses"}`);
    assert.equal(captured.apiKey, "secret");
    assert.equal(captured.body.model, "gpt-6-sol");
  }
  assert.equal(
    azureBaseUrl({ baseUrl: "https://foundry-name.services.ai.azure.com/api/projects/demo" }),
    "https://foundry-name.services.ai.azure.com/api/projects/demo/openai/v1",
  );
  assert.equal(
    azureBaseUrl({ baseUrl: "https://foundry-name.services.ai.azure.com/api/projects/demo/openai" }),
    "https://foundry-name.services.ai.azure.com/api/projects/demo/openai/v1",
  );
  assert.equal(
    azureBaseUrl({ baseUrl: "https://foundry-name.services.ai.azure.com/api/projects/demo/openai/v1/responses?api-version=v1" }),
    "https://foundry-name.services.ai.azure.com/api/projects/demo/openai/v1",
  );
});

test("Azure role references require a deployment, endpoint, and API key", () => {
  assert.throws(() => azureBackendModel("azure/", azure), /Invalid Azure deployment/);
  assert.throws(() => azureBackendModel("azure/critic", undefined), /AZURE_OPENAI_BASE_URL/);
  assert.throws(() => azureBackendModel("azure/critic", { baseUrl: "https://foundry-name.services.ai.azure.com" }), /AZURE_OPENAI_API_KEY/);
});

test("reasoning-enabled Responses models omit reasoning when called with off", async () => {
  const config = { baseUrl: "https://foundry-name.services.ai.azure.com", apiKey: "secret", api: "responses" as const, reasoning: true, contextWindow: 128000 };
  const llm = createBackendModels("http://127.0.0.1:9", "session", azureBackendModel("azure/gpt-6-astra", config), local, undefined, "client", config);
  let body: Record<string, unknown> | undefined;
  const fetch = async (input: RequestInfo | URL, init?: RequestInit) => {
    const request = input instanceof Request ? input : new Request(input, init);
    body = JSON.parse(await request.text());
    return new Response("stop", { status: 500 });
  };
  for await (const _event of llm.models.streamSimple(llm.side, context(), { reasoning: "off", fetch } as never)) {
    // Request payload is the contract under test.
  }
  assert.ok(body);
  assert.equal("reasoning" in body, false);
});

test("validateAzureAccess checks deployments and falls back to /models", async () => {
  const config = { baseUrl: "https://foundry-name.services.ai.azure.com", apiKey: "secret" };
  await validateAzureAccess(config, ["gpt-6-astra"], async (input) => {
    assert.equal(String(input), "https://foundry-name.services.ai.azure.com/openai/deployments?api-version=2023-03-15-preview");
    return new Response(JSON.stringify({ data: [{ id: "gpt-6-astra" }] }), { status: 200 });
  });
  await assert.rejects(
    validateAzureAccess(config, ["missing"], async () => new Response(JSON.stringify({ data: [{ id: "gpt-6-astra" }] }), { status: 200 })),
    /deployment not found: missing/,
  );
  await assert.rejects(
    validateAzureAccess(config, ["gpt-6-astra"], async () => new Response("nope", { status: 401 })),
    /rejected AZURE_OPENAI_API_KEY/,
  );
  const seen: string[] = [];
  await validateAzureAccess(config, ["gpt-6-astra"], async (input) => {
    seen.push(String(input));
    return seen.length === 1 ? new Response("not found", { status: 404 }) : new Response(JSON.stringify({ data: [] }), { status: 200 });
  });
  assert.deepEqual(seen, [
    "https://foundry-name.services.ai.azure.com/openai/deployments?api-version=2023-03-15-preview",
    "https://foundry-name.services.ai.azure.com/openai/v1/models",
  ]);
});
