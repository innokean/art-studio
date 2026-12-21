import {
  createModels,
  createProvider,
  type Api,
  type AuthContext,
  type FetchFunction,
  type Model,
  type Models,
  type MutableModels,
  type ProviderStreams,
} from "@earendil-works/pi-ai";
import { azureOpenAIResponsesApi } from "@earendil-works/pi-ai/api/azure-openai-responses.lazy";
import { openAICompletionsApi } from "@earendil-works/pi-ai/api/openai-completions.lazy";
import type { AzureFoundryConfig } from "../../../../packages/config/src/index.ts";

/**
 * pi-ai provider for model-service's OpenAI-compatible `/v1`.
 * Sends both `X-Session-Id` (for slot-0 KV persistence) and `X-Client-Id` (so chat, voice,
 * blobs, and render tasks share one single-client exclusivity session).
 */
export const LOCAL_PROVIDER = "model-service";
export const AZURE_PROVIDER = "azure";
export const AZURE_CHAT_API = "azure-openai-completions";
export const AZURE_RESPONSES_API = "azure-openai-responses";

export type StudioModel = Model<Api>;

export interface BackendModel {
  /** The public model id, or an Azure deployment name for a remote model. */
  id: string;
  name: string;
  /** The context window model-service advertises, or the configured Azure deployment window. */
  contextWindow: number;
  /** Omitted for model-service; Azure Foundry uses the `azure` provider. */
  provider?: string;
  /** Azure API selection; local models always use OpenAI-compatible completions. */
  api?: Api;
  baseUrl?: string;
  /** The actual Azure deployment, kept separately from the internal role-suffixed model id. */
  deployment?: string;
  reasoning?: boolean;
}

export interface BackendLlm {
  models: MutableModels;
  orchestrator: StudioModel;
  judge: StudioModel;
  /** The orchestrator's model without tools, for one-off requests such as grounding. */
  side: StudioModel;
  /** Models collection used for one-shot judge calls outside pi-durable (portfolio reviews). */
  judgeApi: Models;
}

const ROLE_SUFFIX = /-(judge|side)$/;
type AzureDeploymentModel = StudioModel & { deployment: string };

function localModel(baseUrl: string, m: BackendModel, id: string, name: string, session: string, clientId: string): StudioModel {
  return {
    id,
    name,
    api: "openai-completions",
    provider: LOCAL_PROVIDER,
    baseUrl: `${baseUrl}/v1`,
    headers: { "X-Session-Id": session, "X-Client-Id": clientId },
    reasoning: true,
    input: ["text", "image"],
    cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
    contextWindow: m.contextWindow,
    maxTokens: m.contextWindow >= 65536 ? 16384 : 8192,
    compat: { supportsDeveloperRole: false, supportsReasoningEffort: false, supportsStore: false, thinkingFormat: "qwen-chat-template" },
  } as StudioModel;
}

function deploymentOf(model: StudioModel): string {
  const deployment = (model as Partial<AzureDeploymentModel>).deployment;
  if (!deployment) throw new Error(`Azure model ${model.id} has no deployment name`);
  return deployment;
}

function isFoundryResourceHost(hostname: string): boolean {
  return hostname === "services.ai.azure.com" || hostname.endsWith(".services.ai.azure.com");
}

function isFoundryResourceEndpoint(baseUrl: string): boolean {
  return isFoundryResourceHost(new URL(baseUrl).hostname);
}

/** Normalize a Foundry resource or project endpoint to the base path used by the API adapters. */
export function azureBaseUrl(config: AzureFoundryConfig): string {
  const configured = config.baseUrl ?? (config.resourceName ? `https://${config.resourceName}.openai.azure.com` : undefined);
  if (!configured) throw new Error("Azure Foundry requires azure.resourceName or azure.baseUrl");
  let url: URL;
  try {
    url = new URL(configured);
  } catch {
    throw new Error(`Invalid Azure Foundry base URL: ${configured}`);
  }
  if (url.protocol !== "https:" && url.protocol !== "http:") throw new Error(`Invalid Azure Foundry base URL: ${configured}`);
  const foundryResource = isFoundryResourceHost(url.hostname);
  const azureHost = url.hostname.endsWith(".openai.azure.com") || url.hostname.endsWith(".cognitiveservices.azure.com") || url.hostname.endsWith(".ai.azure.com");
  const normalizedPath = url.pathname.replace(/\/+$/, "");
  if (foundryResource) {
    // New Foundry endpoints use OpenAI v1 routes, optionally below /api/projects/<project>.
    let basePath = normalizedPath;
    for (const suffix of ["/responses", "/chat/completions"]) {
      if (basePath.endsWith(suffix)) {
        basePath = basePath.slice(0, -suffix.length);
        break;
      }
    }
    if (basePath.endsWith("/openai")) basePath = basePath.slice(0, -"/openai".length);
    url.pathname = basePath.endsWith("/openai/v1") ? basePath : `${basePath}/openai/v1`;
  } else if (azureHost || normalizedPath === "" || normalizedPath === "/") {
    url.pathname = "/openai/v1";
  } else {
    url.pathname = normalizedPath;
  }
  url.search = "";
  url.hash = "";
  return url.toString().replace(/\/+$/, "");
}

function backendIds(api: ProviderStreams): ProviderStreams {
  const wrap = <O extends { onPayload?: (p: unknown, m: Model<Api>) => unknown }>(options?: O): O =>
    ({
      ...options,
      onPayload: async (payload: unknown, m: Model<Api>) => {
        const p = ((await options?.onPayload?.(payload, m)) ?? payload) as Record<string, unknown>;
        return { ...p, model: String(p.model).replace(ROLE_SUFFIX, "") };
      },
    }) as O;
  return {
    ...api,
    stream: (m, context, options) => api.stream(m, context, wrap(options)),
    streamSimple: (m, context, options) => api.streamSimple(m, context, wrap(options)),
  };
}

/** Azure Chat Completions, using pi-ai's normalized OpenAI completion stream. */
function azureChatStreams(api: ProviderStreams, config: AzureFoundryConfig): ProviderStreams {
  const wrap = <O extends { fetch?: FetchFunction; onPayload?: (p: unknown, m: Model<Api>) => unknown }>(options: O | undefined, model: StudioModel): O =>
    ({
      ...options,
      fetch: azureFetch(config, deploymentOf(model), options?.fetch, isFoundryResourceEndpoint(model.baseUrl ?? azureBaseUrl(config))),
      onPayload: async (payload: unknown, m: Model<Api>) => {
        const p = ((await options?.onPayload?.(payload, m)) ?? payload) as Record<string, unknown>;
        // The internal id carries the role for usage accounting; Azure needs the deployment.
        return { ...p, model: deploymentOf(m) };
      },
    }) as O;
  return {
    stream: (m, context, options) => api.stream(m, context, wrap(options, m)),
    streamSimple: (m, context, options) => api.streamSimple(m, context, wrap(options, m)),
  };
}

/** Azure Responses API uses the Azure SDK, which supplies the endpoint and api-key header. */
function azureResponsesStreams(api: ProviderStreams, config: AzureFoundryConfig): ProviderStreams {
  const wrap = <O extends { fetch?: FetchFunction; env?: Record<string, string>; onPayload?: (p: unknown, m: Model<Api>) => unknown }>(options: O | undefined, model: StudioModel): O =>
    ({
      ...options,
      azureApiVersion: config.apiVersion ?? "v1",
      azureBaseUrl: model.baseUrl,
      azureDeploymentName: deploymentOf(model),
      fetch: azureFetch(config, deploymentOf(model), options?.fetch, isFoundryResourceEndpoint(model.baseUrl ?? azureBaseUrl(config))),
      // streamSimple's base-options builder retains env, but drops the Azure-specific fields above.
      env: {
        ...options?.env,
        AZURE_OPENAI_BASE_URL: model.baseUrl ?? azureBaseUrl(config),
        AZURE_OPENAI_API_VERSION: config.apiVersion ?? "v1",
        AZURE_OPENAI_DEPLOYMENT_NAME_MAP: `${model.id}=${deploymentOf(model)}`,
      },
      onPayload: async (payload: unknown, m: Model<Api>) => {
        const p = ((await options?.onPayload?.(payload, m)) ?? payload) as Record<string, unknown>;
        const next: Record<string, unknown> = { ...p, model: deploymentOf(m) };
        // Models like gpt-6.1-sol and gpt-6-astra reject reasoning.effort="none" with HTTP 400;
        // omit reasoning when a caller passes "off" (e.g. mark_region).
        if ((next.reasoning as { effort?: unknown } | undefined)?.effort === "none") delete next.reasoning;
        return next;
      },
    }) as unknown as O;
  return {
    stream: (m, context, options) => api.stream(m, context, wrap(options, m)),
    streamSimple: (m, context, options) => api.streamSimple(m, context, wrap(options, m)),
  };
}

/**
 * Adapt SDK requests to the selected Foundry endpoint and API-key header. Legacy Azure OpenAI
 * chat requests use /openai/deployments/<deployment>/chat/completions; new Foundry resource and
 * project endpoints already use /openai/v1/chat/completions and do not require api-version.
 */
function azureFetch(config: AzureFoundryConfig, deployment: string, fallback?: FetchFunction, foundryResource = false): FetchFunction {
  return async (input, init) => {
    const request = new Request(input, init);
    const url = new URL(request.url);
    const chatPath = "/chat/completions";
    if (!foundryResource && url.pathname.endsWith(chatPath) && !url.pathname.includes("/deployments/")) {
      const prefix = url.pathname.slice(0, -chatPath.length).replace(/\/(?:openai\/)?v1$/, "");
      url.pathname = `${prefix}/openai/deployments/${encodeURIComponent(deployment)}/chat/completions`;
      url.searchParams.set("api-version", config.apiVersion ?? "2024-10-21");
    }
    if (foundryResource) {
      // Foundry's /openai/v1 resource routes do not use the legacy api-version query.
      url.searchParams.delete("api-version");
    }
    // Constructing from the original Request preserves its method, body, signal and streaming flags.
    const authorization = request.headers.get("authorization");
    const hasBearer = Boolean(authorization?.startsWith("Bearer "));
    const needsManualRedirect = hasBearer || request.headers.has("api-key");
    const azureRequest = new Request(
      url,
      needsManualRedirect ? new Request(request, { redirect: "manual" }) : (request as unknown as RequestInit),
    );
    if (hasBearer) {
      azureRequest.headers.set("api-key", authorization!.slice("Bearer ".length));
      azureRequest.headers.delete("authorization");
    }
    return (fallback ?? globalThis.fetch)(azureRequest);
  };
}

function azureModel(m: BackendModel, id: string, name: string, config: AzureFoundryConfig): AzureDeploymentModel {
  const api = m.api ?? (config.api === "chat" ? AZURE_CHAT_API : AZURE_RESPONSES_API);
  const reasoning = m.reasoning ?? config.reasoning ?? false;
  return {
    id,
    name,
    api,
    provider: AZURE_PROVIDER,
    baseUrl: m.baseUrl ?? azureBaseUrl(config),
    reasoning,
    input: ["text", "image"],
    cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
    contextWindow: m.contextWindow,
    maxTokens: Math.max(1, Math.min(16384, m.contextWindow)),
    compat:
      api === AZURE_RESPONSES_API
        ? { supportsStrictMode: false, supportsStore: false }
        : { supportsDeveloperRole: false, supportsReasoningEffort: reasoning, supportsStore: false, thinkingFormat: "openai" },
    deployment: m.deployment ?? m.id,
  } as AzureDeploymentModel;
}

function makeModel(m: BackendModel, id: string, name: string, session: string, clientId: string, baseUrl: string, azure?: AzureFoundryConfig): StudioModel {
  if (m.provider === AZURE_PROVIDER) {
    if (!azure) throw new Error("Azure Foundry configuration is required for azure/<deployment> role selections");
    return azureModel(m, id, name, azure);
  }
  if (m.provider && m.provider !== LOCAL_PROVIDER) throw new Error(`Unknown LLM provider: ${m.provider}`);
  return localModel(baseUrl, m, id, name, session, clientId);
}

function azureAuth(config: AzureFoundryConfig) {
  return {
    apiKey: {
      name: "Azure Foundry API key",
      resolve: async ({ ctx, signal }: { ctx: AuthContext; signal: AbortSignal }) => {
        signal.throwIfAborted();
        if (config.apiKey) return { auth: { apiKey: config.apiKey }, source: "Studio Azure configuration" };
        const key = await ctx.env("AZURE_OPENAI_API_KEY");
        return key ? { auth: { apiKey: key }, source: "AZURE_OPENAI_API_KEY" } : undefined;
      },
    },
  } as never;
}

export function createBackendModels(
  baseUrl: string,
  session: string,
  orchestrator: BackendModel,
  judge: BackendModel,
  token?: string,
  clientId = session,
  azure?: AzureFoundryConfig,
): BackendLlm {
  // Azure ids carry their role so two roles can safely share one deployment without collisions.
  const orchId = orchestrator.provider === AZURE_PROVIDER ? `${orchestrator.id}-orchestrator` : orchestrator.id;
  const orch = makeModel(orchestrator, orchId, orchestrator.name, session, clientId, baseUrl, azure);
  const judgeSession = judge.provider === AZURE_PROVIDER ? session : `${session}:judge`;
  const judgeModel = makeModel(judge, `${judge.id}-judge`, `${judge.name} (judge)`, judgeSession, clientId, baseUrl, azure);
  const side = makeModel(orchestrator, `${orchestrator.id}-side`, `${orchestrator.name} (side requests)`, session, clientId, baseUrl, azure);
  const models = createModels();
  const all = [orch, judgeModel, side];
  const local = [...new Map(all.filter((m) => m.provider === LOCAL_PROVIDER).map((m) => [m.id, m])).values()];
  const remote = [...new Map(all.filter((m) => m.provider === AZURE_PROVIDER).map((m) => [m.id, m])).values()];
  if (all.some((m) => m.provider !== LOCAL_PROVIDER && m.provider !== AZURE_PROVIDER)) throw new Error("Unknown LLM provider in backend models");

  if (local.length) {
    models.setProvider(
      createProvider({
        id: LOCAL_PROVIDER,
        name: "model-service",
        baseUrl: `${baseUrl}/v1`,
        auth: { apiKey: { name: "backend", resolve: async () => ({ auth: { apiKey: token ?? "local" } }) } } as never,
        models: local,
        api: backendIds(openAICompletionsApi()),
      }),
    );
  }
  if (remote.length) {
    if (!azure) throw new Error("Azure Foundry configuration is required for remote models");
    const api: Partial<Record<Api, ProviderStreams>> = {};
    if (remote.some((m) => m.api === AZURE_RESPONSES_API)) api[AZURE_RESPONSES_API] = azureResponsesStreams(azureOpenAIResponsesApi(), azure);
    if (remote.some((m) => m.api === AZURE_CHAT_API)) api[AZURE_CHAT_API] = azureChatStreams(openAICompletionsApi(), azure);
    if (Object.keys(api).length !== new Set(remote.map((m) => m.api)).size) throw new Error("Unsupported Azure Foundry API selection");
    models.setProvider(
      createProvider({
        id: AZURE_PROVIDER,
        name: "Azure Foundry",
        baseUrl: azureBaseUrl(azure),
        auth: azureAuth(azure),
        models: remote,
        api,
      }),
    );
  }
  return { models, orchestrator: orch, judge: judgeModel, side, judgeApi: models };
}

/** Resolve an `azure/<deployment>` role selection into the shared provider's model description. */
export function azureBackendModel(name: string, config: AzureFoundryConfig | undefined): BackendModel {
  if (!name.startsWith("azure/")) throw new Error(`Expected an Azure model reference: ${name}`);
  const deployment = name.slice("azure/".length).trim();
  if (!deployment || deployment.includes("/") || /[\x00-\x1f]/.test(deployment)) throw new Error(`Invalid Azure deployment reference: ${name}`);
  if (!config || (!config.resourceName && !config.baseUrl)) {
    throw new Error(`Cannot use ${name}: configure AZURE_OPENAI_BASE_URL or AZURE_OPENAI_RESOURCE_NAME (or azure.resourceName/azure.baseUrl)`);
  }
  if (!config.apiKey) {
    throw new Error(`Cannot use ${name}: set AZURE_OPENAI_API_KEY`);
  }
  return {
    id: deployment,
    name: deployment,
    contextWindow: config.contextWindow ?? 128000,
    provider: AZURE_PROVIDER,
    api: config.api === "chat" ? AZURE_CHAT_API : AZURE_RESPONSES_API,
    baseUrl: azureBaseUrl(config),
    deployment,
    reasoning: config.reasoning ?? false,
  };
}

/**
 * Zero-cost startup check that the Azure Foundry key is accepted and selected deployments exist.
 * Uses `/openai/deployments` on resource endpoints (falling back to `/openai/v1/models` when
 * the deployments list route is unavailable or a project endpoint is configured).
 */
export async function validateAzureAccess(
  config: AzureFoundryConfig,
  deployments: string[],
  fetchImpl: FetchFunction = globalThis.fetch,
): Promise<void> {
  if (!config.apiKey) throw new Error("Azure Foundry role selected without AZURE_OPENAI_API_KEY");
  const baseUrl = azureBaseUrl(config);
  const unique = [...new Set(deployments)];
  const headers = { "api-key": config.apiKey };
  const signal = AbortSignal.timeout(10_000);
  const parsed = new URL(baseUrl);

  if (!parsed.pathname.includes("/api/projects/")) {
    const depUrl = `${parsed.origin}/openai/deployments?api-version=2023-03-15-preview`;
    const res = await fetchImpl(depUrl, { method: "GET", headers, redirect: "manual", signal });
    if (res.status === 401 || res.status === 403) {
      throw new Error(`Azure Foundry rejected AZURE_OPENAI_API_KEY (HTTP ${res.status})`);
    }
    if (res.ok) {
      const body = (await res.json()) as { data?: { id?: string }[] };
      const available = (body.data ?? []).map((d) => d.id).filter((id): id is string => typeof id === "string");
      const missing = unique.filter((d) => !available.includes(d));
      if (missing.length) {
        throw new Error(`Azure Foundry deployment not found: ${missing.join(", ")}; available: ${available.join(", ") || "none"}`);
      }
      return;
    }
    if (res.status !== 400 && res.status !== 404) {
      throw new Error(`Azure Foundry access check failed (HTTP ${res.status})`);
    }
  }

  const modelsUrl = `${baseUrl}/models`;
  const res = await fetchImpl(modelsUrl, { method: "GET", headers, redirect: "manual", signal });
  if (res.status === 401 || res.status === 403) {
    throw new Error(`Azure Foundry rejected AZURE_OPENAI_API_KEY (HTTP ${res.status})`);
  }
  if (!res.ok) {
    throw new Error(`Azure Foundry access check failed at ${modelsUrl} (HTTP ${res.status})`);
  }
}
