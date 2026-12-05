import { createModels, createProvider, type Api, type Model, type MutableModels, type ProviderStreams } from "@earendil-works/pi-ai";
import { openAICompletionsApi } from "@earendil-works/pi-ai/api/openai-completions.lazy";

/**
 * pi-ai provider for model-service's OpenAI-compatible `/v1`.
 * Sends both `X-Session-Id` (for slot-0 KV persistence) and `X-Client-Id` (so chat, voice,
 * blobs, and render tasks share one single-client exclusivity session).
 */
export const LOCAL_PROVIDER = "model-service";

export interface BackendModel {
  /** The public OpenAI model id (what `/v1/models` lists). */
  id: string;
  name: string;
  /** The context window model-service advertises. */
  contextWindow: number;
}

export interface BackendLlm {
  models: MutableModels;
  orchestrator: Model<"openai-completions">;
  judge: Model<"openai-completions">;
  /** The orchestrator's model without tools (slot 1), for one-off requests such as grounding. */
  side: Model<"openai-completions">;
  /** The provider's stream functions, for one-shot judge calls outside pi-durable (portfolio reviews). */
  judgeApi: ProviderStreams;
}

const ROLE_SUFFIX = /-(judge|side)$/;

function model(baseUrl: string, m: BackendModel, id: string, name: string, session: string, clientId: string): Model<"openai-completions"> {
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
  } as Model<"openai-completions">;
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

export function createBackendModels(
  baseUrl: string,
  session: string,
  orchestrator: BackendModel,
  judge: BackendModel,
  token?: string,
  clientId = session,
): BackendLlm {
  const orch = model(baseUrl, orchestrator, orchestrator.id, orchestrator.name, session, clientId);
  const judgeModel = model(baseUrl, judge, `${judge.id}-judge`, `${judge.name} (judge)`, `${session}:judge`, clientId);
  const side = model(baseUrl, orchestrator, `${orchestrator.id}-side`, `${orchestrator.name} (side requests)`, session, clientId);
  const api = backendIds(openAICompletionsApi());
  const models = createModels();
  models.setProvider(
    createProvider({
      id: LOCAL_PROVIDER,
      name: "model-service",
      baseUrl: `${baseUrl}/v1`,
      auth: { apiKey: { name: "backend", resolve: async () => ({ auth: { apiKey: token ?? "local" } }) } } as never,
      models: [orch, judgeModel, side],
      api,
    }),
  );
  return { models, orchestrator: orch, judge: judgeModel, side, judgeApi: api };
}
