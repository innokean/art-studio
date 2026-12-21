import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { promptRef, repoRoot, resolveFile, setting, studioConfigPath, type AzureFoundryConfig, type ModelRef } from "../../../packages/config/src/index.ts";

export { repoRoot };

export interface StudioConfig {
  host: string;
  port: number;
  /** Serve HTTPS with a self-signed certificate (tls.ts), so browsers on other machines allow the microphone. */
  https: boolean;
  /** Extra Host header values allowed by the HTTP guard (e.g. reverse proxy or custom DNS names). */
  extraHosts: string[];
  dataDir: string;
  devPort: number;
  backend: string;
  /** Bearer token for a backend on another host, read from backendTokenFile / STUDIO_BACKEND_TOKEN_FILE. */
  backendToken?: string;
  orchestrator: string;
  judge?: string;
  /** Optional Azure Foundry provider shared by `azure/<deployment>` role selections. */
  azure?: AzureFoundryConfig;
  /** Prompt text remains studio-owned and travels with jobs. */
  prompts: { qwenT2I?: string; qwenI2I?: string; flux3?: string; ideogram?: string };
  lama?: string;
  defaults: StudioDefaults;
}

export interface StudioDefaults {
  generateCandidates: number;
  editCandidates: number;
  editMegapixels: number;
}

type StudioConfigFile = Partial<Omit<StudioConfig, "prompts" | "lama" | "azure">> & {
  prompts?: Record<string, ModelRef>;
  lama?: ModelRef;
  azure?: Omit<AzureFoundryConfig, "apiKey">;
  backendTokenFile?: string;
};

const VALID_AZURE_BOOL = new Set(["1", "true", "0", "false"]);

function envValue(name: string): string | undefined {
  const value = process.env[name];
  return value !== undefined && value.trim() ? value.trim() : undefined;
}

function loadAzureConfig(file: StudioConfigFile, usesAzure: boolean): AzureFoundryConfig | undefined {
  const configured = file.azure;
  const environmentResourceName =
    envValue("STUDIO_AZURE_RESOURCE_NAME") ??
    envValue("AZURE_OPENAI_RESOURCE_NAME") ??
    envValue("AZURE_RESOURCE_NAME") ??
    envValue("AZURE_COGNITIVE_SERVICES_RESOURCE_NAME");
  const environmentBaseUrl = envValue("STUDIO_AZURE_BASE_URL") ?? envValue("AZURE_OPENAI_BASE_URL") ?? envValue("AZURE_OPENAI_ENDPOINT");
  // An environment endpoint replaces the file's endpoint kind as well as its value. A base URL
  // wins if both endpoint forms are present in the environment.
  const resourceName = environmentBaseUrl === undefined ? (environmentResourceName ?? configured?.resourceName) : undefined;
  const baseUrl = environmentBaseUrl ?? (environmentResourceName === undefined ? configured?.baseUrl : undefined);
  // The checkout's .env is loaded into process.env by packages/config. Keep this as the only key source.
  const apiKey = envValue("AZURE_OPENAI_API_KEY");
  const apiVersion = envValue("STUDIO_AZURE_API_VERSION") ?? envValue("AZURE_OPENAI_API_VERSION") ?? configured?.apiVersion;
  const rawApi = envValue("STUDIO_AZURE_API");
  const rawContextWindow = envValue("STUDIO_AZURE_CONTEXT_WINDOW");
  const rawReasoning = envValue("STUDIO_AZURE_REASONING");

  // Only validate Azure settings when a configured role selects an azure/<deployment> model.
  if (!usesAzure) {
    if (!configured && !resourceName && !baseUrl) return undefined;
    const api = rawApi === "chat" || rawApi === "responses" ? rawApi : (configured?.api ?? "responses");
    const parsedWindow = rawContextWindow === undefined ? undefined : Number(rawContextWindow);
    const contextWindow = parsedWindow !== undefined && Number.isInteger(parsedWindow) && parsedWindow > 0 ? parsedWindow : (configured?.contextWindow ?? 128000);
    const reasoning = rawReasoning !== undefined && VALID_AZURE_BOOL.has(rawReasoning.toLowerCase()) ? ["1", "true"].includes(rawReasoning.toLowerCase()) : Boolean(configured?.reasoning);
    return {
      ...(resourceName ? { resourceName } : {}),
      ...(baseUrl ? { baseUrl } : {}),
      ...(apiKey ? { apiKey } : {}),
      ...(apiVersion ? { apiVersion } : {}),
      contextWindow,
      api,
      reasoning,
    };
  }

  if (!resourceName && !baseUrl) {
    throw new Error("Azure Foundry role selected without an endpoint: configure AZURE_OPENAI_BASE_URL or AZURE_OPENAI_RESOURCE_NAME (or azure.resourceName/azure.baseUrl)");
  }
  if (!apiKey) {
    throw new Error("Azure Foundry role selected without AZURE_OPENAI_API_KEY");
  }
  const api = rawApi ?? configured?.api ?? "responses";
  if (api !== "chat" && api !== "responses") throw new Error("STUDIO_AZURE_API must be chat or responses");
  const contextWindow = Number(rawContextWindow ?? configured?.contextWindow ?? 128000);
  if (!Number.isInteger(contextWindow) || contextWindow <= 0) throw new Error("STUDIO_AZURE_CONTEXT_WINDOW must be a positive integer");
  const reasoningText = String(rawReasoning ?? configured?.reasoning ?? false).toLowerCase();
  if (!VALID_AZURE_BOOL.has(reasoningText)) throw new Error("STUDIO_AZURE_REASONING must be 1, 0, true, or false");
  const reasoning = reasoningText === "1" || reasoningText === "true";
  return {
    ...(resourceName ? { resourceName } : {}),
    ...(baseUrl ? { baseUrl } : {}),
    apiKey,
    ...(apiVersion ? { apiVersion } : {}),
    contextWindow,
    api,
    reasoning,
  };
}

export function loadStudioConfig(path = studioConfigPath()): StudioConfig {
  const file = JSON.parse(readFileSync(path, "utf8")) as StudioConfigFile;
  const tokenFile = process.env.STUDIO_BACKEND_TOKEN_FILE ?? file.backendTokenFile;
  const backendToken = tokenFile ? readFileSync(resolve(repoRoot, tokenFile), "utf8").trim() || undefined : undefined;
  const orchestrator = setting("STUDIO_ORCHESTRATOR", file.orchestrator ?? "qwen3.8");
  const judge = process.env.STUDIO_JUDGE === undefined ? file.judge : setting("STUDIO_JUDGE", "none");
  const usesAzure = orchestrator.startsWith("azure/") || Boolean(judge?.startsWith("azure/"));
  const azure = loadAzureConfig(file, usesAzure);
  const prompts = Object.fromEntries(Object.entries(file.prompts ?? {}).map(([k, v]) => [k, resolveFile(promptRef(v)).path]));
  const extraEnv = (process.env.STUDIO_EXTRA_HOSTS ?? "")
    .split(",")
    .map((s) => s.trim())
    .filter(Boolean);
  const extraHosts = [...new Set([...(file.extraHosts ?? []), ...extraEnv])];
  return {
    host: setting("HOST", file.host ?? "127.0.0.1"),
    port: Number(setting("PORT", String(file.port ?? 8090))),
    https: ["1", "true"].includes(setting("STUDIO_HTTPS", String(file.https ?? false))),
    extraHosts,
    dataDir: resolve(repoRoot, setting("STUDIO_DATA_DIR", process.env.STUDIO_DATA ?? file.dataDir ?? "data/studio")),
    devPort: file.devPort ?? 5173,
    backend: setting("STUDIO_BACKEND_URL", process.env.STUDIO_BACKEND ?? file.backend ?? "http://127.0.0.1:8095"),
    ...(backendToken ? { backendToken } : {}),
    orchestrator,
    judge,
    ...(azure ? { azure } : {}),
    prompts,
    lama: file.lama ? resolveFile(file.lama).path : undefined,
    defaults: {
      generateCandidates: file.defaults?.generateCandidates ?? 1,
      editCandidates: file.defaults?.editCandidates ?? 1,
      editMegapixels: file.defaults?.editMegapixels ?? 1,
    },
  };
}
