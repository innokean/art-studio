import { existsSync } from "node:fs";
import { availableParallelism } from "node:os";
import { loadEnvFile } from "node:process";
import { dirname, isAbsolute, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

export const repoRoot = resolve(dirname(fileURLToPath(import.meta.url)), "../../..");
const envFile = join(repoRoot, ".env");
if (!process.env.NODE_TEST_CONTEXT && process.env.STUDIO_NO_DOTENV !== "1" && existsSync(envFile)) {
  loadEnvFile(envFile);
}

/** Empty settings are errors, not accidental cwd paths or silently ignored overrides. */
export function setting(name: string, fallback: string): string {
  const value = process.env[name] ?? fallback;
  if (!value.trim()) throw new Error(`${name} must not be empty`);
  return value;
}

/**
 * Threads Studio's own CPU work (sharp/libvips, onnxruntime) may use: STUDIO_CPU_THREADS, else a
 * quarter of the cores (at least 2). The rest stay for model-service engines.
 */
export function cpuThreads(): number {
  const n = Number(process.env.STUDIO_CPU_THREADS);
  return Number.isInteger(n) && n > 0 ? n : Math.max(2, Math.floor(availableParallelism() / 4));
}

export function modelsDir(): string {
  return resolve(repoRoot, setting("STUDIO_MODELS_DIR", "./models"));
}

export function studioConfigPath(): string {
  return resolve(repoRoot, setting("STUDIO_CONFIG", "config/studio.json"));
}

export interface FileRef {
  source: string;
  revision?: string;
  /** Additional exact files; HF paths are repository-relative, local companions are absolute. */
  companions?: string[];
  name?: string;
}
export type ModelRef = string | FileRef;
export interface ResolvedFile {
  path: string;
  source: string;
  repo?: string;
  file?: string;
  revision?: string;
  name?: string;
}

export function safeRelative(path: string): string {
  if (
    !path ||
    path.startsWith("-") ||
    isAbsolute(path) ||
    /[\\\x00-\x1f?#%*\[\]]/.test(path) ||
    path.split("/").some((s) => !s || s === "." || s === "..")
  ) {
    throw new Error(`expected a plain relative file path, got ${JSON.stringify(path)}`);
  }
  return path;
}

export function resolveFile(ref: ModelRef): ResolvedFile {
  const r = typeof ref === "string" ? { source: ref } : ref;
  if (!r || typeof r.source !== "string") throw new Error("model file needs a source string");
  if (r.revision !== undefined && (typeof r.revision !== "string" || !r.revision.trim() || /[\x00-\x1f]/.test(r.revision))) {
    throw new Error("model revision must be a nonempty string");
  }
  const name = r.name === undefined ? undefined : safeRelative(r.name);
  if (r.source.startsWith("hf://")) {
    const match = /^hf:\/\/([\w.-]+\/[\w.-]+)\/(.+)$/.exec(r.source);
    if (!match || match[1]!.startsWith("-") || match[1]!.split("/").some((p) => p === "." || p === "..")) {
      throw new Error(`expected hf://org/repo/exact-file: ${r.source}`);
    }
    const repo = match[1]!;
    const file = safeRelative(match[2]!);
    return { path: join(modelsDir(), "hf", repo, file), source: r.source, repo, file, revision: r.revision, name };
  }
  if (!isAbsolute(r.source)) {
    throw new Error(`model source must be hf://org/repo/exact-file or an absolute local path: ${r.source}`);
  }
  if (r.revision !== undefined) throw new Error("revision applies only to HF files");
  return { path: resolve(r.source), source: r.source, name };
}

export function requiredFiles(ref: ModelRef): ResolvedFile[] {
  const first = resolveFile(ref);
  const companions = typeof ref === "string" ? [] : ref.companions ?? [];
  if (!Array.isArray(companions) || companions.some((f) => typeof f !== "string")) {
    throw new Error("companions must be exact file paths");
  }
  return [
    first,
    ...companions.map((file) =>
      resolveFile(first.repo ? { source: `hf://${first.repo}/${safeRelative(file)}`, revision: first.revision } : file),
    ),
  ];
}

/** Application-owned prompt files may be checkout-relative; downloaded models may not. */
export function promptRef(ref: ModelRef): ModelRef {
  return typeof ref === "string" && !ref.startsWith("hf://") && !isAbsolute(ref) ? resolve(repoRoot, safeRelative(ref)) : ref;
}

/** Azure AI Foundry settings shared by remote orchestrator/judge deployments.
 * `apiKey` is resolved in memory from `AZURE_OPENAI_API_KEY` in `.env`.
 */
export interface AzureFoundryConfig {
  resourceName?: string;
  /** Resource or project endpoint, with or without the `/openai/v1` suffix. */
  baseUrl?: string;
  apiKey?: string;
  /** Legacy Azure OpenAI API version; new /openai/v1 Foundry routes omit the query parameter. */
  apiVersion?: string;
  /** Context window of the deployment; used to bound requests and reasoning output. */
  contextWindow?: number;
  /** Chat Completions is the most broadly supported Foundry API; Responses is the v1 default. */
  api?: "chat" | "responses";
  /** Enable reasoning parameters only for deployments that support them. */
  reasoning?: boolean;
}

export interface StudioFile {
  prompts?: Record<string, ModelRef>;
  lama?: ModelRef;
  azure?: Omit<AzureFoundryConfig, "apiKey">;
  [key: string]: unknown;
}
