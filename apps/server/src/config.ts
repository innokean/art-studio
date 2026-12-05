import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { promptRef, repoRoot, resolveFile, setting, studioConfigPath, type ModelRef } from "../../../packages/config/src/index.ts";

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

export function loadStudioConfig(path = studioConfigPath()): StudioConfig {
  const file = JSON.parse(readFileSync(path, "utf8")) as Partial<Omit<StudioConfig, "prompts" | "lama">> & { prompts?: Record<string, ModelRef>; lama?: ModelRef };
  const tokenFile = process.env.STUDIO_BACKEND_TOKEN_FILE ?? (file as { backendTokenFile?: string }).backendTokenFile;
  const backendToken = tokenFile ? readFileSync(resolve(repoRoot, tokenFile), "utf8").trim() || undefined : undefined;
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
    orchestrator: setting("STUDIO_ORCHESTRATOR", file.orchestrator ?? "qwen3.8"),
    judge: process.env.STUDIO_JUDGE === undefined ? file.judge : setting("STUDIO_JUDGE", "none"),
    prompts,
    lama: file.lama ? resolveFile(file.lama).path : undefined,
    defaults: {
      generateCandidates: file.defaults?.generateCandidates ?? 1,
      editCandidates: file.defaults?.editCandidates ?? 1,
      editMegapixels: file.defaults?.editMegapixels ?? 1,
    },
  };
}
