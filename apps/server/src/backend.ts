import { createHash } from "node:crypto";
import { existsSync, readFileSync } from "node:fs";
import type { StudioConfig } from "./config.ts";

/**
 * Studio's HTTP client for `model-service` (v2 API): `/api/registry`, `/api/status`,
 * `/api/blobs`, `/api/tasks`, `/v1/chat/completions`, `/v1/audio/*`, `/api/prewarm`,
 * and `/api/client/release`.
 *
 * Sends `X-Client-Id` consistently on every request so Studio shares one exclusivity
 * session across chat, voice, blobs, and render tasks, and releases cleanly on shutdown.
 */

export type Family = "qwen" | "flux3" | "ideogram";

export interface RegistryRecipe {
  id: string;
  runtime: string;
  generate: boolean;
  edit: boolean;
  family: Family | null;
  enhanceDefault: boolean;
  maxPixels: number;
  maxInputImages: number;
  sample: Record<string, unknown>;
  unavailable: string | null;
}

export interface RegistryProfile {
  id: string;
  name: string;
  devices: string[];
  context: number;
  slots: number;
  persist: boolean;
  unavailable: string | null;
}

export interface RegistryRuntime {
  id: string;
  adapter: string;
  devices: string[];
  unavailable: string | null;
}

export interface RegistryView {
  schemaVersion: 2;
  devices: { id: string; kind: "gpu" | "cpu"; home: string | null }[];
  runtimes: RegistryRuntime[];
  profiles: RegistryProfile[];
  recipes: RegistryRecipe[];
  cli?: { id: string; devices: string[]; inputs: Record<string, unknown>; outputs: Record<string, unknown>; unavailable: string | null }[];
  http?: { id: string; devices: string[]; protocols: string[]; unavailable: string | null }[];
  audio?: {
    stt: { id: string; maxSeconds: number; unavailable: string | null }[];
    tts: { id: string; voices: string[]; defaultVoice: string | null; maxChars: number; sampleRate: number; streaming: boolean; unavailable: string | null }[];
  };
  endpoints: {
    openai: {
      chat: Record<string, string>;
      embeddings?: Record<string, string>;
      images?: Record<string, string>;
      stt: Record<string, string>;
      tts: Record<string, string>;
    };
    upstream: Record<string, string>;
    roles: Record<string, string>;
  };
  limits: {
    maxQueuedTasks: number;
    blobMaxBytes?: number;
    maxImagePixels?: number;
    retentionDays?: number;
    diskFloorMiB?: number;
  };
  exclusivity?: { mode: string; idleReleaseMs: number };
}

export interface DeviceStatusView {
  device: string;
  kind: "gpu" | "cpu";
  state: string;
  current: string | null;
  transitioning: boolean;
  running: { label?: string; ms: number }[];
  transitions: { at: string }[];
}

export interface StatusView {
  pid: number;
  devices: DeviceStatusView[];
  activeTasks: number;
  exclusivity?: { mode: string; activeClient: string | null; activeLeases: number; idleMs: number; expiresInMs: number | null };
  unavailable?: Record<string, string>;
}

/** Resolved prompt enhancer endpoint (an OpenAI chat model bound in model-service). */
export interface EnhancerBinding {
  /** Public OpenAI model id sent to POST /v1/chat/completions. */
  modelId: string;
  /** Devices where this enhancer runs (used to decide X-Prewarm-Target overlap). */
  devices: string[];
}

/** What Studio may offer from model-service's registry: available recipes only (no silent substitution). */
export interface Catalog {
  generate: string[];
  edit: string[];
  /** Enhancer family per recipe (null when the recipe has no enhancer or none is bound in model-service). */
  family: Record<string, Family | null>;
  enhanceDefault: Record<string, boolean>;
  sample: Record<string, Record<string, unknown>>;
  /** Recipe metadata needed by Studio's local image pipeline. */
  recipes: Record<string, RegistryRecipe>;
  /** Runtime devices keyed by runtime id (for prewarm overlap detection). */
  runtimeDevices: Record<string, string[]>;
  /** Available enhancer chat model per prompt-format key or family (e.g. "qwen-t2i", "qwen", "ideogram"). */
  enhancers: Record<string, EnhancerBinding>;
  maxImagePixels: number;
}

/**
 * Resolve public OpenAI chat model id for a backend entry id (e.g. "qwen3.8" -> "qwen3.8-27b").
 * Returns null if the entry is not bound under endpoints.openai.chat.
 */
export function chatModelIdFor(reg: RegistryView, entryOrModelId: string): string | null {
  const chat = reg.endpoints?.openai?.chat ?? {};
  if (entryOrModelId in chat) return entryOrModelId;
  for (const [publicId, target] of Object.entries(chat)) {
    if (target === entryOrModelId) return publicId;
  }
  return null;
}

function resolveEnhancers(reg: RegistryView): Record<string, EnhancerBinding> {
  const out: Record<string, EnhancerBinding> = {};
  const chat = reg.endpoints?.openai?.chat ?? {};
  const roles = reg.endpoints?.roles ?? {};
  const profileMap = new Map(reg.profiles.map((p) => [p.id, p]));
  const runtimeMap = new Map(reg.runtimes.map((r) => [r.id, r]));

  const bind = (key: string, entryOrModel: string) => {
    const modelId = chatModelIdFor(reg, entryOrModel);
    if (!modelId) return;
    const entryId = chat[modelId]!;
    const p = profileMap.get(entryId);
    if (p?.unavailable) return;
    const devices = p?.devices ?? runtimeMap.get(entryId)?.devices ?? [];
    out[key] = { modelId, devices };
  };

  // Explicit role hints: e.g. roles["enhance:qwen-t2i"], roles["enhance:qwen"], roles["pe-qwen"], roles["magic-prompt"]
  for (const [role, target] of Object.entries(roles)) {
    if (role.startsWith("enhance:")) bind(role.slice("enhance:".length), target);
    else if (role === "magic-prompt") bind("ideogram", target);
    else if (role === "pe" || role === "pe-qwen") bind("qwen", target);
    else if (role === "pe-flux3") bind("flux3", target);
  }
  return out;
}

export function catalogOf(r: RegistryView): Catalog {
  const ok = r.recipes.filter((x) => !x.unavailable);
  const enhancers = resolveEnhancers(r);
  const enhancerUp = (f: Family | null) =>
    !!f && Object.keys(enhancers).some((k) => (f === "ideogram" ? k === "ideogram" : k === f || k.startsWith(`${f}-`) || k.startsWith(`${f}.`)));
  return {
    generate: ok.filter((x) => x.generate).map((x) => x.id),
    edit: ok.filter((x) => x.edit).map((x) => x.id),
    family: Object.fromEntries(ok.map((x) => [x.id, enhancerUp(x.family) ? x.family : null])),
    enhanceDefault: Object.fromEntries(ok.map((x) => [x.id, x.enhanceDefault])),
    sample: Object.fromEntries(ok.map((x) => [x.id, x.sample])),
    recipes: Object.fromEntries(ok.map((x) => [x.id, x])),
    runtimeDevices: Object.fromEntries((r.runtimes ?? []).map((rt) => [rt.id, rt.devices])),
    enhancers,
    maxImagePixels: r.limits?.maxImagePixels ?? 67_108_864,
  };
}

export class BackendError extends Error {
  readonly status: number;
  constructor(status: number, message: string) {
    super(message);
    this.status = status;
  }
}

export interface SdTaskResult {
  recipe: string;
  width: number;
  height: number;
  sample: Record<string, unknown>;
  images: { seed: number; blob: string; renderMs: number }[];
}

export interface TaskView {
  id: string;
  state: "accepted" | "running" | "committed" | "failed" | "cancelled";
  client?: string;
  kind?: "sd" | "cli";
  recipe?: string;
  label?: string;
  createdAt?: number;
  finishedAt?: number | null;
  error: string | null;
  result?: SdTaskResult | Record<string, unknown> | null;
}

/** The message of an OpenAI-style error body, else its text. */
function errorMessage(text: string): string {
  try {
    return (JSON.parse(text) as { error?: { message?: string } }).error?.message ?? text.slice(0, 500);
  } catch {
    return text.slice(0, 500);
  }
}

export const TERMINAL = new Set(["committed", "failed", "cancelled"]);

export class BackendClient {
  readonly url: string;
  readonly clientId: string;
  /** Bearer token for a backend on another host (MODEL_SERVICE_TOKEN_FILE there, backendTokenFile here). */
  readonly token?: string;

  constructor(url: string, clientId: string, token?: string) {
    this.url = url.replace(/\/+$/, "");
    this.clientId = clientId;
    this.token = token;
  }

  private get auth(): Record<string, string> {
    return {
      ...(this.token ? { Authorization: `Bearer ${this.token}` } : {}),
      "X-Client-Id": this.clientId,
    };
  }

  private async call<T>(method: string, path: string, body?: unknown, timeoutMs = 60_000, extraHeaders?: Record<string, string>): Promise<T> {
    let r: Response;
    try {
      r = await fetch(this.url + path, {
        method,
        headers: {
          ...this.auth,
          ...(body === undefined ? {} : { "Content-Type": "application/json" }),
          ...(extraHeaders ?? {}),
        },
        body: body === undefined ? undefined : JSON.stringify(body),
        signal: AbortSignal.timeout(timeoutMs),
      });
    } catch (e) {
      throw new BackendError(0, `model-service at ${this.url} is not reachable (${(e as Error).message}); start it with: systemctl --user start model-service`);
    }
    const text = await r.text();
    if (!r.ok) throw new BackendError(r.status, errorMessage(text));
    return (text ? JSON.parse(text) : undefined) as T;
  }

  registry() {
    return this.call<RegistryView>("GET", "/api/registry");
  }

  status() {
    return this.call<StatusView>("GET", "/api/status", undefined, 5000);
  }

  /** Upload bytes unless model-service already has them; returns their sha256. */
  async putBlob(bytes: Buffer): Promise<string> {
    const sha = createHash("sha256").update(bytes).digest("hex");
    const head = await fetch(`${this.url}/api/blobs/${sha}`, { method: "HEAD", headers: this.auth, signal: AbortSignal.timeout(10_000) }).catch(() => null);
    if (head?.status === 200) return sha;
    const r = await fetch(`${this.url}/api/blobs/${sha}`, {
      method: "PUT",
      headers: { ...this.auth, "Content-Type": "application/octet-stream" },
      body: new Uint8Array(bytes),
      signal: AbortSignal.timeout(120_000),
    });
    if (!r.ok) throw new BackendError(r.status, `blob upload: ${(await r.text()).slice(0, 300)}`);
    return sha;
  }

  /** A stored asset: Studio's asset sha is the same sha256, so a present blob is not sent again. */
  async putFile(sha: string, path: string): Promise<string> {
    const head = await fetch(`${this.url}/api/blobs/${sha}`, { method: "HEAD", headers: this.auth, signal: AbortSignal.timeout(10_000) }).catch(() => null);
    return head?.status === 200 ? sha : this.putBlob(readFileSync(path));
  }

  async getBlob(sha: string): Promise<Buffer> {
    const r = await fetch(`${this.url}/api/blobs/${sha}`, { headers: this.auth, signal: AbortSignal.timeout(120_000) });
    if (!r.ok) throw new BackendError(r.status, `blob ${sha}: HTTP ${r.status}`);
    return Buffer.from(await r.arrayBuffer());
  }

  submitTask(body: Record<string, unknown>) {
    return this.call<TaskView>("POST", "/api/tasks", body);
  }

  checkTask(body: Record<string, unknown>) {
    return this.call<{ ok: true; kind: string; recipe: string; renders?: number }>("POST", "/api/tasks/check", body);
  }

  task(id: string) {
    return this.call<TaskView>("GET", `/api/tasks/${id}`);
  }

  waitTask(id: string, timeoutMs: number) {
    return this.call<TaskView>("GET", `/api/tasks/${id}/wait?timeoutMs=${timeoutMs}`, undefined, timeoutMs + 30_000);
  }

  cancelTask(id: string) {
    return this.call<{ cancelled: boolean }>("POST", `/api/tasks/${id}/cancel`, {});
  }

  ackTask(id: string) {
    return this.call<{ acked: boolean }>("POST", `/api/tasks/${id}/ack`, {});
  }

  /** Direct non-streaming OpenAI chat call (used by Studio's prompt enhancer). */
  async chat(body: Record<string, unknown>, opts: { prewarmTarget?: string; timeoutMs?: number } = {}): Promise<string> {
    const headers = opts.prewarmTarget ? { "X-Prewarm-Target": opts.prewarmTarget } : undefined;
    const r = await fetch(`${this.url}/v1/chat/completions`, {
      method: "POST",
      headers: { ...this.auth, "Content-Type": "application/json", ...(headers ?? {}) },
      body: JSON.stringify(body),
      signal: AbortSignal.timeout(opts.timeoutMs ?? 15 * 60_000),
    }).catch((e: Error) => {
      throw new BackendError(0, `model-service at ${this.url} is not reachable (${e.message})`);
    });
    const text = await r.text();
    if (!r.ok) throw new BackendError(r.status, errorMessage(text));
    return text;
  }

  prewarm(target: string, priority: "interactive" | "batch" = "interactive") {
    return this.call<{ ok: boolean; key: string }>("POST", "/api/prewarm", { target, priority }, 10_000);
  }

  release() {
    return this.call<{ released: boolean; previous: string | null }>("POST", "/api/client/release", {}, 5000);
  }

  /** Transcribe WAV or MP3 bytes; the audio is sent in the request and kept nowhere. */
  async transcribe(audio: Buffer, model: string, signal?: AbortSignal): Promise<string> {
    const r = await fetch(`${this.url}/v1/audio/transcriptions?model=${encodeURIComponent(model)}`, {
      method: "POST",
      headers: { ...this.auth, "Content-Type": "application/octet-stream" },
      body: new Uint8Array(audio),
      signal: signal ?? AbortSignal.timeout(120_000),
    }).catch((e: Error) => {
      throw new BackendError(0, `model-service at ${this.url} is not reachable (${e.message})`);
    });
    const text = await r.text();
    if (!r.ok) throw new BackendError(r.status, errorMessage(text));
    return String((JSON.parse(text) as { text?: unknown }).text ?? "");
  }

  /** Streamed PCM16 speech for `input`; read the body, abort `signal` to stop. */
  async speak(input: string, o: { model: string; voice?: string | null }, signal: AbortSignal): Promise<ReadableStream<Uint8Array>> {
    const r = await fetch(`${this.url}/v1/audio/speech`, {
      method: "POST",
      headers: { ...this.auth, "Content-Type": "application/json" },
      body: JSON.stringify({ model: o.model, input, ...(o.voice ? { voice: o.voice } : {}), response_format: "pcm16", stream: true }),
      signal,
    });
    if (!r.ok) throw new BackendError(r.status, errorMessage(await r.text()));
    return r.body!;
  }
}

/** Local Studio prompt texts loaded from config/studio.json (optional; needed only when prompt enhancement is used). */
export interface EnhancePrompts {
  [key: string]: string;
}

export function loadEnhancePrompts(files: StudioConfig["prompts"]): EnhancePrompts {
  const out: EnhancePrompts = {};
  const read = (p: string | undefined) => (p && existsSync(p) ? readFileSync(p, "utf8") : undefined);
  const qt = read(files.qwenT2I);
  const qi = read(files.qwenI2I);
  const id = read(files.ideogram);
  const fx = read(files.flux3);
  if (qt) out["qwen-t2i"] = qt;
  if (qi) out["qwen-i2i"] = qi;
  if (id) out["ideogram"] = id;
  if (fx) {
    for (const [k, v] of Object.entries(JSON.parse(fx) as Record<string, string>)) out[`flux3.${k}`] = v;
  }
  return out;
}
