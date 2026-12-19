import { createHash } from "node:crypto";
import { existsSync, readFileSync } from "node:fs";
import type { StudioConfig } from "./config.ts";

/**
 * Studio's HTTP client for `model-service` (v2 API): `/api/registry`, `/api/status`,
 * `/api/blobs`, `/api/tasks`, `/v1/chat/completions`, `/v1/audio/*`, and `/api/client/release`.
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
  swapIdleUnloadMs?: number;
  unavailable: string | null;
}

export interface RegistryRouterModel {
  id: string;
  runtime: string;
  devices: string[];
  residency: "pinned" | "swap";
  memMiB?: number;
  chat: boolean;
  embeddings?: boolean;
  context: number;
  unavailable: string | null;
}

export interface RegistryView {
  schemaVersion: 2;
  devices: { id: string; kind: "gpu" | "cpu"; sharing?: "exclusive" | "budget"; capacityMiB?: number; home: string | null }[];
  runtimes: RegistryRuntime[];
  profiles: RegistryProfile[];
  routerModels?: RegistryRouterModel[];
  recipes: RegistryRecipe[];
  cli?: { id: string; devices: string[]; inputs: Record<string, unknown>; outputs: Record<string, unknown>; unavailable: string | null }[];
  http?: { id: string; devices: string[]; protocols: string[]; description?: string; tags?: string[]; unavailable: string | null }[];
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

export type PinReleaseMode = "idle" | "immediate";

export interface PinView {
  id: string;
  client: string;
  entryId: string;
  key: string;
  modelId?: string;
  devices: string[];
  memMiB: number;
  onRelease: PinReleaseMode;
  ttlMs: number;
  createdAt: number;
  expiresAt: number;
  expiresInMs: number | null;
  holding: boolean;
}

export interface ResidentStatusView {
  key: string;
  sharing: "exclusive" | "budget";
  memMiB: number;
  pinned?: boolean;
  subModels?: { id: string; memMiB: number; pinned: boolean }[];
}

export interface DeviceStatusView {
  device: string;
  kind: "gpu" | "cpu";
  sharing?: "exclusive" | "budget";
  capacityMiB?: number;
  usedBudgetMiB?: number;
  state: string;
  current: string | null;
  residents?: ResidentStatusView[];
  transitioning: boolean;
  running: { label?: string; ms: number }[];
  transitions: { at: string }[];
}

export interface StatusView {
  pid: number;
  devices: DeviceStatusView[];
  pins?: PinView[];
  activeTasks: number;
  exclusivity?: { mode: string; activeClient: string | null; activeLeases: number; idleMs: number; expiresInMs: number | null };
  unavailable?: Record<string, string>;
}

/** Format one device entry from /api/status for Studio's GPU status bar. */
export function formatDeviceStatus(d: DeviceStatusView): string {
  const run = d.running?.[0];
  let what: string;
  if (d.transitioning) {
    what = "switching";
  } else if (d.sharing === "budget" && d.residents && d.residents.length > 0) {
    const names = d.residents.map((r) => {
      if (r.subModels?.length) {
        return `${r.key}(${r.subModels.map((m) => m.id).join(",")})`;
      }
      return r.key;
    });
    const budget =
      d.capacityMiB && d.usedBudgetMiB !== undefined
        ? ` ${(d.usedBudgetMiB / 1024).toFixed(1)}/${(d.capacityMiB / 1024).toFixed(1)}G`
        : "";
    what = `${names.join("+")}${budget}`;
  } else {
    what = d.current ?? d.state;
  }
  return `${d.device} ${what}${run ? ` · ${run.label ?? "busy"} ${Math.round(run.ms / 1000)} s` : ""}`;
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
  const routerModelMap = new Map((reg.routerModels ?? []).map((m) => [m.id, m]));
  const httpMap = new Map((reg.http ?? []).map((h) => [h.id, h]));
  const runtimeMap = new Map(reg.runtimes.map((r) => [r.id, r]));

  const bind = (key: string, entryOrModel: string) => {
    const modelId = chatModelIdFor(reg, entryOrModel);
    if (!modelId) return;
    const entryId = chat[modelId]!;
    const p = profileMap.get(entryId);
    const rm = routerModelMap.get(entryId);
    const h = httpMap.get(entryId);
    if (p?.unavailable || rm?.unavailable || h?.unavailable) return;
    const devices = p?.devices ?? rm?.devices ?? h?.devices ?? runtimeMap.get(entryId)?.devices ?? [];
    out[key] = { modelId, devices };
  };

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
  readonly type?: string;
  readonly retryAfterMs?: number;
  constructor(status: number, message: string, opts?: { type?: string; retryAfterMs?: number }) {
    super(message);
    this.status = status;
    this.type = opts?.type;
    this.retryAfterMs = opts?.retryAfterMs;
  }
}

export function isRetryable503(e: unknown): e is BackendError {
  return (
    e instanceof BackendError &&
    e.status === 503 &&
    e.type !== "insufficient_vram" &&
    (e.type === "resource_busy" || e.type === "degraded" || e.type === "switching" || e.retryAfterMs !== undefined)
  );
}

async function sleepAbortable(ms: number, signal?: AbortSignal): Promise<void> {
  if (signal?.aborted) throw signal.reason ?? new Error("aborted");
  await new Promise<void>((resolve, reject) => {
    const t = setTimeout(() => {
      signal?.removeEventListener("abort", onAbort);
      resolve();
    }, ms);
    const onAbort = () => {
      clearTimeout(t);
      reject(signal?.reason ?? new Error("aborted"));
    };
    signal?.addEventListener("abort", onAbort, { once: true });
  });
}

export async function withRetry503<T>(
  fn: () => Promise<T>,
  opts: { signal?: AbortSignal; maxWaitMs?: number; onRetry?: (e: BackendError, delayMs: number) => void } = {},
): Promise<T> {
  const maxWaitMs = opts.maxWaitMs ?? 120_000;
  const started = Date.now();
  for (;;) {
    try {
      return await fn();
    } catch (e) {
      if (!isRetryable503(e)) throw e;
      const elapsed = Date.now() - started;
      const remaining = maxWaitMs - elapsed;
      if (remaining <= 0) throw e;
      const delay = Math.min(remaining, Math.max(250, Math.min(15_000, e.retryAfterMs ?? 2000)));
      opts.onRetry?.(e, delay);
      await sleepAbortable(delay, opts.signal);
    }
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

/** Parse an OpenAI-style or plain error body + Retry-After header into a BackendError. */
export function parseBackendError(r: Pick<Response, "status" | "headers">, text: string): BackendError {
  let message = text.slice(0, 500);
  let type: string | undefined;
  let retryAfterMs: number | undefined;
  try {
    const parsed = JSON.parse(text) as {
      error?: { message?: string; type?: string; retryAfterMs?: number; retry_after_ms?: number };
    };
    if (parsed.error?.message) message = parsed.error.message;
    if (typeof parsed.error?.type === "string") type = parsed.error.type;
    const rawRetry = parsed.error?.retryAfterMs ?? parsed.error?.retry_after_ms;
    if (typeof rawRetry === "number" && Number.isFinite(rawRetry) && rawRetry > 0) retryAfterMs = rawRetry;
  } catch {
    // plain text fallback
  }
  if (retryAfterMs === undefined) {
    const hdr = r.headers.get("retry-after");
    if (hdr) {
      const secs = Number(hdr);
      if (Number.isFinite(secs) && secs > 0) retryAfterMs = Math.round(secs * 1000);
    }
  }
  return new BackendError(r.status, message, { type, retryAfterMs });
}

function combineSignals(timeoutMs: number, signal?: AbortSignal): AbortSignal {
  const timeout = AbortSignal.timeout(timeoutMs);
  return signal ? AbortSignal.any([timeout, signal]) : timeout;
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

  private async call<T>(
    method: string,
    path: string,
    body?: unknown,
    timeoutMs = 60_000,
    extraHeaders?: Record<string, string>,
    signal?: AbortSignal,
  ): Promise<T> {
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
        signal: combineSignals(timeoutMs, signal),
      });
    } catch (e) {
      if (signal?.aborted) throw signal.reason ?? e;
      throw new BackendError(0, `model-service at ${this.url} is not reachable (${(e as Error).message}); start it with: systemctl --user start model-service`);
    }
    const text = await r.text();
    if (!r.ok) throw parseBackendError(r, text);
    return (text ? JSON.parse(text) : undefined) as T;
  }

  registry() {
    return this.call<RegistryView>("GET", "/api/registry");
  }

  status() {
    return this.call<StatusView>("GET", "/api/status", undefined, 5000);
  }

  /** Upload bytes unless model-service already has them (unless `force` is true); returns their sha256. */
  async putBlob(bytes: Buffer, opts: { force?: boolean; signal?: AbortSignal } = {}): Promise<string> {
    const sha = createHash("sha256").update(bytes).digest("hex");
    if (!opts.force) {
      const head = await fetch(`${this.url}/api/blobs/${sha}`, {
        method: "HEAD",
        headers: this.auth,
        signal: combineSignals(10_000, opts.signal),
      }).catch((e) => {
        if (opts.signal?.aborted) throw opts.signal.reason ?? e;
        return null;
      });
      if (head?.status === 200) return sha;
    }
    let r: Response;
    try {
      r = await fetch(`${this.url}/api/blobs/${sha}`, {
        method: "PUT",
        headers: { ...this.auth, "Content-Type": "application/octet-stream" },
        body: new Uint8Array(bytes),
        signal: combineSignals(120_000, opts.signal),
      });
    } catch (e) {
      if (opts.signal?.aborted) throw opts.signal.reason ?? e;
      throw new BackendError(0, `blob upload: model-service at ${this.url} is not reachable (${(e as Error).message})`);
    }
    if (!r.ok) throw parseBackendError(r, await r.text());
    return sha;
  }

  async getBlob(sha: string, signal?: AbortSignal): Promise<Buffer> {
    let r: Response;
    try {
      r = await fetch(`${this.url}/api/blobs/${sha}`, {
        headers: this.auth,
        signal: combineSignals(120_000, signal),
      });
    } catch (e) {
      if (signal?.aborted) throw signal.reason ?? e;
      throw new BackendError(0, `blob ${sha}: model-service at ${this.url} is not reachable (${(e as Error).message})`);
    }
    if (!r.ok) throw parseBackendError(r, await r.text());
    return Buffer.from(await r.arrayBuffer());
  }

  submitTask(
    body: Record<string, unknown>,
    opts: { signal?: AbortSignal; maxWaitMs?: number; onRetry?: (e: BackendError, delayMs: number) => void } = {},
  ) {
    return withRetry503(() => this.call<TaskView>("POST", "/api/tasks", body, 60_000, undefined, opts.signal), opts);
  }

  task(id: string, signal?: AbortSignal) {
    return this.call<TaskView>("GET", `/api/tasks/${id}`, undefined, 60_000, undefined, signal);
  }

  waitTask(id: string, timeoutMs: number, signal?: AbortSignal) {
    return this.call<TaskView>("GET", `/api/tasks/${id}/wait?timeoutMs=${timeoutMs}`, undefined, timeoutMs + 30_000, undefined, signal);
  }

  cancelTask(id: string) {
    return this.call<{ cancelled: boolean }>("POST", `/api/tasks/${id}/cancel`, {});
  }

  cancelClientTasks() {
    return this.call<{ cancelled: number }>("POST", `/api/tasks/cancel?client=${encodeURIComponent(this.clientId)}`, {}, 5000);
  }

  ackTask(id: string) {
    return this.call<{ acked: boolean }>("POST", `/api/tasks/${id}/ack`, {});
  }

  /** Direct non-streaming OpenAI chat call (used by Studio's prompt enhancer). */
  async chat(
    body: Record<string, unknown>,
    opts: { prewarmTarget?: string; timeoutMs?: number; signal?: AbortSignal; onRetry?: (e: BackendError, delayMs: number) => void } = {},
  ): Promise<string> {
    const headers = opts.prewarmTarget ? { "X-Prewarm-Target": opts.prewarmTarget } : undefined;
    return withRetry503(
      async () => {
        let r: Response;
        try {
          r = await fetch(`${this.url}/v1/chat/completions`, {
            method: "POST",
            headers: { ...this.auth, "Content-Type": "application/json", ...(headers ?? {}) },
            body: JSON.stringify(body),
            signal: combineSignals(opts.timeoutMs ?? 30 * 60_000, opts.signal),
          });
        } catch (e) {
          if (opts.signal?.aborted) throw opts.signal.reason ?? e;
          throw new BackendError(0, `model-service at ${this.url} is not reachable (${(e as Error).message})`);
        }
        const text = await r.text();
        if (!r.ok) throw parseBackendError(r, text);
        return text;
      },
      { signal: opts.signal, onRetry: opts.onRetry },
    );
  }

  release() {
    return this.call<{ released: boolean; previous?: string | null; reason?: string }>("POST", "/api/client/release", {}, 5000);
  }

  listPins(signal?: AbortSignal) {
    return this.call<{ pins: PinView[] }>("GET", "/api/pins", undefined, 5000, undefined, signal);
  }

  createPin(model: string, opts: { ttlMs?: number; onRelease?: PinReleaseMode; signal?: AbortSignal } = {}) {
    return this.call<PinView>(
      "POST",
      "/api/pins",
      {
        model,
        ...(opts.ttlMs !== undefined ? { ttlMs: opts.ttlMs } : {}),
        ...(opts.onRelease !== undefined ? { onRelease: opts.onRelease } : {}),
      },
      120_000,
      undefined,
      opts.signal,
    );
  }

  renewPin(id: string, ttlMs?: number, signal?: AbortSignal) {
    return this.call<PinView>("POST", `/api/pins/${encodeURIComponent(id)}/renew`, ttlMs === undefined ? {} : { ttlMs }, 10_000, undefined, signal);
  }

  releasePin(id: string, mode?: PinReleaseMode, signal?: AbortSignal) {
    const q = mode ? `?unload=${encodeURIComponent(mode)}` : "";
    return this.call<{ released: boolean; id: string }>("DELETE", `/api/pins/${encodeURIComponent(id)}${q}`, undefined, 10_000, undefined, signal);
  }

  /**
   * Hold an SSE keepalive stream for `id` until `signal` aborts or the server ends the stream.
   * If Studio exits or crashes unexpectedly, the dropped socket tells model-service to release the pin immediately.
   */
  async holdPin(id: string, signal: AbortSignal): Promise<void> {
    try {
      const r = await fetch(`${this.url}/api/pins/${encodeURIComponent(id)}/hold`, {
        headers: this.auth,
        signal,
      });
      if (!r.ok || !r.body) return;
      const reader = r.body.getReader();
      try {
        while (!(await reader.read()).done) {
          // Keepalive frames keep the socket open; loop ends when server releases or signal aborts.
        }
      } finally {
        reader.releaseLock();
      }
    } catch {
      // AbortError on intentional close or transient disconnect is expected.
    }
  }

  /** Transcribe WAV or MP3 bytes; the audio is sent in the request and kept nowhere. */
  async transcribe(audio: Buffer, model: string, signal?: AbortSignal): Promise<string> {
    let r: Response;
    try {
      r = await fetch(`${this.url}/v1/audio/transcriptions?model=${encodeURIComponent(model)}`, {
        method: "POST",
        headers: { ...this.auth, "Content-Type": "application/octet-stream" },
        body: new Uint8Array(audio),
        signal: signal ?? AbortSignal.timeout(120_000),
      });
    } catch (e) {
      if (signal?.aborted) throw signal.reason ?? e;
      throw new BackendError(0, `model-service at ${this.url} is not reachable (${(e as Error).message})`);
    }
    const text = await r.text();
    if (!r.ok) throw parseBackendError(r, text);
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
    if (!r.ok) throw parseBackendError(r, await r.text());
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
