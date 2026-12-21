/**
 * The studio service: everything a front end needs, set up and torn down in one place.
 * main.ts (HTTP + static UI) and the CLI both call openStudio(); neither wires engines itself.
 */
import { createHash } from "node:crypto";
import { closeSync, mkdirSync, openSync, readFileSync, rmSync, unlinkSync, writeSync } from "node:fs";
import { resolve } from "node:path";
import { rasterToPng, toRaster } from "@editor/imaging/pixels.ts";
import { pixelPool } from "@editor/imaging/pool.ts";
import type { StateSnapshot, VoiceSettings } from "@editor/schema";
import { BackendClient, catalogOf, chatModelIdFor, formatDeviceStatus, loadEnhancePrompts, type Catalog, type RegistryView } from "../backend.ts";
import { loadStudioConfig, type StudioConfig, type StudioDefaults } from "../config.ts";
import { AZURE_PROVIDER, azureBackendModel, createBackendModels, validateAzureAccess, type BackendModel } from "../engines/llm-provider.ts";
import { StudioAgent } from "./agent.ts";
import { RenderBudget } from "./budget.ts";
import { Renderer } from "./renderer.ts";
import { StudioStore, type ModelParams, type ThinkingLevel, type UpscaleBack, type Version } from "./store.ts";
import { Voice, type VoiceModels } from "./voice.ts";

export const DEFAULT_VOICE: VoiceSettings = { speak: false, voice: null, autoSend: true };

/** The speech models Studio uses: model-service's first available transcription and speech models. */
export function voiceModels(reg: RegistryView): VoiceModels {
  const stt = reg.audio?.stt.find((a) => !a.unavailable) ?? null;
  const tts = reg.audio?.tts.find((a) => !a.unavailable) ?? null;
  return {
    stt: stt?.id ?? null,
    tts: tts?.id ?? null,
    voices: tts?.voices ?? [],
    defaultVoice: tts?.defaultVoice ?? null,
    sampleRate: tts?.sampleRate ?? 24000,
    maxChars: tts?.maxChars ?? 400,
  };
}

/** sd.cpp sample methods (src/stable-diffusion.cpp, sample_method_to_str). */
export const SAMPLERS = [
  "euler",
  "euler_a",
  "heun",
  "dpm2",
  "dpm++2s_a",
  "dpm++2m",
  "dpm++2mv2",
  "ipndm",
  "ipndm_v",
  "lcm",
  "ddim_trailing",
  "tcd",
  "res_multistep",
  "res_2s",
  "er_sde",
  "euler_cfg_pp",
  "euler_a_cfg_pp",
  "euler_ge",
  "dpm++2m_sde",
  "dpm++2m_sde_bt",
  "lms",
];

/** Invalid input from a front end (the HTTP adapter maps it to 400). */
export class InvalidInput extends Error {}

export interface OpenStudioOptions {
  /** Session data dir; defaults to config/studio.json. */
  dataDir?: string;
  /** Backend profile ids, OpenAI chat model ids, or azure/<deployment> for the orchestrator and judge ("none" = orchestrator). */
  orchestrator?: string;
  judge?: string;
  /** Interaction policy: "interactive" (studio UI) or "autonomous" (CLI runs). */
  mode?: "interactive" | "autonomous";
  /** Candidate-image budget for the run's diffusion ops (autonomous runs). */
  budget?: RenderBudget;
  /** --explore-models: let the autonomous orchestrator switch models. */
  exploreModels?: boolean;
}

export class Studio {
  readonly backend: BackendClient;
  readonly defaults: StudioDefaults;
  readonly catalog: Catalog;
  readonly store: StudioStore;
  readonly agent: StudioAgent;
  readonly renderer: Renderer;
  readonly voice: Voice;
  private stopLive: (() => Promise<void>) | null = null;
  private readonly lockFile: string;
  /** model-service's device state for the UI, refreshed in the background (state() is synchronous). */
  private gpuState = "connecting to model-service";
  /** Engine transitions seen so far (run-report telemetry). */
  private seen = new Set<string>();
  private polled = false;
  swaps = 0;
  private readonly poll: NodeJS.Timeout;
  private voicePin: { id: string; model: string; hold: AbortController } | null = null;
  private voicePinQueue: Promise<void> = Promise.resolve();

  constructor(
    backend: BackendClient,
    catalog: Catalog,
    defaults: StudioDefaults,
    store: StudioStore,
    agent: StudioAgent,
    renderer: Renderer,
    lockFile: string,
    voice: Voice,
  ) {
    this.voice = voice;
    this.backend = backend;
    this.defaults = defaults;
    this.catalog = catalog;
    this.store = store;
    this.agent = agent;
    this.renderer = renderer;
    this.lockFile = lockFile;
    this.poll = setInterval(() => void this.refreshGpu(), 2000);
    this.poll.unref();
    void this.refreshGpu();
  }

  private async refreshGpu() {
    try {
      const st = await this.backend.status();
      const first = !this.polled;
      this.polled = true;
      const devices = st.devices ?? [];
      this.gpuState = devices
        .map((d) => {
          for (const t of d.transitions ?? []) {
            const k = `${d.device}@${t.at}`;
            if (this.seen.has(k)) continue;
            this.seen.add(k);
            if (!first) this.swaps++;
          }
          return formatDeviceStatus(d);
        })
        .join(" | ");
    } catch {
      this.gpuState = `model-service unreachable at ${this.backend.url}`;
    }
  }

  /** The /api/state snapshot: workspace state, model lists, recipe defaults and samplers. */
  state(): StateSnapshot {
    const s = this.store.state;
    const cat = this.catalog;
    return {
      versions: s.versions,
      regions: s.regions,
      nextRegion: s.nextRegion,
      activeModel: s.activeModel,
      ops: s.ops.slice(-100),
      preferenceEvents: s.preferenceEvents.slice(-100),
      chatStart: s.chatStart,
      gpu: this.gpuState,
      models: { generate: cat.generate, edit: cat.edit, enhance: Object.keys(cat.family).filter((m) => cat.family[m]) },
      thinking: s.thinking,
      upscale: s.upscale ?? "lanczos",
      modelParams: s.modelParams,
      recipeDefaults: Object.fromEntries(
        Object.entries(cat.sample).map(([k, r]) => [
          k,
          {
            sample_steps: r.sample_steps as number | undefined,
            txt_cfg: (r.guidance as { txt_cfg?: number } | undefined)?.txt_cfg,
            sample_method: r.sample_method as string | undefined,
            ...(cat.family[k] ? { enhance: cat.enhanceDefault[k] } : {}),
          },
        ]),
      ),
      samplers: SAMPLERS,
      voice: {
        ...this.voiceSettings(),
        stt: this.voice.models.stt,
        tts: this.voice.models.tts,
        voices: this.voice.models.voices,
        sampleRate: this.voice.models.sampleRate,
      },
    };
  }

  voiceSettings(): VoiceSettings {
    return { ...DEFAULT_VOICE, ...this.store.state.voice };
  }

  /** Start following the agent's answers for speech. */
  async listen(): Promise<void> {
    this.stopLive ??= await this.agent.watchLive((live) => this.voice.update(live));
  }

  /** The model a chat message names; an unknown model is an error, never a fallback. */
  resolveModel(model?: string): string {
    if (!model) return this.store.state.activeModel;
    if (!Object.prototype.hasOwnProperty.call(this.catalog.family, model)) {
      throw new InvalidInput(`unknown or unavailable model ${model}; available: ${Object.keys(this.catalog.family).join(", ")}`);
    }
    return model;
  }

  /** Show or hide versions in the UI's candidate strip. */
  hide(ids: string[], hidden: boolean): void {
    for (const id of ids) {
      const v = this.store.version(id);
      if (v) v.hidden = hidden || undefined;
    }
    this.store.save();
  }

  /** Score a candidate image 1–5: a preference event the loop consumes as feedback. */
  score(image: string, score: number) {
    if (!this.store.version(image)) throw new InvalidInput(`unknown image ${image}`);
    if (!Number.isInteger(score) || score < 1 || score > 5) throw new InvalidInput("score must be an integer 1-5");
    return this.store.score(image, score);
  }

  /** Per-model sampling parameter overrides, validated and clamped. */
  async updateSettings(b: {
    thinking?: ThinkingLevel;
    modelParams?: Record<string, ModelParams | null>;
    upscale?: UpscaleBack;
    voice?: Partial<VoiceSettings>;
  }): Promise<{ thinking: ThinkingLevel; modelParams: Record<string, ModelParams>; voice: VoiceSettings }> {
    const v = b.voice;
    if (v !== undefined) {
      if (v.speak !== undefined && typeof v.speak !== "boolean") throw new InvalidInput("voice.speak must be true or false");
      if (v.autoSend !== undefined && typeof v.autoSend !== "boolean") throw new InvalidInput("voice.autoSend must be true or false");
      if (v.voice !== undefined && v.voice !== null && !this.voice.models.voices.includes(v.voice)) {
        throw new InvalidInput(`unknown voice ${v.voice}; available: ${this.voice.models.voices.join(", ")}`);
      }
    }
    if (b.thinking && !["off", "low", "medium", "high"].includes(b.thinking)) throw new InvalidInput("thinking must be off|low|medium|high");
    if (b.upscale !== undefined && !["lanczos", "bilinear"].includes(b.upscale)) throw new InvalidInput("upscale must be lanczos|bilinear");
    const cleanParams: Record<string, ModelParams> = {};
    const deleteParams: string[] = [];
    for (const [model, p] of Object.entries(b.modelParams ?? {})) {
      if (!Object.prototype.hasOwnProperty.call(this.catalog.family, model)) throw new InvalidInput(`unknown model ${model}`);
      if (p === null) deleteParams.push(model);
      else {
        if (p.sample_method && !SAMPLERS.includes(p.sample_method)) throw new InvalidInput(`unknown sampler ${p.sample_method}`);
        const clean: ModelParams = {};
        if (p.sample_steps) clean.sample_steps = Math.max(1, Math.min(150, Math.round(p.sample_steps)));
        if (p.txt_cfg !== undefined && p.txt_cfg !== null) clean.txt_cfg = Math.max(0, Math.min(30, Number(p.txt_cfg)));
        if (p.sample_method) clean.sample_method = p.sample_method;
        if (p.seed !== undefined && p.seed !== null) clean.seed = Math.round(Number(p.seed));
        if (typeof p.enhance === "boolean") clean.enhance = p.enhance;
        cleanParams[model] = clean;
      }
    }
    if (b.thinking) await this.agent.setThinking(b.thinking);
    if (b.upscale !== undefined) this.store.state.upscale = b.upscale;
    for (const model of deleteParams) delete this.store.state.modelParams[model];
    for (const [model, clean] of Object.entries(cleanParams)) this.store.state.modelParams[model] = clean;
    if (v) {
      this.store.state.voice = { ...this.voiceSettings(), ...v };
      if (v.speak === false) this.voice.interrupt();
      if (v.speak !== undefined) void this.syncVoicePin(v.speak);
    }
    this.store.save();
    return { thinking: this.store.state.thinking, modelParams: this.store.state.modelParams, voice: this.voiceSettings() };
  }

  /**
   * Synchronize a dynamic model-service residency pin for Studio's voice model with `voice.speak`.
   * Holds an SSE `/api/pins/:id/hold` stream while pinned so a Studio crash releases immediately,
   * and unpins with `unload=immediate` when voice output is turned off.
   */
  syncVoicePin(wantSpeak = this.voiceSettings().speak): Promise<void> {
    const model = this.voice.models.tts ?? this.voice.models.stt;
    if (!model) return Promise.resolve();
    this.voicePinQueue = this.voicePinQueue.then(async () => {
      if (wantSpeak) {
        if (this.voicePin?.model === model) return;
        await this.releaseVoicePin();
        try {
          const pin = await this.backend.createPin(model, { onRelease: "immediate" });
          const hold = new AbortController();
          this.voicePin = { id: pin.id, model, hold };
          void this.backend.holdPin(pin.id, hold.signal).then(() => {
            if (this.voicePin?.id === pin.id && !hold.signal.aborted) {
              this.voicePin = null;
            }
          });
        } catch (e) {
          process.stderr.write(`studio: could not pin voice model "${model}": ${(e as Error).message}\n`);
        }
      } else {
        await this.releaseVoicePin();
      }
    });
    return this.voicePinQueue;
  }

  private async releaseVoicePin(): Promise<void> {
    const cur = this.voicePin;
    if (!cur) return;
    this.voicePin = null;
    cur.hold.abort();
    await this.backend.releasePin(cur.id, "immediate").catch(() => {});
  }

  /** Import an image file (any sharp-readable format): raster conventions, asset, version. */
  async importImage(raw: Buffer, name: string): Promise<Version> {
    const raster = await toRaster(raw);
    const sha = this.store.putAsset(await rasterToPng(raster));
    const v = this.store.addVersion({ sha, width: raster.width, height: raster.height, name });
    this.store.save();
    return v;
  }

  /** Close agent, cancel active model-service tasks, close pixel pool, release voice pin and exclusivity, and remove the local dataDir lock. */
  async close(): Promise<void> {
    clearInterval(this.poll);
    this.voice.close();
    await this.stopLive?.().catch(() => {});
    try {
      await this.renderer.cancelCurrent().catch(() => {});
      await this.backend.cancelClientTasks().catch(() => {});
      await this.agent.close();
    } finally {
      await pixelPool().close().catch(() => {});
      await this.syncVoicePin(false).catch(() => {});
      const rel = await this.backend.release().catch(() => null);
      if (rel && !rel.released && rel.reason) {
        console.warn(`studio: model-service client lock not released (${rel.reason})`);
      }
      rmSync(this.lockFile, { force: true });
    }
  }
}

/** Single-instance lock per data dir using atomic O_CREAT|O_EXCL: two studios on one store would interleave its writes. */
function takeLock(dataDir: string): string {
  const lockFile = resolve(dataDir, "studio.pid");
  mkdirSync(dataDir, { recursive: true });
  for (let attempt = 0; attempt < 3; attempt++) {
    try {
      const fd = openSync(lockFile, "wx");
      try {
        writeSync(fd, String(process.pid));
      } finally {
        closeSync(fd);
      }
      return lockFile;
    } catch (e) {
      if ((e as NodeJS.ErrnoException).code !== "EEXIST") throw e;
      let other = NaN;
      try {
        other = Number(readFileSync(lockFile, "utf8").trim());
      } catch {
        continue; // lock vanished between EEXIST and read; retry
      }
      let alive = false;
      if (Number.isInteger(other) && other > 0) {
        try {
          process.kill(other, 0);
          alive = other !== process.pid;
        } catch (ke) {
          alive = (ke as NodeJS.ErrnoException).code === "EPERM";
        }
      }
      if (alive) throw new Error(`another studio is using ${dataDir} (pid ${other}); stop it first.`);
      try {
        unlinkSync(lockFile);
      } catch {
        // another process may have removed or replaced it; retry
      }
    }
  }
  throw new Error(`could not acquire lock on ${dataDir}`);
}

const HTTP_DEFAULT_CONTEXT = 131072;

/** Resolve a local model-service LLM or an `azure/<deployment>` role selection. */
export function llmOf(reg: RegistryView, name: string, role: string, azure?: StudioConfig["azure"]): BackendModel {
  if (name.startsWith("azure/")) return azureBackendModel(name, azure);
  const chat = reg.endpoints?.openai?.chat ?? {};
  const mappedEntryId = chat[name];
  const matches = (id: string) => id === name || (mappedEntryId !== undefined && id === mappedEntryId);

  const p = reg.profiles.find((x) => matches(x.id));
  if (p) {
    if (p.unavailable) throw new Error(`${role} ${p.id} is unavailable on model-service: ${p.unavailable}`);
    const publicId = chatModelIdFor(reg, name) ?? chatModelIdFor(reg, p.id);
    if (!publicId) {
      throw new Error(`${role} profile "${p.id}" is not bound under endpoints.openai.chat in model-service`);
    }
    return { id: publicId, name: p.name, contextWindow: p.context };
  }

  const h = (reg.http ?? []).find((x) => x.protocols.includes("openai-chat") && matches(x.id));
  if (h) {
    if (h.unavailable) throw new Error(`${role} ${h.id} is unavailable on model-service: ${h.unavailable}`);
    const publicId = chatModelIdFor(reg, name) ?? chatModelIdFor(reg, h.id);
    if (!publicId) {
      throw new Error(`${role} http engine "${h.id}" is not bound under endpoints.openai.chat in model-service`);
    }
    return { id: publicId, name: h.id, contextWindow: HTTP_DEFAULT_CONTEXT };
  }

  const rm = (reg.routerModels ?? []).find((x) => x.chat && matches(x.id));
  if (rm) {
    if (rm.unavailable) throw new Error(`${role} ${rm.id} is unavailable on model-service: ${rm.unavailable}`);
    const publicId = chatModelIdFor(reg, name) ?? chatModelIdFor(reg, rm.id);
    if (!publicId) {
      throw new Error(`${role} router model "${rm.id}" is not bound under endpoints.openai.chat in model-service`);
    }
    return { id: publicId, name: rm.id, contextWindow: rm.context };
  }

  const known = [
    ...reg.profiles.map((x) => {
      const pub = chatModelIdFor(reg, x.id);
      return pub ? `${x.id} (${pub})` : x.id;
    }),
    ...(reg.http ?? [])
      .filter((x) => x.protocols.includes("openai-chat"))
      .map((x) => {
        const pub = chatModelIdFor(reg, x.id);
        return pub ? `${x.id} (${pub})` : x.id;
      }),
    ...(reg.routerModels ?? [])
      .filter((x) => x.chat)
      .map((x) => {
        const pub = chatModelIdFor(reg, x.id);
        return pub ? `${x.id} (${pub})` : x.id;
      }),
  ];
  throw new Error(`${role} "${name}" is not a model-service LLM profile; known: ${known.join(", ") || "none"}`);
}

export async function openStudio(opts: OpenStudioOptions = {}): Promise<Studio> {
  const cfg = loadStudioConfig();
  const dataDir = opts.dataDir ?? cfg.dataDir;
  const lockFile = takeLock(dataDir);
  try {
    const clientId = `studio-${createHash("sha256").update(dataDir).digest("hex").slice(0, 8)}`;
    const backend = new BackendClient(cfg.backend, clientId, cfg.backendToken);
    const reg = await backend.registry();
    const catalog = catalogOf(reg);
    const store = new StudioStore(dataDir);
    const sessionId = backend.clientId;
    const orchestrator = llmOf(reg, opts.orchestrator ?? cfg.orchestrator, "orchestrator", cfg.azure);
    const judgeName = opts.judge ?? cfg.judge;
    const judge = judgeName && judgeName !== "none" ? llmOf(reg, judgeName, "judge", cfg.azure) : orchestrator;
    const azureDeployments = [orchestrator, judge]
      .filter((m) => m.provider === AZURE_PROVIDER)
      .map((m) => m.deployment ?? m.id);
    if (azureDeployments.length && cfg.azure) {
      await validateAzureAccess(cfg.azure, azureDeployments);
    }
    const renderer = new Renderer(store, backend, catalog, loadEnhancePrompts(cfg.prompts), sessionId);
    await renderer.reconcileInterrupted();
    const agent = new StudioAgent(store, renderer);
    await agent.open(
      {
        llm: createBackendModels(cfg.backend, sessionId, orchestrator, judge, cfg.backendToken, clientId, cfg.azure),
        catalog,
        lama: cfg.lama,
        defaults: cfg.defaults,
      },
      opts.mode,
      { budget: opts.budget, exploreModels: opts.exploreModels },
    );
    const voice = new Voice(backend, voiceModels(reg), () => ({ ...DEFAULT_VOICE, ...store.state.voice }));
    const studio = new Studio(backend, catalog, cfg.defaults, store, agent, renderer, lockFile, voice);
    await studio.listen();
    if (studio.voiceSettings().speak) void studio.syncVoicePin(true);
    return studio;
  } catch (e) {
    rmSync(lockFile, { force: true });
    throw e;
  }
}
