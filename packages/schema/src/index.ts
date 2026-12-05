/**
 * Wire types shared by the studio server (apps/server), the web UI (apps/web) and the CLI: what the HTTP API
 * returns and what the server persists in state.json. Types only; nothing here exists at run time.
 */

export interface Region {
  label: string; // "R3": global, never reused
  version: string;
  /** Bounding box in source pixels (the whole area for a box region; the strokes' extent for a painted one). */
  x: number;
  y: number;
  w: number;
  h: number;
  note?: string;
  /** Painted mask (brush): polylines with radius in source pixels. Absent = the box itself is the region. */
  strokes?: { points: [number, number][]; r: number }[];
  /** Tool task that created the region (mark_region's receipt): a resumed run returns this region, not a new one. Internal; clients never send it. */
  task?: string;
}

/** A region as a client sends it with a chat message. `fresh`: drawn in the UI and never stored yet (its label
 * came from the UI's counter and is reassigned if the server already gave it to another region). */
export type RegionInput = Omit<Region, "task"> & { fresh?: boolean };

/** POST /api/chat response: the attached regions' labels as stored, in the order sent. */
export interface ChatPostResult {
  ok: true;
  regions: string[];
}

export interface Version {
  id: string; // "v12": the one image handle the UI and the model use
  sha: string;
  width: number;
  height: number;
  name: string;
  parent?: string;
  opId?: string;
  /** Raw model output for edits (context crop, before blending). */
  raw?: string;
  /** Hidden from the strip by the user (a rejected candidate); nothing is deleted. */
  hidden?: boolean;
  createdAt: string;
}

export type OpStatus = "queued" | "running" | "done" | "failed" | "cancelled" | "interrupted";

/** A prompt enhancer's result: what it received, what it wrote (= plan.prompt), its reasoning. */
export interface Enhanced {
  model: string;
  /** Exactly what the enhancer received as user text. */
  input: string;
  /** The rewritten prompt sent to the diffusion model. */
  prompt: string;
  /** Qwen, Ideogram: aspect ratio chosen by the enhancer ("16:9"), "" when it follows the input. */
  ratio?: string;
  thinking?: string;
  ms: number;
  /** Tokens the enhancer call spent (llama-server reports usage); absent when the answer failed. */
  tokens?: { prompt: number; completion: number };
  error?: string;
}

/** Blend corrections applied to one edit candidate when pasting it back (images/blend.ts BlendStats). */
export interface BlendStats {
  version: string;
  gain: number[];
  offset: number[];
  membrane: number;
  keptOriginal: number;
  marginShift: number;
}

export interface ImageOp {
  id: string; // "op7"
  kind: "generate" | "edit" | "heal" | "retouch" | "import";
  /** Tool task that owns the op: a resumed tool finds its op instead of rendering twice. */
  taskId?: string;
  model: string;
  prompt: string;
  n: number;
  seed: number;
  width?: number;
  height?: number;
  source?: string;
  regions: Region[];
  /** Reference images passed to the model after the source (image 2, 3, ...). */
  references?: string[];
  /** Edits: render budget for the edited area in pixels (the tool's megapixels, else the studio default). */
  pixels?: number;
  /** Refine mode (edits): img2img from the source crop at this denoising strength instead of a full re-render. */
  strength?: number;
  /** The backend job that renders the op (generate, edit); a resumed op waits on it instead of resubmitting. */
  jobId?: string;
  /** Persisted before submission; unique even when fresh state restarts the visible op counter. Absent on legacy ops. */
  idempotencyKey?: string;
  /** Exact /api/tasks body persisted before submission so resume never re-enhances or changes the idempotency payload. */
  submittedTask?: Record<string, unknown>;
  /** Rewrite the prompt with the model's prompt enhancer before rendering (the backend runs it). */
  enhance?: boolean;
  /** The enhancer's result; reused when a resumed op renders again. */
  enhanced?: Enhanced;
  status: OpStatus;
  error?: string;
  candidates: string[];
  /** What was actually sent to sd-server (for replay and debugging). */
  plan?: { context?: { x: number; y: number; w: number; h: number }; width: number; height: number; prompt: string };
  /** Per-call sampling overrides from the tool arguments (a sweep); they win over the user's settings for this render only. */
  paramOverrides?: { sample_steps?: number; txt_cfg?: number };
  /** Effective sampling parameters sent to sd-server (recipe defaults + user overrides + tool arguments). */
  params?: Record<string, unknown>;
  renderMs?: number;
  /** Per-candidate blend corrections (tone match, membrane, kept-original fraction). */
  blend?: BlendStats[];
  createdAt: string;
  startedAt?: string;
  finishedAt?: string;
}

/** User overrides of a model's recipe defaults, applied to every render without restarting anything. */
export interface ModelParams {
  sample_steps?: number;
  txt_cfg?: number;
  sample_method?: string;
  /** Fixed seed; absent = random per request (the model may still pass one). */
  seed?: number;
  /** Prompt enhancer default for this model (the assistant may still choose); absent = on for flux3-klein only. */
  enhance?: boolean;
}

export type ThinkingLevel = "off" | "low" | "medium" | "high";

/**
 * How a model render is enlarged back to the source size when the context crop was upscaled to the
 * pixel budget (edit renders): Lanczos or bilinear interpolation. Downscaling the render always uses Lanczos.
 */
export type UpscaleBack = "lanczos" | "bilinear";

/** GET /api/state (Studio.state()): workspace state, model lists, recipe defaults and samplers. */
export interface StateSnapshot {
  versions: Version[];
  regions: Region[];
  nextRegion: number;
  activeModel: string;
  /** The last 100 ops. */
  ops: ImageOp[];
  /** The last 100 human scores (preference events). */
  preferenceEvents?: PreferenceEvent[];
  /** Start of the current chat (last New chat). */
  chatStart?: string;
  /** GPU supervisor state in words ("idle", "diffusion ready", ...). */
  gpu: string;
  models: { generate: readonly string[]; edit: readonly string[]; enhance: string[] };
  thinking: ThinkingLevel;
  upscale: UpscaleBack;
  modelParams: Record<string, ModelParams>;
  recipeDefaults: Record<string, ModelParams>;
  samplers: readonly string[];
  voice: VoiceState;
}

/** Voice settings the user chooses (persisted in studio state). */
export interface VoiceSettings {
  /** Read the assistant's replies aloud. */
  speak: boolean;
  /** TTS voice; null = the backend's default. */
  voice: string | null;
  /** Send a transcribed utterance at once instead of putting it in the message box. */
  autoSend: boolean;
}

/** What the backend offers for voice, and the user's settings. */
export interface VoiceState extends VoiceSettings {
  /** Backend ids of the transcription and speech models in use (null: none available). */
  stt: string | null;
  tts: string | null;
  voices: string[];
  /** PCM16 mono sample rate of streamed speech. */
  sampleRate: number;
}

/** Events of GET /api/voice/stream (server-sent): speech for the browser to play. */
export type VoiceEvent =
  | { type: "audio"; seq: number; pcm: string }
  | { type: "stop" }
  | { type: "idle" }
  | { type: "error"; message: string };

/** One located, fixable flaw from a structured judge review (plan 2026-11-03 §6). Locations are words;
 * boxes come from the orchestrator's mark_region grounding, never from the judge. */
export type ReviewDefect = {
  where: string;
  problem: string;
  fix?: string;
  severity: "major" | "minor";
};

/** The structured review format's parse: defects with severity plus the free-text verdict line. */
export type ParsedReview = {
  defects: ReviewDefect[];
  /** The `verdict:` line's text, or "" when the judge gave none. */
  verdict: string;
};

/** A human preference event: a 1–5 score (or a hide, which lives on the version) of a candidate
 * image. Feeds best-so-far and taste memory; an unexploited score is the loop's pending feedback. */
export interface PreferenceEvent {
  id: string; // "p7": monotonic
  image: string; // version id
  score: number; // 1–5
  at: string;
}

/** Why a run ended without an answer (pi's RunFailureReason), kept until the next run starts. */
export interface RunFailure {
  reason: string;
  detail?: string;
}

export interface ChatItem {
  id: string;
  role: "user" | "assistant" | "tool" | "reset" | "error";
  text: string;
  thinking?: string;
  aborted?: boolean;
  /** User messages: what was sent with the text. */
  data?: { text: string; image: string | null; regions: string[]; references?: string[]; model: string };
  tool?: { name: string; args?: Record<string, unknown>; details?: { candidates?: string[]; review?: ParsedReview; reviewMs?: number; opId?: string; region?: string; state?: string } | null; isError?: boolean };
  failure?: RunFailure;
}

/** GET /api/chat (StudioAgent.view()): the whole transcript plus the live run. */
export interface ChatView {
  items: ChatItem[];
  busy: boolean;
  partial?: string;
  partialThinking?: string;
  /** Tools of the running turn and their live state. */
  tools: { name: string; status: string; details?: { state?: string } }[];
  runFailure?: RunFailure;
}
