import sharp from "sharp";
import {
  buildPrompt,
  contextInput,
  cropRaster,
  DEFAULT_PIXELS,
  editPixelBudget,
  fluxRows,
  planEdit,
  STUDIO_EDIT_TEMPLATES,
  type EditPlan,
} from "@editor/imaging/edit.ts";
import {
  iniSections,
  isIdeogramCaption,
  jpeg,
  parseJsonObject,
  ratio,
  reconcile,
  sizeForRatio,
  upsamplingInput,
  type BoxRow,
} from "@editor/imaging/formats.ts";
import { rasterToPng, toRaster, type Raster } from "@editor/imaging/pixels.ts";
import { pixelPool } from "@editor/imaging/pool.ts";
import type { BackendClient, Catalog, EnhancerBinding, EnhancePrompts, Family, RegistryRecipe } from "../backend.ts";

/**
 * Studio-owned image generation & masked-edit pipeline.
 * Owns domain logic (`planEdit`, `contextInput`, prompt-enhancer formatting/parsing,
 * and `pixelPool().run("composite", ...)`) while delegating GPU execution to
 * `model-service` via `/v1/chat/completions` and single-step `/api/tasks` (`kind: "sd"`).
 */

export interface SampleOverrides {
  sample_method?: string;
  sample_steps?: number;
  scheduler?: string;
  flow_shift?: number;
  custom_sigmas?: number[];
  txt_cfg?: number;
  img_cfg?: number;
  distilled_guidance?: number;
}

export interface PipelineRegion {
  x: number;
  y: number;
  w: number;
  h: number;
  label?: string;
  note?: string;
  strokes?: { points: [number, number][]; r: number }[];
}

export interface Enhanced {
  model: string;
  input: string;
  prompt: string;
  ratio?: string;
  thinking?: string;
  tokens?: { prompt: number; completion: number };
  ms: number;
  error?: string;
}

export interface EnhanceInput {
  family: Family;
  system: string;
  request: string;
  /** PNG: an edit's context crop first, then references. */
  images: Buffer[];
  canvas?: { width: number; height: number };
  locked?: BoxRow[];
}

const PUP_SCAFFOLD = {
  plain: "Reference images follow in order (the first image, the second image, ...).\nUser request: {instruction}\nOutput the caption.",
  bbox: "Reference images follow in attachment order: ref_image_0, ref_image_1, ...\nUser editing instruction: {instruction}\nDecide the edit, imagine the target image, and output the annotation record.",
};

const IDEOGRAM_USER = "TARGET IMAGE ASPECT RATIO: {{aspect_ratio}} (width:height).\nUser idea: {{original_prompt}}";

/** Deterministic reference selection: at most `max`, rotated by `key`. */
export function pickRefs(all: string[], max: number, key: number): { sent: string[]; dropped: { id: string; reason: string }[] } {
  if (max <= 0) return { sent: [], dropped: all.map((id) => ({ id, reason: "the recipe takes no reference images" })) };
  if (all.length <= max) return { sent: all, dropped: [] };
  const sent = Array.from({ length: max }, (_, i) => all[(key + i) % all.length]!);
  return {
    sent,
    dropped: all.filter((id) => !sent.includes(id)).map((id) => ({ id, reason: `the recipe takes ${max} reference image(s); rotated by seed` })),
  };
}

/** Merge recipe sample defaults with overrides into `sd-server`'s `sample_params` shape. */
export function sampleParams(recipe: RegistryRecipe, o: SampleOverrides | undefined): Record<string, unknown> {
  const base = structuredClone(recipe.sample) as Record<string, unknown> & { guidance?: Record<string, unknown> };
  if (!o) return base;
  const { txt_cfg, img_cfg, distilled_guidance, ...rest } = o;
  const guidance = {
    ...(base.guidance ?? {}),
    ...(txt_cfg !== undefined ? { txt_cfg } : {}),
    ...(img_cfg !== undefined ? { img_cfg } : {}),
    ...(distilled_guidance !== undefined ? { distilled_guidance } : {}),
  };
  return { ...base, ...rest, ...(Object.keys(guidance).length ? { guidance } : {}) };
}

export function formatKey(family: Family, withImages: boolean, boxed: boolean): string {
  if (family === "ideogram") return "ideogram";
  if (family === "qwen") return withImages ? "qwen-i2i" : "qwen-t2i";
  return withImages ? (boxed ? "flux3.i2i_bbox" : "flux3.i2i") : "flux3.t2i";
}

export function findEnhancer(catalog: Catalog, key: string, family: Family): EnhancerBinding | null {
  return catalog.enhancers[key] ?? catalog.enhancers[family] ?? null;
}

export async function enhanceRequest(
  t: EnhanceInput,
  modelId: string,
  opts: { thinking?: boolean; sampling?: Record<string, unknown> } = {},
): Promise<{ body: Record<string, unknown>; input: string }> {
  const withImages = t.images.length > 0;
  let system = t.system;
  let input: string;
  let images: Buffer[] = [];
  if (t.family === "ideogram") {
    const sections = t.system.includes("[SYSTEM]") ? iniSections(t.system) : { system: t.system };
    system = sections.system ?? t.system;
    input = (sections.user ?? IDEOGRAM_USER)
      .replace("{{aspect_ratio}}", t.canvas ? ratio(t.canvas.width, t.canvas.height) : "auto")
      .replace("{{original_prompt}}", t.request);
  } else if (t.family === "qwen") {
    input = !withImages && t.canvas ? `${t.request.trim().replace(/[.\s]+$/, "")}, ${ratio(t.canvas.width, t.canvas.height)}` : t.request;
    images = await Promise.all(t.images.map((png) => jpeg(png, 1024 * 1024)));
  } else if (withImages) {
    const boxed = !!t.locked?.length;
    input = PUP_SCAFFOLD[boxed ? "bbox" : "plain"].replace("{instruction}", boxed ? upsamplingInput(t.request, t.locked!) : t.request);
    const cap = [0, 1024 * 1024, 724 * 724][t.images.length] ?? 512 * 512;
    images = await Promise.all(t.images.map((png) => jpeg(png, cap, 32)));
  } else {
    input = t.canvas ? `TARGET CANVAS: ${ratio(t.canvas.width, t.canvas.height)}\n${t.request}` : t.request;
  }
  const content =
    images.length === 0
      ? input
      : [
          ...images.map((j) => ({ type: "image_url", image_url: { url: `data:image/jpeg;base64,${j.toString("base64")}` } })),
          { type: "text", text: input },
        ];
  const body = {
    model: modelId,
    messages: [
      { role: "system", content: system },
      { role: "user", content },
    ],
    ...(opts.sampling ?? {}),
    chat_template_kwargs: { enable_thinking: opts.thinking ?? false },
  };
  return { body, input };
}

export function parseEnhanced(t: EnhanceInput, model: string, input: string, responseText: string, ms: number): Enhanced {
  const parsed = JSON.parse(responseText) as {
    choices: { message: { content?: string; reasoning_content?: string } }[];
    usage?: { prompt_tokens?: number; completion_tokens?: number };
  };
  const msg = parsed.choices[0]!.message;
  const tokens = parsed.usage ? { prompt: parsed.usage.prompt_tokens ?? 0, completion: parsed.usage.completion_tokens ?? 0 } : undefined;
  let answer = (msg.content ?? "").trim();
  let thinking = msg.reasoning_content?.trim() || undefined;
  if (answer.includes("</think>")) {
    const cut = answer.lastIndexOf("</think>");
    thinking ??= answer.slice(0, cut).replace(/^<think>/, "").trim();
    answer = answer.slice(cut + 8).trim();
  }
  if (!answer) throw new Error(`${model}: empty answer`);
  const base = { model, input, ms, ...(tokens ? { tokens } : {}) };
  if (t.family === "ideogram") {
    const j = parseJsonObject(answer) as Record<string, unknown> | null;
    if (!j || typeof j.compositional_deconstruction !== "object") {
      throw new Error(`${model}: the answer is not a JSON caption: ${answer.slice(0, 200)}`);
    }
    return { ...base, prompt: JSON.stringify(j), ratio: typeof j.aspect_ratio === "string" ? j.aspect_ratio : "" };
  }
  if (t.family === "qwen") {
    const j = parseJsonObject(answer) as { rewritten_prompt?: string; wh_ratio?: string } | null;
    if (!j?.rewritten_prompt) {
      throw new Error(`${model}: the answer is not the expected JSON: ${answer.slice(0, 200)}`);
    }
    return { ...base, prompt: j.rewritten_prompt.trim(), ratio: j.wh_ratio ?? "", ...(thinking ? { thinking } : {}) };
  }
  return { ...base, prompt: t.locked?.length ? reconcile(answer, t.locked) : answer };
}

export async function prepareRefPng(bytes: Buffer, perRef: number, maxImagePixels: number): Promise<Buffer> {
  const img = sharp(bytes).rotate();
  const m = await img.metadata();
  const w = m.autoOrient?.width ?? m.width!;
  const h = m.autoOrient?.height ?? m.height!;
  if (w * h > maxImagePixels) throw new Error(`reference image is ${w}×${h}, above the ${maxImagePixels}-pixel limit`);
  const s = Math.min(1, Math.sqrt(perRef / (w * h)));
  return img.resize(Math.max(1, Math.round(w * s)), Math.max(1, Math.round(h * s))).flatten({ background: "#ffffff" }).png().toBuffer();
}

export interface RenderSpec {
  kind: "generate" | "edit";
  recipeId: string;
  prompt: string;
  n: number;
  seed: number;
  idempotencyKey: string;
  label: string;
  sessionId: string;
  priority: "interactive" | "batch";
  width?: number;
  height?: number;
  enhance?: boolean;
  sampleOverrides?: SampleOverrides;
  /** References as `{ id, bytes }` (in order). */
  references: { id: string; bytes: Buffer }[];
  /** Edit-only fields. */
  sourceBytes?: Buffer;
  regions: PipelineRegion[];
  pixels?: number;
  strength?: number;
  upscaleBack?: "lanczos" | "bilinear";
}

export interface PrepareOptions {
  signal?: AbortSignal;
  /** Skip HEAD dedup and re-upload blobs (used on 400 "blob not uploaded" recovery). */
  forceBlobUpload?: boolean;
  /** Reuse a persisted task body on resume (skips prompt enhancement and redundant blob uploads). */
  reuseTaskBody?: Record<string, unknown>;
  /** Previously persisted prompt-enhancer result to preserve on resume. */
  reuseEnhanced?: Enhanced | null;
  onState?: (s: string) => void;
}

export interface PreparedRender {
  taskBody: Record<string, unknown>;
  recipe: RegistryRecipe;
  promptSent: string;
  paramsSent: Record<string, unknown>;
  width: number;
  height: number;
  refsSentIds: string[];
  refsDropped: { id: string; reason: string }[];
  enhanced: Enhanced | null;
  edit?: {
    plan: EditPlan;
    sourceRaster: Raster;
    regions: PipelineRegion[];
    upscaleBack: "lanczos" | "bilinear";
  };
}

async function buildEditState(spec: RenderSpec, recipe: RegistryRecipe, sentRefCount: number, maxImagePixels: number) {
  if (!spec.sourceBytes) throw new Error("edit requires source image bytes");
  const sourceRaster = await toRaster(spec.sourceBytes);
  if (sourceRaster.width * sourceRaster.height > maxImagePixels) {
    throw new Error(`source is ${sourceRaster.width}×${sourceRaster.height}, above the ${maxImagePixels}-pixel limit`);
  }
  for (const r of spec.regions) {
    if (r.x + r.w > sourceRaster.width || r.y + r.h > sourceRaster.height) {
      throw new Error(`region ${r.label ?? `${r.x},${r.y}`} lies outside the ${sourceRaster.width}×${sourceRaster.height} source`);
    }
  }
  const plan = planEdit(
    sourceRaster.width,
    sourceRaster.height,
    spec.regions,
    Math.min(spec.pixels ?? DEFAULT_PIXELS, editPixelBudget(recipe.maxPixels, sentRefCount)),
  );
  return { plan, sourceRaster, regions: spec.regions, upscaleBack: spec.upscaleBack ?? ("lanczos" as const) };
}

/**
 * Compile a Studio generate/edit op into a single-step `model-service` `POST /api/tasks` body:
 * prepares edit crops & references, uploads blobs, optionally runs prompt enhancement over
 * `/v1/chat/completions` (sending `X-Prewarm-Target` when enhancement runs on another device).
 *
 * On resume (`opts.reuseTaskBody`), skips enhancement and blob upload and only rebuilds local
 * compositing state (unless `opts.forceBlobUpload` is set to recover from an evicted blob).
 */
export async function prepareRender(
  spec: RenderSpec,
  catalog: Catalog,
  backend: BackendClient,
  enhancePrompts: EnhancePrompts,
  opts: PrepareOptions = {},
): Promise<PreparedRender> {
  opts.signal?.throwIfAborted();
  const recipe = catalog.recipes[spec.recipeId];
  if (!recipe) {
    throw new Error(`unknown or unavailable recipe "${spec.recipeId}"; available: ${Object.keys(catalog.recipes).join(", ") || "none"}`);
  }
  if (!recipe[spec.kind]) {
    throw new Error(`recipe "${spec.recipeId}" cannot ${spec.kind}`);
  }
  if (spec.kind === "edit" && recipe.maxInputImages < 1) {
    throw new Error(`recipe "${spec.recipeId}" takes no input images, so it cannot edit`);
  }

  const maxRefs = Math.max(0, recipe.maxInputImages - (spec.kind === "edit" ? 1 : 0));
  const refIds = spec.references.map((r) => r.id);
  const { sent: refsSentIds, dropped: refsDropped } = pickRefs(refIds, maxRefs, spec.seed);
  const refBytesById = new Map(spec.references.map((r) => [r.id, r.bytes]));
  const sentRefBytes = refsSentIds.map((id) => refBytesById.get(id)!);
  const sample = sampleParams(recipe, spec.sampleOverrides);
  const perRef = Math.min(1024 * 1024, Math.floor((4 * 1024 * 1024) / Math.max(1, sentRefBytes.length)));

  // Fast resume path: reuse the exact persisted taskBody and enhanced record without re-calling the enhancer.
  if (opts.reuseTaskBody) {
    const editState =
      spec.kind === "edit" ? await buildEditState(spec, recipe, sentRefBytes.length, catalog.maxImagePixels) : undefined;
    if (opts.forceBlobUpload) {
      if (editState) {
        const ctxPng = await contextInput(editState.sourceRaster, editState.plan);
        await backend.putBlob(ctxPng, { force: true, signal: opts.signal });
      }
      if (sentRefBytes.length) {
        await Promise.all(
          sentRefBytes.map(async (b) => backend.putBlob(await prepareRefPng(b, perRef, catalog.maxImagePixels), { force: true, signal: opts.signal })),
        );
      }
    }
    const reused = opts.reuseTaskBody;
    return {
      taskBody: reused,
      recipe,
      promptSent: String(reused.prompt ?? spec.prompt),
      paramsSent: (reused.sample as Record<string, unknown> | undefined) ?? sample,
      width: Number(reused.width ?? editState?.plan.width ?? spec.width ?? 1024),
      height: Number(reused.height ?? editState?.plan.height ?? spec.height ?? 1024),
      refsSentIds,
      refsDropped,
      enhanced: opts.reuseEnhanced ?? null,
      ...(editState ? { edit: editState } : {}),
    };
  }

  const family = catalog.family[recipe.id] ?? null;
  const wantEnhance = family !== null && (spec.enhance ?? recipe.enhanceDefault);
  const sdDevices = new Set(catalog.runtimeDevices[recipe.runtime] ?? []);
  const shouldPrewarm = (binding: EnhancerBinding) =>
    binding.devices.length > 0 && sdDevices.size > 0 && binding.devices.every((d) => !sdDevices.has(d));

  let enhanced: Enhanced | null = null;
  let promptSent: string;
  let width: number;
  let height: number;
  let editState: PreparedRender["edit"];
  let refBlobs: string[] = [];
  let initImageBlob: string | undefined;

  if (spec.kind === "generate") {
    let explicitSize: { width: number; height: number } | null = null;
    if (spec.width && spec.height) {
      if (spec.width * spec.height > recipe.maxPixels) {
        throw new Error(`${spec.width}×${spec.height} exceeds ${recipe.id}'s limit of ${recipe.maxPixels} pixels`);
      }
      explicitSize = { width: spec.width, height: spec.height };
    }
    const caption = family === "ideogram" && isIdeogramCaption(spec.prompt);
    if (family === "ideogram" && !caption && !wantEnhance) {
      throw new Error(`${recipe.id} needs a JSON caption: enable its prompt enhancer or send a JSON caption`);
    }
    if (wantEnhance && !caption) {
      const key = formatKey(family!, sentRefBytes.length > 0, false);
      const binding = findEnhancer(catalog, key, family!);
      const system = enhancePrompts[key];
      if (binding && system) {
        opts.onState?.("enhancing prompt");
        const canvas = explicitSize ?? (family === "flux3" ? { width: 1024, height: 1024 } : undefined);
        const input: EnhanceInput = { family: family!, system, request: spec.prompt, images: sentRefBytes, ...(canvas ? { canvas } : {}) };
        enhanced = await runEnhancer(
          backend,
          binding,
          input,
          shouldPrewarm(binding) ? recipe.runtime : undefined,
          family === "ideogram",
          opts.signal,
          opts.onState,
        );
      } else if (family === "ideogram") {
        throw new Error(`enhancer "${key}" or its prompt text is missing`);
      }
    }
    opts.signal?.throwIfAborted();
    const chosenSize = explicitSize ?? sizeForRatio(enhanced?.ratio) ?? { width: 1024, height: 1024 };
    width = chosenSize.width;
    height = chosenSize.height;
    promptSent = enhanced && !enhanced.error ? enhanced.prompt : spec.prompt;

    if (sentRefBytes.length) {
      refBlobs = await Promise.all(
        sentRefBytes.map(async (b) =>
          backend.putBlob(await prepareRefPng(b, perRef, catalog.maxImagePixels), { force: opts.forceBlobUpload, signal: opts.signal }),
        ),
      );
    }
  } else {
    editState = await buildEditState(spec, recipe, sentRefBytes.length, catalog.maxImagePixels);
    const { plan, sourceRaster } = editState;
    width = plan.width;
    height = plan.height;

    if (wantEnhance) {
      const boxed = recipe.id === "flux3-klein" && spec.regions.length > 0;
      const key = formatKey(family!, true, boxed);
      const binding = findEnhancer(catalog, key, family!);
      const system = enhancePrompts[key];
      if (binding && system) {
        opts.onState?.("enhancing prompt");
        const cropPng = await rasterToPng(cropRaster(sourceRaster, plan.context));
        const reqText = boxed
          ? spec.prompt
          : [spec.prompt, ...spec.regions.map((r) => r.note ?? "")].map((t) => t.trim()).filter(Boolean).join(". ");
        const input: EnhanceInput = {
          family: family!,
          system,
          request: reqText,
          images: [cropPng, ...sentRefBytes],
          ...(boxed ? { locked: fluxRows(spec.prompt, spec.regions, plan) } : {}),
        };
        enhanced = await runEnhancer(
          backend,
          binding,
          input,
          shouldPrewarm(binding) ? recipe.runtime : undefined,
          false,
          opts.signal,
          opts.onState,
        );
      }
    }
    opts.signal?.throwIfAborted();

    const ctxPng = await contextInput(sourceRaster, plan);
    const ctxSha = await backend.putBlob(ctxPng, { force: opts.forceBlobUpload, signal: opts.signal });
    const uploadedRefs = await Promise.all(
      sentRefBytes.map(async (b) =>
        backend.putBlob(await prepareRefPng(b, perRef, catalog.maxImagePixels), { force: opts.forceBlobUpload, signal: opts.signal }),
      ),
    );
    refBlobs = [ctxSha, ...uploadedRefs];
    if (spec.strength !== undefined) initImageBlob = ctxSha;
    promptSent =
      enhanced && !enhanced.error
        ? enhanced.prompt
        : buildPrompt(recipe.id, spec.prompt, spec.regions, plan, uploadedRefs.length, STUDIO_EDIT_TEMPLATES);
  }

  const taskBody: Record<string, unknown> = {
    kind: "sd",
    idempotencyKey: spec.idempotencyKey,
    recipe: recipe.id,
    prompt: promptSent,
    width,
    height,
    n: spec.n,
    seed: spec.seed,
    ...(refBlobs.length ? { references: refBlobs } : {}),
    ...(initImageBlob ? { initImage: initImageBlob, strength: spec.strength } : {}),
    ...(Object.keys(sample).length ? { sample } : {}),
    priority: spec.priority,
    sessionId: spec.sessionId,
    label: spec.label,
  };

  return {
    taskBody,
    recipe,
    promptSent,
    paramsSent: sample,
    width,
    height,
    refsSentIds,
    refsDropped,
    enhanced,
    ...(editState ? { edit: editState } : {}),
  };
}

async function runEnhancer(
  backend: BackendClient,
  binding: EnhancerBinding,
  input: EnhanceInput,
  prewarmTarget: string | undefined,
  required: boolean,
  signal?: AbortSignal,
  onState?: (s: string) => void,
): Promise<Enhanced> {
  const { body, input: text } = await enhanceRequest(input, binding.modelId);
  const t0 = Date.now();
  try {
    const resText = await backend.chat(body, {
      prewarmTarget,
      signal,
      onRetry: (e, ms) => onState?.(`${e.type ?? "busy"}, retrying enhancer in ${Math.ceil(ms / 1000)}s`),
    });
    return parseEnhanced(input, binding.modelId, text, resText, Date.now() - t0);
  } catch (e) {
    if (signal?.aborted) throw e;
    const error = String((e as Error).message ?? e);
    if (required) throw new Error(`enhancer "${binding.modelId}" failed: ${error}`);
    return { model: binding.modelId, input: text, prompt: input.request, ms: Date.now() - t0, error };
  }
}

export interface FinalizedCandidate {
  png: Buffer;
  width: number;
  height: number;
  blend?: Record<string, unknown>;
}

/**
 * Finalize a raw PNG returned by `model-service`:
 * - Plain `generate` skips redundant decode/re-encode.
 * - Masked `edit` blends via `pixelPool().run("composite", ...)` (keeping outside region + feather byte-identical).
 */
export async function finalizeCandidate(rawPng: Buffer, prepared: Pick<PreparedRender, "edit">): Promise<FinalizedCandidate> {
  if (!prepared.edit) {
    const meta = await sharp(rawPng).metadata();
    return { png: rawPng, width: meta.width!, height: meta.height! };
  }

  const { sourceRaster, plan, regions, upscaleBack } = prepared.edit;
  const comp = await pixelPool().run("composite", sourceRaster, rawPng, plan, regions, { upscaleBack });
  const meta = await sharp(comp.png).metadata();
  return {
    png: comp.png,
    width: meta.width!,
    height: meta.height!,
    ...(comp.stats ? { blend: comp.stats as unknown as Record<string, unknown> } : {}),
  };
}
