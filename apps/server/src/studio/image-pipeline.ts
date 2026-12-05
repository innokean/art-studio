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
 * `applyPost`, and `pixelPool().run("composite", ...)`) while delegating GPU execution
 * to `model-service` via `/v1/chat/completions` and single-step `/api/tasks` (`kind: "sd"`).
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

export type PostStep =
  | { step: "alpha-snap"; at?: "render" | "final"; outsideRegion?: boolean; lo?: number; hi?: number }
  | { step: "flatten"; at?: "render" | "final"; outsideRegion?: boolean; background?: string }
  | { step: "resize"; at?: "render" | "final"; outsideRegion?: boolean; width?: number; height?: number; fit?: "fill" | "contain" | "cover" | "inside"; kernel?: "lanczos3" | "bilinear" | "nearest" };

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

export async function applyPost(png: Buffer, steps: PostStep[]): Promise<{ png: Buffer; applied: PostStep[] }> {
  let out = png;
  const applied: PostStep[] = [];
  for (const s of steps) {
    if (s.step === "alpha-snap") {
      const lo = s.lo ?? 4;
      const hi = s.hi ?? 251;
      const r = await toRaster(out);
      for (let i = 3; i < r.data.length; i += 4) {
        const a = r.data[i]!;
        r.data[i] = a <= lo ? 0 : a >= hi ? 255 : a;
      }
      out = await rasterToPng(r);
      applied.push({ ...s, lo, hi });
    } else if (s.step === "flatten") {
      const background = s.background ?? "#ffffff";
      out = await rasterToPng(await toRaster(await sharp(out).flatten({ background }).png().toBuffer()));
      applied.push({ ...s, background });
    } else if (s.step === "resize") {
      const fit = s.fit ?? "inside";
      const kernel = s.kernel ?? "lanczos3";
      const k = kernel === "bilinear" ? "linear" : kernel;
      out = await rasterToPng(await toRaster(await sharp(out).resize(s.width, s.height, { fit, kernel: k as "lanczos3" }).png().toBuffer()));
      applied.push({ ...s, fit, kernel });
    } else {
      throw new Error(`post step "${(s as { step: string }).step}" is not implemented`);
    }
  }
  return { png: out, applied };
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
  post?: PostStep[];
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
  post: PostStep[];
}

/**
 * Compile a Studio generate/edit op into a single-step `model-service` `POST /api/tasks` body:
 * prepares edit crops & references, uploads blobs, optionally runs prompt enhancement over
 * `/v1/chat/completions` (sending `X-Prewarm-Target` when enhancement runs on another device).
 */
export async function prepareRender(
  spec: RenderSpec,
  catalog: Catalog,
  backend: BackendClient,
  enhancePrompts: EnhancePrompts,
): Promise<PreparedRender> {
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

  const perRef = Math.min(1024 * 1024, Math.floor((4 * 1024 * 1024) / Math.max(1, sentRefBytes.length)));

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
        const canvas = explicitSize ?? (family === "flux3" ? { width: 1024, height: 1024 } : undefined);
        const input: EnhanceInput = { family: family!, system, request: spec.prompt, images: sentRefBytes, ...(canvas ? { canvas } : {}) };
        enhanced = await runEnhancer(backend, binding, input, shouldPrewarm(binding) ? recipe.runtime : undefined, family === "ideogram");
      } else if (family === "ideogram") {
        throw new Error(`enhancer "${key}" or its prompt text is missing`);
      }
    }
    const chosenSize = explicitSize ?? sizeForRatio(enhanced?.ratio) ?? { width: 1024, height: 1024 };
    width = chosenSize.width;
    height = chosenSize.height;
    promptSent = enhanced && !enhanced.error ? enhanced.prompt : spec.prompt;

    if (sentRefBytes.length) {
      refBlobs = await Promise.all(
        sentRefBytes.map(async (b) => backend.putBlob(await prepareRefPng(b, perRef, catalog.maxImagePixels))),
      );
    }
  } else {
    if (!spec.sourceBytes) throw new Error("edit requires source image bytes");
    const sourceRaster = await toRaster(spec.sourceBytes);
    if (sourceRaster.width * sourceRaster.height > catalog.maxImagePixels) {
      throw new Error(`source is ${sourceRaster.width}×${sourceRaster.height}, above the ${catalog.maxImagePixels}-pixel limit`);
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
      Math.min(spec.pixels ?? DEFAULT_PIXELS, editPixelBudget(recipe.maxPixels, sentRefBytes.length)),
    );
    const upscaleBack = spec.upscaleBack ?? "lanczos";
    editState = { plan, sourceRaster, regions: spec.regions, upscaleBack };
    width = plan.width;
    height = plan.height;

    if (wantEnhance) {
      const boxed = recipe.id === "flux3-klein" && spec.regions.length > 0;
      const key = formatKey(family!, true, boxed);
      const binding = findEnhancer(catalog, key, family!);
      const system = enhancePrompts[key];
      if (binding && system) {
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
        enhanced = await runEnhancer(backend, binding, input, shouldPrewarm(binding) ? recipe.runtime : undefined, false);
      }
    }

    const ctxPng = await contextInput(sourceRaster, plan);
    const ctxSha = await backend.putBlob(ctxPng);
    const uploadedRefs = await Promise.all(
      sentRefBytes.map(async (b) => backend.putBlob(await prepareRefPng(b, perRef, catalog.maxImagePixels))),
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
    post: spec.post ?? [],
  };
}

async function runEnhancer(
  backend: BackendClient,
  binding: EnhancerBinding,
  input: EnhanceInput,
  prewarmTarget: string | undefined,
  required: boolean,
): Promise<Enhanced> {
  const { body, input: text } = await enhanceRequest(input, binding.modelId);
  const t0 = Date.now();
  try {
    const resText = await backend.chat(body, { prewarmTarget });
    return parseEnhanced(input, binding.modelId, text, resText, Date.now() - t0);
  } catch (e) {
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
  postApplied: PostStep[];
}

/**
 * Finalize a raw PNG returned by `model-service`:
 * - Plain `generate` with no `post` steps skips redundant decode/re-encode.
 * - Masked `edit` runs `applyPost(atRender)`, blends via `pixelPool().run("composite", ...)`
 *   (keeping outside region + feather byte-identical), then runs `applyPost(atFinal)`.
 */
export async function finalizeCandidate(rawPng: Buffer, prepared: Pick<PreparedRender, "edit" | "post">): Promise<FinalizedCandidate> {
  const isEdit = !!prepared.edit;
  const post = prepared.post;

  if (!isEdit && post.length === 0) {
    const meta = await sharp(rawPng).metadata();
    return { png: rawPng, width: meta.width!, height: meta.height!, postApplied: [] };
  }

  const atRender = post.filter((s) => (s.at ?? (isEdit ? "render" : "final")) === "render");
  const atFinal = post.filter((s) => (s.at ?? (isEdit ? "render" : "final")) === "final");
  const rendered = await applyPost(rawPng, atRender);

  if (!isEdit) {
    const normal = await rasterToPng(await toRaster(rendered.png));
    const fin = await applyPost(normal, atFinal);
    const meta = await sharp(fin.png).metadata();
    return { png: fin.png, width: meta.width!, height: meta.height!, postApplied: [...rendered.applied, ...fin.applied] };
  }

  const { sourceRaster, plan, regions, upscaleBack } = prepared.edit!;
  const comp = await pixelPool().run("composite", sourceRaster, rendered.png, plan, regions, { upscaleBack });
  const fin = await applyPost(comp.png, atFinal);
  const meta = await sharp(fin.png).metadata();
  return {
    png: fin.png,
    width: meta.width!,
    height: meta.height!,
    ...(comp.stats ? { blend: comp.stats as unknown as Record<string, unknown> } : {}),
    postApplied: [...rendered.applied, ...fin.applied],
  };
}
