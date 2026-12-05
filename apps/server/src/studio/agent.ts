import { copyFileSync, mkdirSync, readFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { BACKGROUND_CONTEXT as ctx } from "@earendil-works/chord/context";
import { arr, bool, int, num, obj, oneOf, opt, str } from "@earendil-works/pi-schema";
import {
  AssistantEntry,
  configure,
  createRegistry,
  defineExtension,
  defineTool,
  Harness,
  section,
  type Conversation,
  type EntryRecord,
  type EntryId,
  type Extension,
  type Storage,
  type Submission,
  type ToolExecutionResult,
} from "@earendil-works/pi-durable";
import { openNodeSqliteStorage } from "@earendil-works/pi-durable/storage/sqlite/node";
import type { Model, ProviderStreams } from "@earendil-works/pi-ai";
import sharp from "sharp";
import type { Catalog } from "../backend.ts";
import type { StudioDefaults } from "../config.ts";
import { LOCAL_PROVIDER, type BackendLlm } from "../engines/llm-provider.ts";
import { heal as healImage, Lama } from "../images/inpaint.ts";
import { rasterToPng, toRaster, type Raster, type Rect } from "@editor/imaging/pixels.ts";
import { adjust as adjustImage, clone as cloneImage, straightenPoints, warp as warpImage } from "../images/retouch.ts";
import { shapesOf } from "@editor/imaging/edit.ts";
import { filesWorkspace, insideDir, PYTHON_PROJECT } from "./files.ts";
import { JUDGE_PROMPT, parseReview } from "./review.ts";
import { RenderBudget } from "./budget.ts";
import type { Renderer } from "./renderer.ts";
import type { ChatItem, ChatView, RegionInput, RunFailure } from "@editor/schema";
import type { ImageOp, Region, StudioStore, ThinkingLevel } from "./store.ts";

/** What the agent needs from its host: the backend LLMs, the backend's recipe catalog and the LaMa model. */
export interface AgentSetup {
  llm: BackendLlm;
  catalog: Catalog;
  lama?: string;
  /** Candidates and edit resolution unless the user asks otherwise (config/studio.json `defaults`). */
  defaults: StudioDefaults;
}

/**
 * The model for a render: the tool's choice, else the active model. A model without the capability
 * is an error naming the ones that have it, never a silent substitution.
 */
export function modelFor(kind: "generate" | "edit", models: string[], arg: string | undefined, active: string): string {
  const model = arg ?? active;
  if (!models.includes(model)) throw new Error(`${model} cannot ${kind}${arg ? "" : " (it is the active model)"}; pass model as one of: ${models.join(", ")}`);
  return model;
}

/** The enhancer setting for a render: tool argument, else the user's setting, else the recipe's default. */
export function enhanceFor(catalog: Catalog, params: { enhance?: boolean } | undefined, model: string, arg?: boolean): boolean | undefined {
  return catalog.family[model] ? (arg ?? params?.enhance ?? catalog.enhanceDefault[model]) : undefined;
}

/** The agent's interaction mode: who answers its questions and asks for reviews. */
export type StudioMode = "interactive" | "autonomous";

/** Token use per LLM role, from pi-durable's `pi.usage` ledgers (llama-server-reported counts). */
export interface UsageRoles {
  /** The orchestrator's conversation (slot 0). */
  orchestrator: { input: number; output: number };
  /** The judge's review conversation (its own server, or slot 1 via the -judge model id). */
  judge: { input: number; output: number };
  /** One-off side requests (mark_region grounding on slot 1). */
  side: { input: number; output: number };
}

/** Prompt shared by both modes; the interaction policy below is appended per mode. */
const CORE = `You are the assistant of a local image creation and editing studio. You work by calling tools; the images they produce appear in a workspace next to this chat.

Handles:
- Images are v1, v2, ... Regions are R1, R2, ... Use only handles that appear in the conversation; never invent them.
- Every user message ends with a [context] block: the current image, the regions attached to the message (with notes), and the active model.

How to act:
- New picture -> generate. Write one detailed, concrete prompt: subject, composition, setting, lighting, colour palette, medium/style, camera or rendering details. Keep every explicit wish of the requester.
- The prompt never sets the aspect ratio — the size of the render does (the driver or the tool picks the size). Do not write formats ("2:3", "portrait orientation") into a prompt; describe the composition instead. A format named in a prompt cannot change the image, so never treat its absence in the picture as a flaw.
- Change to an existing picture -> edit on the current image (unless another is named), passing the attached regions. Local fixes (hands, a hat, a garment, a face, an object) need a region; only a change that is clearly global (whole style, colour grade, season) needs none.
- The edit instruction describes only the change, concretely ("Correct the left hand: five fingers, natural joints, relaxed grip on the cup"). The tool already adds "keep everything else unchanged".
- After a tool returns, answer in one or two sentences: which handles were made and anything notable. Do not praise the result.
- If a tool fails, say so plainly and suggest one concrete next step.

When a fix is asked for ("the eyes are bad, fix them"):
- Look at the close-up of the attached region (it comes with the message) and, if needed, call inspect for more detail.
- The yellow outline (box) or yellow paint (painted mask) in a close-up is the region; only pixels inside it can change. First check that the thing named lies inside the outline. If it does not (for example the outline surrounds the mouth while the request talks about the eyes), say what the outline covers and do not edit until the region is corrected (how: see Interaction).
- First state in one sentence what exactly is wrong (e.g. "the left iris is larger and looks up-left while the right looks at the camera").
- Then edit with an instruction that describes the corrected end state precisely (e.g. "Make both eyes the same size, irises centred and looking at the camera, matching catchlights; keep eyelids, lashes and skin texture").
- If the box is too tight for the fix (the object extends beyond it) or far too large, say so and do not edit until the region is corrected.
- Prefer the instant deterministic tools whenever nothing new has to be drawn; they cannot hallucinate and change only the region:
  - small defect to remove (blemish, spot, stray hair, dust, small unwanted object) -> heal (fills from the surroundings);
  - the same on repeating texture (fabric, wall, foliage, sky) where heal would look smeared -> clone (copies real texture; automatic source);
  - a patch slightly too bright/dark/saturated/warm, noisy, blotchy or soft -> adjust (small values, 0.1-0.3);
  - a line that should be straight, or a slightly wrong contour -> warp (inspect with grid first to read pixel coordinates).
  If the result is not good enough, say so and offer edit (diffusion).
- Subtle corrections that keep the object (smooth a blemish, clean texture, fix a slightly bent line or a small shape error) -> edit with strength 0.25-0.35 (refine mode: re-renders from the existing pixels, so tones and layout stay). Replacing or adding something (new hat, different garment, missing finger) -> no strength.
- Edited areas are tone-matched to their surroundings automatically.
- Edit resolution (megapixels): how many pixels the model renders for the edited area (the region plus its margin, or the whole image); the result is scaled to fit. The default ({EDIT_MP} MP) suits most edits. Raise it (up to 4) when the user asks for more detail or sharpness, or for fine detail in a small region (face, eyes, hands, small text, fine texture); lower it for quick drafts. Time grows faster than the pixels: 4 MP takes about 15× as long as 1 MP.
- Parameter sweeps (steps, cfg): pass sample_steps / txt_cfg per call and keep the outcome comparable with the same fixed seed; one combination per call. Each op records what was actually sent (visible as its parameters).

Models (pass model only when one is named):
- qwen-image-21: generate + edit, strong prompt following and text. qwen-image-21-turbo: fast drafts (generate only).
- flux3-klein: generate + edit, photographic detail.
- ideogram4: generate; best for typography, posters, logos and layout. Its enhancer (on by default) turns your prompt into the JSON caption the model needs; quote exact text to render in the prompt.
- z-image-turbo (fast) and z-image: generate; photorealism.
- fibo2-dev: generate + edit; follows long structured (JSON) captions. fibo2-edit-turbo: fast edits only.
- moss-image-sft: generate.
- Prompt enhancers: qwen-image-21*, flux3-klein and ideogram4 can first rewrite your prompt with their own enhancer model (flux3-klein and ideogram4: on by default, ~10-30 s; qwen: off by default, 30-90 s). Qwen's and Ideogram's may choose the aspect ratio when no size is given. The tool result quotes the rewritten prompt. With an enhancer, write the intent faithfully and concretely and let the enhancer expand it; keep the exact words for text that must appear in the image.

References:
- Images attached as references are listed in the [context] block as ref handles (they are ordinary image handles such as v7).
- Pass them in the references argument and say in the instruction how to use each one, by position: for edit, the image being edited is the first image and references are the second, third, ...; for generate, references are the first, second, ...
- Example: "Repaint the jacket in the fabric pattern of the second image." or "Create a portrait of the woman in the style of the first image: ...".
`;

/** Interaction policy, appended to the core prompt per mode (plan 2026-11-03 §3.2). */
const INTERACTION: Record<StudioMode, string> = {
  interactive: `
Interaction (the user is here, sees the images in the workspace and judges them; ask when something is unclear):
- Use the active model unless the user names another one. Do not switch models on your own; you may suggest one.
- {CANDIDATES}
- Local fixes need a region. If none is attached, or the attached one is wrong, too tight or far too large, ask the user to draw or correct the box. You may propose one with mark_region (it appears on their canvas); then stop and let the user confirm or adjust it before you edit. Never edit with a region you proposed until the user has confirmed it, and never replace a box the user drew with your own.
- Keep using a reference for later requests only while the user's intent clearly continues; otherwise ask.
- Call review only when the user asks for an assessment, critique or check. Report its findings faithfully and concisely; the user decides.`,
  autonomous: `
Interaction (autonomous run: no one watches or answers questions; decide and act):
- Never ask a question and never wait for an answer; there is no user present. Check your results with review; the requester judges the final result after the run.
- Work on the current image from the [context] block. Never switch models on your own.
- Local fixes need a region; if none is attached, create it with mark_region from a description. If the outline covers the wrong thing or is too tight or far too large, call mark_region again with a more precise description (or an explicit box).
- {CANDIDATES}
- After producing or changing images, call review on the one image you consider your result before finishing. Fix the review's major findings; do not act on minor ones.
- When the request is satisfied (or cannot be), end the reply with a final line "state: done v<N> <one-line reason>"; otherwise end it with "state: continue v<N> <what you will do next>". v<N> is the image that is your current result.`,
};

const plural = (n: number) => `${n} candidate${n === 1 ? "" : "s"}`;
const orchestratorPrompt = (mode: StudioMode, defaults: StudioDefaults, exploreModels = false) =>
  `${CORE.replace("{EDIT_MP}", String(defaults.editMegapixels))}${INTERACTION[mode].replace("{CANDIDATES}", `Make ${plural(defaults.generateCandidates)} per generate and ${plural(defaults.editCandidates)} per edit unless the user asks for more (options, variations, a number).`)}${exploreModels && mode === "autonomous" ? "\n- Model exploration is on: you may try other models from the lists when they plausibly serve the request better; say why." : ""}`;

const FILES = (dir: string) => `Working folder: ${dir}
- bash, read, write and edit_file work there (it is the current directory); file paths outside it are refused. Use it for scripts, SVG, notes and intermediate files.
- Call export_image and import_image as tools, not shell commands. export_image writes an image (vN) there as a PNG; import_image brings a file back as a new image, or composites it over an image (over: vN), e.g. an SVG with text or shapes.
- Each bash call is a fresh shell starting in this folder (cd does not carry over).
- Python: use \`python\` for scripts. Studio supplies the dedicated venv at ${PYTHON_PROJECT}/.venv, already on PATH with numpy, pillow (PIL), opencv (cv2, headless), scipy and scikit-image; no activation is needed. Keep this environment and its locked packages unchanged unless the user asks to modify dependencies. If \`python\` or a supplied package is missing, report incomplete Studio setup (\`npm run tools:python\`, then restart Studio), rather than switching to system Python.
- Node: require("sharp") works in node scripts run from this folder (it renders SVG too). exiftool is installed. No ImageMagick.
- Fonts for SVG text: DejaVu Sans/Serif/Mono, Liberation Sans/Serif/Mono, Ubuntu, Cantarell, Noto (many scripts). Name one of these in font-family; others fall back.
- Prefer the image tools for image work; use files and scripts for what they cannot do (exact text and graphics, batch work, measurements).`;

type Box = { x: number; y: number; w: number; h: number };

/**
 * JPEG preview for the model; `outline` (source pixels) is drawn as a yellow box, or for a painted region as
 * translucent yellow paint, so the model sees exactly what a region covers. Exported for the portfolio
 * driver's review batch, which sends the judge the same image blocks the review tool does.
 */
export async function preview(png: Buffer, maxSide: number, crop?: Box, outline?: Box & { strokes?: Region["strokes"] }, grid = false) {
  let src = png;
  if (crop) src = await sharp(png).extract({ left: crop.x, top: crop.y, width: crop.w, height: crop.h }).png().toBuffer();
  if (grid) {
    // Coordinate grid in image pixels (labels on the top and left edges), so the model can read positions.
    const meta = await sharp(src).metadata();
    const W = meta.width!, H = meta.height!, x0 = crop?.x ?? 0, y0 = crop?.y ?? 0;
    const k = Math.max(W, H) / maxSide; // source px per preview px
    const step = [5, 10, 20, 25, 50, 100, 200, 250, 500].find((s) => Math.max(W, H) / s <= 12) ?? 1000;
    const fs = 13 * k;
    let g = "";
    for (let x = Math.ceil(x0 / step) * step; x < x0 + W; x += step)
      g += `<line x1="${x - x0}" y1="0" x2="${x - x0}" y2="${H}"/><text x="${x - x0 + 2 * k}" y="${fs}">${x}</text>`;
    for (let y = Math.ceil(y0 / step) * step; y < y0 + H; y += step)
      g += `<line x1="0" y1="${y - y0}" x2="${W}" y2="${y - y0}"/><text x="${2 * k}" y="${y - y0 - 2 * k}">${y}</text>`;
    const svg = `<svg width="${W}" height="${H}" xmlns="http://www.w3.org/2000/svg"><g stroke="#00e5ff" stroke-opacity="0.55" stroke-width="${k}" fill="#00e5ff" font-family="sans-serif" font-size="${fs}" paint-order="stroke">${g}</g></svg>`;
    src = await sharp(src).composite([{ input: Buffer.from(svg), left: 0, top: 0 }]).png().toBuffer();
  }
  if (outline) {
    const meta = await sharp(src).metadata();
    const ox = outline.x - (crop?.x ?? 0), oy = outline.y - (crop?.y ?? 0);
    const sw = Math.max(2, Math.round((3 * Math.max(meta.width!, meta.height!)) / maxSide));
    const ox0 = crop?.x ?? 0, oy0 = crop?.y ?? 0;
    const shape = outline.strokes?.length
      ? `<g fill="none" stroke="#ffd400" stroke-linecap="round" stroke-linejoin="round" opacity="0.45">${outline.strokes
          .map((s) => {
            const pts = s.points.length === 1 ? [s.points[0]!, [s.points[0]![0] + 0.01, s.points[0]![1]]] : s.points;
            return `<polyline points="${pts.map(([x, y]) => `${x - ox0},${y - oy0}`).join(" ")}" stroke-width="${2 * s.r}"/>`;
          })
          .join("")}</g>`
      : `<rect x="${ox}" y="${oy}" width="${outline.w}" height="${outline.h}" fill="none" stroke="#ffd400" stroke-width="${sw}"/>`;
    const svg = `<svg width="${meta.width}" height="${meta.height}" xmlns="http://www.w3.org/2000/svg">${shape}</svg>`;
    src = await sharp(src).composite([{ input: Buffer.from(svg), left: 0, top: 0 }]).png().toBuffer();
  }
  const jpg = await sharp(src).resize(maxSide, maxSide, { fit: "inside", withoutEnlargement: false }).flatten({ background: "#808080" }).jpeg({ quality: 90 }).toBuffer();
  return { type: "image" as const, data: jpg.toString("base64"), mimeType: "image/jpeg" };
}

export class StudioAgent {
  private readonly store: StudioStore;
  private readonly renderer: Renderer;
  harness!: Harness;
  root!: Conversation;
  /** The judge model and its pinned stream function, for driver-executed review batches
   * (portfolio runs, studio/portfolio-host.ts). One-shot streamSimple calls with the same
   * leased fetch, slot pinning and thinking budget the review conversation path uses. */
  judge!: Model<"openai-completions">;
  judgeApi!: ProviderStreams;
  private storage!: Storage;
  /**
   * Transcript entries older than the view's window, oldest first. These are immutable, so they are scanned once
   * and extended when the window moves.
   */
  private older: { below: number; entries: EntryRecord[] } = { below: 0, entries: [] };
  private lastImageSent: string | null = null;
  private mode: StudioMode = "interactive";
  /** The run's original instruction in autonomous mode; the review tool sends it to the judge verbatim. */
  private request: string | null = null;
  /** Candidate-image budget for diffusion ops (autonomous runs); null = unlimited (the studio). */
  private renderBudget: RenderBudget | null = null;
  /** --explore-models: lifts the autonomous prompt's "never switch models". */
  private exploreModels = false;

  constructor(store: StudioStore, renderer: Renderer) {
    this.store = store;
    this.renderer = renderer;
  }

  async open(setup: AgentSetup, mode: StudioMode = "interactive", opts: { budget?: RenderBudget; exploreModels?: boolean } = {}) {
    this.mode = mode;
    this.renderBudget = opts.budget ?? null;
    this.exploreModels = opts.exploreModels ?? false;
    const { models, orchestrator, judge, judgeApi, side } = setup.llm;
    const catalog = setup.catalog;
    const store = this.store;
    const renderer = this.renderer;

    const imageOp = async (taskId: string, make: () => Omit<ImageOp, "id" | "createdAt" | "status" | "candidates">, onState: (s: string) => void) => {
      let op = store.opForTask(taskId);
      if (op?.status === "done") return op; // receipt: a resumed call does not render again
      op ??= store.addOp(make());
      if (this.renderBudget && !this.renderBudget.take(op.n)) {
        // In-turn cap (plan §9): refuse the render so the orchestrator can finish within its other caps.
        op.status = "failed";
        op.error = `render budget exhausted (${this.renderBudget.max} candidate images per run); finish with what you have and answer with the state: line`;
        store.save();
        return op;
      }
      return renderer.run(op, onState);
    };

    const opResult = async (op: ImageOp): Promise<ToolExecutionResult> => {
      if (op.status !== "done") {
        return { output: [{ type: "text", text: `${op.kind} ${op.status}${op.error ? `: ${op.error}` : ""}` }], isError: true, details: { opId: op.id, status: op.status } };
      }
      const images = [];
      for (const id of op.candidates) {
        const v = store.version(id)!;
        // For edits the model sees the edited context area, where the change is; for generations the whole image.
        images.push(await preview(readFileSync(store.assetPath(v.sha)), 512, op.plan?.context));
      }
      const e = op.enhanced;
      const enh = !e
        ? ""
        : e.error
          ? ` Prompt enhancer failed (${e.error.slice(0, 200)}); the prompt was used as written.`
          : ` Prompt rewritten by ${e.model} in ${(e.ms / 1000).toFixed(0)} s${op.kind === "generate" && op.plan ? ` (size ${op.plan.width}×${op.plan.height})` : ""}: "${e.prompt.length > 600 ? e.prompt.slice(0, 600) + "…" : e.prompt}"`;
      const size = op.kind === "edit" && op.plan ? ` Rendered at ${op.plan.width}×${op.plan.height} (${((op.plan.width * op.plan.height) / 2 ** 20).toFixed(1)} MP) for a ${op.plan.context?.w}×${op.plan.context?.h} area${op.renderMs ? `, ${Math.round(op.renderMs / 1000)} s` : ""}.` : "";
      const text = `${op.kind} done with ${op.model}: ${op.candidates.join(", ")}${op.kind !== "generate" ? ` (edited from ${op.source}; previews show the edited area)` : ""}.${size}${enh}`;
      return { output: [{ type: "text", text }, ...images], details: { opId: op.id, candidates: op.candidates, model: op.model, kind: op.kind } };
    };

    const seedFor = (model: string, seed?: number) => seed ?? store.state.modelParams[model]?.seed ?? Math.floor(Math.random() * 2 ** 31);
    // Tool argument, else the user's setting for the model, else on for FLUX.3 klein (trained on enhanced prompts)
    // and Ideogram 4 (trained on JSON captions only).
    const enhance = (model: string, arg?: boolean) => enhanceFor(catalog, store.state.modelParams[model], model, arg);
    // A tool enum needs at least one value; without any usable recipe the tool reports the backend's state when called.
    const modelParam = (models: string[]) => opt(models.length ? oneOf(models as [string, ...string[]], { description: "Only when the user asks for a specific model" }) : str());
    /** Per-call sampling overrides from tool arguments (parameter sweeps); they win over the user's settings for this render only. */
    const overridesFor = (args: { sample_steps?: number; txt_cfg?: number }) =>
      args.sample_steps !== undefined || args.txt_cfg !== undefined ? { sample_steps: args.sample_steps, txt_cfg: args.txt_cfg } : undefined;
    const ENHANCE = opt(
      bool({
        description:
          "Rewrite the prompt with the model's own prompt enhancer first (qwen-image-21*, flux3-klein, ideogram4; ignored otherwise). Omit to use the default for the model; pass only when the user asks.",
      }),
    );
    const checkRefs = (refs?: string[]) => {
      for (const r of refs ?? []) if (!store.version(r)) throw new Error(`unknown reference ${r}`);
      return refs?.length ? refs : undefined;
    };

    const resolveRegions = (labels: string[] | undefined, image: string): Region[] => {
      const out: Region[] = [];
      for (const l of labels ?? []) {
        const r = store.region(l);
        if (!r) throw new Error(`unknown region ${l}`);
        if (r.version !== image) {
          // Regions are drawn on one image; candidates of the same edit share its geometry.
          const a = store.version(r.version);
          const b = store.version(image);
          if (!a || !b || a.width !== b.width || a.height !== b.height) throw new Error(`region ${l} was drawn on ${r.version}, not ${image}`);
        }
        out.push(r);
      }
      return out;
    };

    const generate = defineTool({
      name: "generate",
      description: "Render new candidate images from a detailed text prompt. Pass requested dimensions as width and height for native generation, not a smaller render followed by upscaling; the backend checks the selected recipe's pixel budget.",
      parameters: obj({
        prompt: str({ description: "Detailed, concrete image description" }),
        n: opt(int({ minimum: 1, maximum: 4, description: `Candidates (default ${setup.defaults.generateCandidates}); more only when the user asks for options or a number` })),
        model: modelParam(catalog.generate),
        references: opt(arr(str({ description: "Image handle of a reference, e.g. v7" }), { maxItems: 3 })),
        width: opt(int({ minimum: 512, multipleOf: 16 })),
        height: opt(int({ minimum: 512, multipleOf: 16 })),
        seed: opt(int()),
        sample_steps: opt(int({ minimum: 1, maximum: 150, description: "Override the model's sampling steps for this render only (parameter sweeps)" })),
        txt_cfg: opt(num({ minimum: 0, maximum: 20, description: "Override the model's CFG (text guidance) for this render only (parameter sweeps)" })),
        enhance: ENHANCE,
      }),
      replay: "safe",
      execute: async (args, api, context) => {
        const model = modelFor("generate", catalog.generate, args.model, store.state.activeModel);
        const op = await imageOp(
          String(api.taskId),
          () => ({
            kind: "generate",
            taskId: String(api.taskId),
            model,
            prompt: args.prompt,
            n: args.n ?? setup.defaults.generateCandidates,
            seed: seedFor(model, args.seed),
            references: checkRefs(args.references),
            // No size = 1024×1024, or the aspect ratio Qwen's or Ideogram's enhancer picks for the content.
            ...(args.width || args.height ? { width: args.width ?? 1024, height: args.height ?? 1024 } : {}),
            enhance: enhance(model, args.enhance),
            paramOverrides: overridesFor(args),
            regions: [],
          }),
          (s) => void api.details({ state: s }, context).catch(() => {}),
        );
        return opResult(op);
      },
    });

    const edit = defineTool({
      name: "edit",
      description: "Edit an existing image. With regions, only the boxed areas change (exactly; the rest stays pixel-identical). Without regions, a global edit.",
      parameters: obj({
        image: str({ description: "Image handle, e.g. v3" }),
        instruction: str({ description: "The change only, concrete and imperative" }),
        regions: opt(arr(str({ description: "Region handle, e.g. R2" }))),
        references: opt(arr(str({ description: "Image handle of a reference, e.g. v7" }), { maxItems: 3 })),
        model: modelParam(catalog.edit),
        n: opt(int({ minimum: 1, maximum: 4, description: `Candidates (default ${setup.defaults.editCandidates}); more only when the user asks for options or a number` })),
        megapixels: opt(
          num({
            minimum: 0.25,
            maximum: 4,
            description: `Render resolution of the edited area in megapixels (default ${setup.defaults.editMegapixels}). Higher = more detail, much slower (4 ≈ 15× the time of 1); capped by the model's limit.`,
          }),
        ),
        seed: opt(int()),
        strength: opt(
          num({
            minimum: 0.1,
            maximum: 0.8,
            description: "Refine mode: re-render from the existing pixels at this strength instead of from scratch. 0.2-0.35 for subtle fixes (blemish, texture, small shape correction) that must keep tones and layout; omit for replacing or adding things.",
          }),
        ),
        sample_steps: opt(int({ minimum: 1, maximum: 150, description: "Override the model's sampling steps for this render only (parameter sweeps)" })),
        txt_cfg: opt(num({ minimum: 0, maximum: 20, description: "Override the model's CFG (text guidance) for this render only (parameter sweeps)" })),
        enhance: ENHANCE,
      }),
      replay: "safe",
      execute: async (args, api, context) => {
        if (!store.version(args.image)) throw new Error(`unknown image ${args.image}`);
        const regions = resolveRegions(args.regions, args.image);
        const model = modelFor("edit", catalog.edit, args.model, store.state.activeModel);
        const op = await imageOp(
          String(api.taskId),
          () => ({
            kind: "edit",
            taskId: String(api.taskId),
            model,
            prompt: args.instruction,
            n: args.n ?? setup.defaults.editCandidates,
            pixels: Math.round((args.megapixels ?? setup.defaults.editMegapixels) * 1024 * 1024),
            seed: seedFor(model, args.seed),
            source: args.image,
            regions,
            references: checkRefs(args.references),
            ...(args.strength !== undefined ? { strength: args.strength } : {}),
            enhance: enhance(model, args.enhance),
            paramOverrides: overridesFor(args),
          }),
          (s) => void api.details({ state: s }, context).catch(() => {}),
        );
        return opResult(op);
      },
    });

    /**
     * CPU image ops (no GPU lease): one candidate, recorded like renders. The op is keyed by tool task id, so a
     * resumed call returns the finished op instead of applying the change twice.
     */
    const cpuOp = async (
      taskId: string,
      image: string,
      regions: Region[],
      model: string,
      prompt: string,
      params: Record<string, unknown>,
      run: (source: Raster) => Promise<{ out: Raster; crops: Rect[] }>,
    ) => {
      const source = store.version(image)!;
      let op = store.opForTask(taskId);
      if (op?.status === "done") return op;
      op ??= store.addOp({ kind: model === "lama" ? "heal" : "retouch", taskId, model, prompt, n: 1, seed: 0, source: image, regions });
      Object.assign(op, { status: "running", startedAt: new Date().toISOString(), error: undefined, candidates: [], params });
      store.save();
      try {
        const t0 = performance.now();
        const { out, crops } = await run(await toRaster(readFileSync(store.assetPath(source.sha))));
        const x = Math.min(...crops.map((c) => c.x)), y = Math.min(...crops.map((c) => c.y));
        const context = { x, y, w: Math.max(...crops.map((c) => c.x + c.w)) - x, h: Math.max(...crops.map((c) => c.y + c.h)) - y };
        const v = store.addVersion({ sha: store.putAsset(await rasterToPng(out)), width: source.width, height: source.height, name: `${op.id}·1`, parent: source.id, opId: op.id });
        Object.assign(op, { candidates: [v.id], plan: { context, width: context.w, height: context.h, prompt }, renderMs: Math.round(performance.now() - t0), status: "done" });
      } catch (e) {
        Object.assign(op, { status: "failed", error: String((e as Error).message ?? e) });
      }
      op.finishedAt = new Date().toISOString();
      store.save();
      return op;
    };
    const target = (image: string, labels: string[]) => {
      if (!store.version(image)) throw new Error(`unknown image ${image}`);
      return resolveRegions(labels, image);
    };
    const regionsParam = arr(str({ description: "Region handle, e.g. R2" }), { minItems: 1 });
    // pi-schema's tuple() emits `items: false`, which llama-server's grammar converter rejects ("schema must be an
    // object"); a 2-element bounded array is the same contract in a form it accepts. pairsOf restores the pair typing.
    const point = arr(num(), { minItems: 2, maxItems: 2, description: "[x, y] in image pixels" });
    const pairsOf = (label: string, pts: number[][], min: number, max: number): [number, number][] => {
      if (pts.length < min || pts.length > max) throw new Error(`${label} needs ${min}-${max} points`);
      return pts.map((p) => {
        if (p.length !== 2) throw new Error(`each ${label} point is [x, y] in image pixels`);
        return [p[0]!, p[1]!];
      });
    };

    const lama = setup.lama ? new Lama(setup.lama) : null;
    const heal = defineTool({
      name: "heal",
      description:
        "Remove a small defect inside regions by filling it from its surroundings (LaMa inpainting, about a second, no diffusion): blemish, spot, stray hair, dust, a small unwanted object, a smudge or artefact. Invents nothing new; for replacing or adding content use edit.",
      parameters: obj({
        image: str({ description: "Image handle, e.g. v3" }),
        regions: arr(str({ description: "Region handle, e.g. R2: a painted mask or a tight box over the defect" }), { minItems: 1 }),
      }),
      replay: "safe",
      execute: async (args, api) => {
        if (!lama) throw new Error("heal is not configured (lama in config/studio.json)");
        const regions = target(args.image, args.regions);
        const op = await cpuOp(String(api.taskId), args.image, regions, "lama", "LaMa fill (shape + feather)", {}, (src) => healImage(lama, src, shapesOf(regions)));
        return opResult(op);
      },
    });

    const adjust = defineTool({
      name: "adjust",
      description:
        "Deterministic local retouch inside regions, instant, no diffusion: smooth (edge-preserving: skin, blotches, banding), denoise, sharpen, and brightness/contrast/saturation/warmth. Use for a patch that is slightly too bright, dark, saturated, noisy or soft. Values are small: 0.1-0.3 is subtle.",
      parameters: obj({
        image: str({ description: "Image handle, e.g. v3" }),
        regions: regionsParam,
        smooth: opt(num({ minimum: 0, maximum: 1 })),
        denoise: opt(num({ minimum: 0, maximum: 1 })),
        sharpen: opt(num({ minimum: 0, maximum: 1 })),
        brightness: opt(num({ minimum: -1, maximum: 1, description: "±1 = about ±1 stop" })),
        contrast: opt(num({ minimum: -1, maximum: 1 })),
        saturation: opt(num({ minimum: -1, maximum: 1 })),
        warmth: opt(num({ minimum: -1, maximum: 1, description: "negative = cooler, positive = warmer" })),
      }),
      replay: "safe",
      execute: async (args, api) => {
        const { image, regions: labels, ...a } = args;
        const regions = target(image, labels);
        const desc = Object.entries(a).map(([k, v]) => `${k} ${v}`).join(", ");
        if (!desc) throw new Error("adjust needs at least one setting");
        const op = await cpuOp(String(api.taskId), image, regions, "adjust", desc, a, async (src) => {
          const r = adjustImage(src, shapesOf(regions), a);
          return { out: r.out, crops: [r.crop] };
        });
        return opResult(op);
      },
    });

    const cloneTool = defineTool({
      name: "clone",
      description:
        "Clone stamp, instant, no diffusion: fill regions with real texture copied from elsewhere in the image, blended to the new surroundings. Good for repeating texture (fabric, skin, wall, foliage, sky) where heal looks smeared. Without an offset the best matching nearby source is found automatically.",
      parameters: obj({
        image: str({ description: "Image handle, e.g. v3" }),
        regions: arr(str({ description: "Region handle, e.g. R2" }), { minItems: 1 }),
        source_offset: opt(arr(int(), { minItems: 2, maxItems: 2, description: "[dx, dy] in pixels from the region to the source area; omit for automatic" })),
      }),
      replay: "safe",
      execute: async (args, api) => {
        const regions = target(args.image, args.regions);
        const so = args.source_offset && pairsOf("source_offset", [args.source_offset], 1, 1)[0];
        const params: Record<string, unknown> = { automatic: !so };
        const op = await cpuOp(String(api.taskId), args.image, regions, "clone", so ? "clone from the given offset" : "clone, automatic source", params, async (src) => {
          const r = cloneImage(src, shapesOf(regions), so ? { dx: -so[0], dy: -so[1] } : undefined);
          params.source_offset = [-r.offset.dx, -r.offset.dy]; // saved with the op when it finishes
          return { out: r.out, crops: [r.crop] };
        });
        return opResult(op);
      },
    });

    const warpTool = defineTool({
      name: "warp",
      description:
        "Geometric correction inside regions, instant, no diffusion: straighten a line that should be straight (give 3-8 points along it in `line`, ends first and last; the ends must lie on straight, correct parts of it; inner points only say where to sample, the actual bend is measured from the image), or move control points `from` -> `to` (bend, nudge, fix a slightly wrong shape). Coordinates are image pixels: use inspect with grid to read them. Pixels at the region border stay put.",
      parameters: obj({
        image: str({ description: "Image handle, e.g. v3" }),
        regions: arr(str({ description: "Region handle, e.g. R2" }), { minItems: 1 }),
        line: opt(arr(point, { minItems: 3, maxItems: 12 })),
        from: opt(arr(point, { minItems: 1, maxItems: 12 })),
        to: opt(arr(point, { minItems: 1, maxItems: 12 })),
      }),
      replay: "safe",
      execute: async (args, api) => {
        const regions = target(args.image, args.regions);
        const line = args.line ? pairsOf("line", args.line, 3, 12) : undefined;
        const argFrom = args.from ? pairsOf("from", args.from, 1, 12) : undefined;
        const argTo = args.to ? pairsOf("to", args.to, 1, 12) : undefined;
        // A line is located in the image by its cross-section (coordinates read off a preview are a few px off).
        const sp = line ? straightenPoints(await toRaster(readFileSync(store.assetPath(store.version(args.image)!.sha))), line) : undefined;
        const from = sp?.from ?? argFrom;
        const to = sp?.to ?? argTo;
        if (!from || !to || from.length !== to.length) throw new Error("warp needs line, or from and to with the same number of points");
        const op = await cpuOp(String(api.taskId), args.image, regions, "warp", line ? `straighten ${JSON.stringify(line)}` : `warp ${JSON.stringify(from)} -> ${JSON.stringify(to)}`, { from, to }, async (src) => {
          const r = warpImage(src, shapesOf(regions), from, to);
          return { out: r.out, crops: [r.crop] };
        });
        return opResult(op);
      },
    });

    // Working folder for scripts and files (pi's bash/read/write/edit), and the bridge to the image store.
    const files = await filesWorkspace(resolve(store.dir, "files"));
    const inFolder = (p: string) => {
      const abs = insideDir(files.dir, p);
      if (!abs) throw new Error(`${p} is outside the working folder ${files.dir}`);
      return abs;
    };

    const importImage = defineTool({
      name: "import_image",
      description:
        "Put an image file from the working folder into the workspace as a new image (PNG, JPEG, WebP, SVG, ...). With over, the file is composited over that image at its full size: transparent PNG or SVG overlays (text, shapes, diagrams, frames). Make an overlay SVG the size of the image (width, height and viewBox = the image's pixel size).",
      parameters: obj({
        path: str({ description: "File path in the working folder" }),
        over: opt(str({ description: "Image handle to composite the file over, e.g. v12" })),
      }),
      replay: "safe",
      execute: async (args, api) => {
        const abs = inFolder(args.path);
        const base = args.over ? store.version(args.over) : undefined;
        if (args.over && !base) throw new Error(`unknown image ${args.over}`);
        const taskId = String(api.taskId);
        let op = store.opForTask(taskId);
        if (op?.status !== "done") {
          op ??= store.addOp({ kind: "import", taskId, model: "file", prompt: base ? `${args.path} over ${base.id}` : args.path, n: 1, seed: 0, regions: [], ...(base ? { source: base.id } : {}) });
          Object.assign(op, { status: "running", startedAt: new Date().toISOString(), error: undefined, candidates: [] });
          store.save();
          try {
            const file = readFileSync(abs);
            let png: Buffer;
            if (base) {
              const layer = await sharp(file).resize(base.width, base.height, { fit: "fill" }).png().toBuffer();
              png = await sharp(store.assetPath(base.sha)).composite([{ input: layer }]).png().toBuffer();
            } else png = file;
            const raster = await toRaster(png); // EXIF orientation, sRGB, RGBA (plan §7.1)
            const v = store.addVersion({ sha: store.putAsset(await rasterToPng(raster)), width: raster.width, height: raster.height, name: args.path, ...(base ? { parent: base.id } : {}), opId: op.id });
            Object.assign(op, { candidates: [v.id], status: "done" });
          } catch (e) {
            Object.assign(op, { status: "failed", error: String((e as Error).message ?? e) });
          }
          op.finishedAt = new Date().toISOString();
          store.save();
        }
        return opResult(op);
      },
    });

    const exportImage = defineTool({
      name: "export_image",
      description: "Write an image of the workspace to the working folder as a PNG file, to process it with scripts (then import_image the result).",
      parameters: obj({
        image: str({ description: "Image handle, e.g. v12" }),
        path: opt(str({ description: "Target path in the working folder; default <handle>.png" })),
      }),
      replay: "safe",
      execute: async (args) => {
        const v = store.version(args.image);
        if (!v) throw new Error(`unknown image ${args.image}`);
        const rel = args.path ?? `${v.id}.png`;
        const abs = inFolder(rel);
        mkdirSync(dirname(abs), { recursive: true });
        copyFileSync(store.assetPath(v.sha), abs);
        return { output: [{ type: "text", text: `wrote ${rel} (${v.width}×${v.height} PNG, RGBA)` }] };
      },
    });

    const inspect = defineTool({
      name: "inspect",
      description: "Look at an image, or at a region of it, at higher detail. grid: overlay image-pixel coordinates (for warp points and clone offsets).",
      parameters: obj({ image: str(), region: opt(str()), grid: opt(bool()) }),
      execute: async (args) => {
        const v = store.version(args.image);
        if (!v) throw new Error(`unknown image ${args.image}`);
        let crop: Box | undefined;
        let outline: Box | undefined;
        if (args.region) {
          const r = store.region(args.region);
          if (!r) throw new Error(`unknown region ${args.region}`);
          const pad = Math.round(0.25 * Math.max(r.w, r.h));
          const x = Math.max(0, r.x - pad), y = Math.max(0, r.y - pad);
          crop = { x, y, w: Math.min(v.width, r.x + r.w + pad) - x, h: Math.min(v.height, r.y + r.h + pad) - y };
          outline = r;
        }
        const note = args.region ? ` around ${args.region} (yellow outline or paint = the region; only pixels inside it can change)` : "";
        const gridNote = args.grid ? " Cyan grid lines are labelled with image-pixel x (top) and y (left) coordinates." : "";
        return { output: [{ type: "text", text: `${args.image}${note}.${gridNote}` }, await preview(readFileSync(store.assetPath(v.sha)), 1024, crop, outline, args.grid)] };
      },
    });

    // Grounding: locate a described thing and turn the 0-1000 box into padded, clamped image pixels.
    // Exported for tests (spike 03 measured the model: [x1, y1, x2, y2] on a 0-1000 grid, accurate).
    const markRegion = defineTool({
      name: "mark_region",
      description:
        "Create a region on an image by locating a described thing (grounding, a few seconds), or from explicit coordinates. Stores the region and returns a close-up with the yellow outline, so you can check what it covers before editing. Use the region handle with edit, heal, adjust, clone or warp.",
      parameters: obj({
        image: str({ description: "Image handle, e.g. v3" }),
        description: opt(str({ description: "What to locate, concrete: 'the left hand holding the cup'" })),
        box: opt(obj({ x: int(), y: int(), w: int(), h: int() }, { description: "Region box in image pixels, only when you read the coordinates off inspect with grid (previews are scaled, so their pixels are not image pixels); otherwise give a description" })),
      }),
      replay: "safe",
      execute: async (args, api) => {
        const v = store.version(args.image);
        if (!v) throw new Error(`unknown image ${args.image}`);
        if (!args.description && !args.box) throw new Error("mark_region needs a description or a box");
        const png = readFileSync(store.assetPath(v.sha));
        // Receipt: return the region the receipt names, unchanged.
        const taskId = String(api.taskId);
        const existing = store.state.regions.find((r) => r.task === taskId);
        let box: Rect;
        let note: string | undefined;
        if (existing) {
          const pad = Math.round(0.25 * Math.max(existing.w, existing.h));
          const cx = Math.max(0, existing.x - pad), cy = Math.max(0, existing.y - pad);
          const crop = { x: cx, y: cy, w: Math.min(v.width, existing.x + existing.w + pad) - cx, h: Math.min(v.height, existing.y + existing.h + pad) - cy };
          return {
            output: [
              { type: "text", text: `${existing.label} on ${v.id}: x=${existing.x} y=${existing.y} w=${existing.w} h=${existing.h}${existing.note ? ` (${existing.note})` : ""}. The close-up shows the yellow outline; only pixels inside it change.` },
              await preview(png, 512, crop, { ...existing }),
            ],
            details: { region: existing.label },
          };
        }
        if (args.box) {
          box = args.box;
          note = args.description;
        } else {
          note = args.description;
          // Coordinates are relative to the image, so the request can use the small JPEG preview.
          const image = await preview(png, 1024);
          // The orchestrator's model on slot 1: slot 0 holds its conversation and must not be evicted.
          const completion = await models.completeSimple(
            side,
            {
              messages: [
                {
                  role: "user",
                  timestamp: Date.now(),
                  content: [
                    image,
                    { type: "text", text: `Locate in this image: ${args.description}. Output only JSON: {"bbox_2d": [x1, y1, x2, y2]} with coordinates on a 0-1000 grid.` },
                  ],
                },
              ],
            } as unknown as Parameters<typeof models.completeSimple>[1],
            { maxTokens: 300, reasoning: "off" } as never,
          );
          const text = completion.content.filter((b) => b.type === "text").map((b) => (b as { text: string }).text).join("");
          const grounded = groundBox(text, v.width, v.height);
          if (!grounded) return { output: [{ type: "text", text: `Could not locate "${args.description}" (got: ${text.slice(0, 200) || "nothing"}). Inspect the image and pass a box instead.` }], isError: true };
          box = grounded;
        }
        // Model coordinates are approximate: clamp whatever we got to the image.
        const clamped = { x: Math.max(0, Math.min(v.width - 1, box.x)), y: Math.max(0, Math.min(v.height - 1, box.y)), w: 0, h: 0 };
        clamped.w = Math.max(1, Math.min(v.width, box.x + box.w) - clamped.x);
        clamped.h = Math.max(1, Math.min(v.height, box.y + box.h) - clamped.y);
        const label = `R${store.state.nextRegion}`;
        store.putRegions([{ label, version: v.id, ...clamped, note, task: taskId }]);
        store.save();
        // Close-up with the yellow outline, as for attached regions (plan: the model must see what the box covers).
        const pad = Math.round(0.25 * Math.max(clamped.w, clamped.h));
        const cx = Math.max(0, clamped.x - pad), cy = Math.max(0, clamped.y - pad);
        const crop = { x: cx, y: cy, w: Math.min(v.width, clamped.x + clamped.w + pad) - cx, h: Math.min(v.height, clamped.y + clamped.h + pad) - cy };
        return {
          output: [
            { type: "text", text: `${label} on ${v.id}: x=${clamped.x} y=${clamped.y} w=${clamped.w} h=${clamped.h}${note ? ` (${note})` : ""}. The close-up shows the yellow outline; only pixels inside it change.` },
            await preview(png, 512, crop, { ...clamped }),
          ],
          details: { region: label },
        };
      },
    });

    const review: Extension = defineExtension({
      name: "review",
      tools: [
        defineTool({
          name: "review",
          description:
            this.mode === "autonomous"
              ? "Thorough independent review of images by a separate critic (about a minute). Call it on your result image after you produce or change images, before finishing."
              : "Thorough independent review of images by a separate critic (about a minute). Only when the user asks for an assessment.",
          parameters: obj({
            // Autonomous runs judge one image per call (judges_1: multi-image ranking showed position bias).
            images: arr(str(), { minItems: 1, maxItems: this.mode === "autonomous" ? 1 : 4 }),
            request: str({ description: "What the user asked for, in their words" }),
          }),
          replay: "safe",
          execute: async (args, api, context) => {
            const childId = await api.commit(async (tx) => {
              const existing = (await tx.scanConversations({ ownerTaskId: api.taskId }, 1)).items[0];
              const id = existing?.id ?? (await tx.createConversation({ ownership: { kind: "task", taskId: api.taskId } })).id;
              // Re-configured every time so a changed judge model takes effect on the same conversation.
              await configure(tx, id, { model: { provider: judge.provider, modelId: judge.id }, thinkingLevel: "medium", extensions: [], instructions: JUDGE_PROMPT });
              return id;
            }, context);
            await api.details({ conversationId: childId, state: "reviewing" }, context);
            // In autonomous mode the judge always sees the run's original instruction verbatim, not the
            // model's paraphrase; the driver holds one instruction for the whole run.
            const request = this.mode === "autonomous" ? (this.request ?? args.request) : args.request;
            const content: ({ type: "text"; text: string } | Awaited<ReturnType<typeof preview>>)[] = [{ type: "text", text: `User request: ${request}` }];
            const shown = new Set<string>();
            for (const id of args.images) {
              const v = store.version(id);
              if (!v) throw new Error(`unknown image ${id}`);
              const parent = v.parent ? store.version(v.parent) : undefined;
              if (parent && !shown.has(parent.id) && !args.images.includes(parent.id)) {
                shown.add(parent.id);
                content.push({ type: "text", text: `${parent.id} (source image the next one was edited from; for comparison only):` }, await preview(readFileSync(store.assetPath(parent.sha)), 1024));
              }
              const op = v.opId ? store.op(v.opId) : undefined;
              const where = op?.kind === "edit" && op.regions.length ? ` Edited areas (x,y,w,h in pixels of ${v.width}×${v.height}): ${op.regions.map((r) => `${r.x},${r.y},${r.w},${r.h}`).join("; ")}.` : "";
              content.push({ type: "text", text: `${id} (to review).${where}` }, await preview(readFileSync(store.assetPath(v.sha)), 1024));
            }
            const conv = (await api.conversation(childId, context))!;
            const sub = await conv.submit({ type: "input", requestId: `review:${api.taskId}`, content }, context);
            const t0 = Date.now();
            const settled = await sub.wait(context);
            if (settled.status !== "done" || settled.type !== "input") return { output: [{ type: "text", text: `review ${settled.status}` }], isError: true };
            const entry = await api.commit((tx) => tx.entry(AssistantEntry, settled.answer), context);
            const text = textOf(entry?.model?.[0]);
            // Structured verdict + defects (plan §6) for the driver's stop policy; the raw text stays the tool output.
            return { output: [{ type: "text", text }], details: { conversationId: childId, review: parseReview(text), reviewMs: Date.now() - t0 } };
          },
        }),
      ],
    });

    const registry = createRegistry();
    registry.install(defineExtension({ name: "image-core", sections: [section("orchestrator", () => orchestratorPrompt(this.mode, setup.defaults, this.exploreModels), { tag: false })], tools: [generate, edit, heal, adjust, cloneTool, warpTool, inspect, markRegion] }));
    registry.install(review);
    registry.install(defineExtension({ name: "files", sections: [section("files", () => FILES(files.dir), { tag: false })], tools: [...files.tools, importImage, exportImage] }));
    this.storage = await openNodeSqliteStorage(resolve(store.dir, "harness.sqlite"));
    this.judge = judge;
    this.judgeApi = judgeApi;
    this.harness = await Harness.open(this.storage, { models, registry, settings: { toolExecution: "sequential" }, env: () => files.env }, ctx);
    this.root = await this.harness.root(ctx, { agent: { model: { provider: LOCAL_PROVIDER, modelId: orchestrator.id } } });
    // The configured orchestrator applies to an existing conversation too (a store opened with another model or provider).
    await this.root.configure({ model: { provider: LOCAL_PROVIDER, modelId: orchestrator.id }, thinkingLevel: store.state.thinking }, ctx);
    this.harness.resume(); // continue a run the previous process left unfinished
  }

  /** Durably admit a user message; `requestId` makes a retried POST idempotent. Returns the waitable
   * submission, so a driver can await the turn (`submission.wait()`), and the attached regions as stored
   * (a fresh region's label may have been reassigned). */
  async submit(requestId: string, text: string, image: string | null, input: RegionInput[], model: string, references: string[] = []): Promise<{ submission: Submission; regions: Region[] }> {
    if (this.mode === "autonomous") this.request = text;
    const store = this.store;
    references = references.filter((r) => store.version(r));
    // putRegions may reassign a fresh region's label; the message (and the client) must name the regions as stored.
    const regions = store.putRegions(input);
    store.state.activeModel = model;
    store.save();
    const lines = [
      `${this.mode === "autonomous" ? "current image" : "image the user is looking at"}: ${image ?? "none"}`,
      regions.length ? `regions attached: ${regions.map((r) => `${r.label} on ${r.version} (${r.strokes?.length ? "painted mask, bounds " : ""}x=${r.x} y=${r.y} w=${r.w} h=${r.h})${r.note ? ` note: "${r.note}"` : ""}`).join("; ")}` : "regions attached: none",
      references.length ? `references attached: ${references.join(", ")}` : "references attached: none",
      `active model: ${model}`,
      // Prompt text is the studio's: replies read aloud must be speakable.
      ...(store.state.voice?.speak ? ["replies are read aloud: answer in a few short, plain spoken sentences; no markdown, lists or code unless asked"] : []),
    ];
    const content: ({ type: "text"; text: string } | Awaited<ReturnType<typeof preview>>)[] = [{ type: "text", text: `${text}\n\n[context]\n${lines.join("\n")}` }];
    const v = image ? store.version(image) : undefined;
    if (v && v.id !== this.lastImageSent) {
      content.push({ type: "text", text: `${v.id}:` }, await preview(readFileSync(store.assetPath(v.sha)), 768));
      this.lastImageSent = v.id;
    }
    // Close-ups of the attached regions, so the model can see the detail the user is pointing at.
    for (const r of regions) {
      const rv = store.version(r.version);
      if (!rv) continue;
      const pad = Math.round(0.25 * Math.max(r.w, r.h));
      const x = Math.max(0, r.x - pad), y = Math.max(0, r.y - pad);
      const crop = { x, y, w: Math.min(rv.width, r.x + r.w + pad) - x, h: Math.min(rv.height, r.y + r.h + pad) - y };
      content.push(
        { type: "text", text: `${r.label} close-up from ${rv.id}: the ${r.strokes?.length ? "yellow paint" : "yellow outline"} is the region; only pixels inside it can change, the margin around it is context:` },
        await preview(readFileSync(store.assetPath(rv.sha)), 512, crop, r),
      );
    }
    for (const id of references) {
      const rv = store.version(id)!;
      content.push({ type: "text", text: `reference ${id}:` }, await preview(readFileSync(store.assetPath(rv.sha)), 512));
    }
    const submission = await this.root.submit({ type: "input", requestId, content, entry: { kind: "app.user", data: { text, image, regions: regions.map((r) => r.label), references, model } } }, ctx);
    return { submission, regions };
  }

  /** New chat: the model stops seeing earlier messages; images, regions and the transcript stay. */
  async reset() {
    await this.root.reset(undefined, ctx);
    this.lastImageSent = null;
    this.request = null;
    this.store.state.chatStart = new Date().toISOString();
    this.store.save();
  }

  async setThinking(level: ThinkingLevel) {
    this.store.state.thinking = level;
    this.store.save();
    await this.root.configure({ thinkingLevel: level }, ctx);
  }

  async stop() {
    await this.renderer.cancelCurrent();
    await this.root.abort(ctx);
  }

  /** Cumulative LLM token use over the run's conversations, by role: the harness sums every
   * conversation's `pi.usage` ledger (orchestrator turns, judge reviews, mark_region grounding).
   * Totals only grow; the loop diffs it per iteration. The prompt enhancer (GPU 1) reports its
   * own tokens on the op's enhanced record, not here. */
  async usage(): Promise<UsageRoles> {
    const state = await this.harness.usage(ctx);
    const out: UsageRoles = { orchestrator: { input: 0, output: 0 }, judge: { input: 0, output: 0 }, side: { input: 0, output: 0 } };
    for (const [key, u] of Object.entries(state.models) as [string, { input?: number; output?: number }][]) {
      const modelId = key.slice(key.indexOf("/") + 1);
      const role = modelId.endsWith("-judge") ? "judge" : modelId.endsWith("-side") ? "side" : "orchestrator";
      out[role].input += u.input ?? 0;
      out[role].output += u.output ?? 0;
    }
    return out;
  }

  /**
   * Follow the live generation: `onChange` gets the text of the assistant message being generated
   * (null between messages), the newest committed assistant message, and whether a run is going.
   * Returns the stop function.
   */
  async watchLive(onChange: (live: { busy: boolean; text: string | null; last: { id: string; text: string } | null }) => void): Promise<() => Promise<void>> {
    const w = await this.root.watch(ctx);
    type View = typeof w.value;
    const emit = (value: View) => {
      const live = value.docs["pi.live"] as { run?: unknown; generation?: { message?: unknown } } | undefined;
      const msg = live?.generation?.message;
      const entries = value.entries as unknown as { id: number; kind: string; model?: unknown[] }[];
      let last: { id: string; text: string } | null = null;
      for (let i = entries.length - 1; i >= 0; i--)
        if (entries[i]!.kind === "pi.assistant") {
          last = { id: String(entries[i]!.id), text: textOf(entries[i]!.model?.[0]) };
          break;
        }
      onChange({ busy: !!live?.run, text: msg ? textOf(msg) : null, last });
    };
    emit(w.value);
    w.start(async (call) => {
      if (call.kind === "value") emit(call.value);
    });
    return async () => void (await w.stop());
  }

  /** Transcript and live state, flattened for the UI. */
  async view(): Promise<ChatView> {
    const w = await this.root.watch(ctx);
    const value = w.value;
    await w.stop();
    // Pi's view contains a window of transcript entries, including reset and compaction markers. Load the older
    // entries through the inclusive `before` boundary so the UI continues to show the whole conversation.
    const head = value.before !== undefined ? Number(value.before) + 1 : undefined;
    if (head !== undefined) {
      if (head < this.older.below) this.older = { below: 0, entries: [] };
      if (head > this.older.below) {
        let cursor: Parameters<Storage["scanEntries"]>[2];
        do {
          const page = await this.storage.scanEntries(
            { conversationId: value.conversation.id, minEntryId: this.older.below as unknown as EntryId, maxEntryId: (head - 1) as unknown as EntryId, order: "ascending" },
            200,
            cursor,
            ctx,
          );
          this.older.entries.push(...page.items);
          cursor = page.next;
        } while (cursor);
        this.older.below = head;
      }
    }
    const items: ChatItem[] = [];
    const calls = new Map<string, { name: string; args: unknown }>();
    // Reset markers become dividers; compaction markers are skipped.
    for (const e of [...this.older.entries, ...value.entries] as unknown as { id: number; kind: string; data?: unknown; model?: { role: string; content: unknown; stopReason?: string; toolCallId?: string; toolName?: string; isError?: boolean }[] }[]) {
      const m = e.model?.[0];
      if (e.kind === "app.user") {
        const d = e.data as NonNullable<ChatItem["data"]>;
        items.push({ id: String(e.id), role: "user", text: d.text, data: d });
      } else if (e.kind === "pi.user" && m) {
        items.push({ id: String(e.id), role: "user", text: textOf(m) });
      } else if (e.kind === "pi.assistant" && m) {
        const parts = Array.isArray(m.content) ? (m.content as { type: string; text?: string; id?: string; name?: string; arguments?: unknown }[]) : [];
        for (const p of parts) if (p.type === "toolCall" && p.id) calls.set(p.id, { name: p.name!, args: p.arguments });
        const text = textOf(m);
        const thinking = thinkingOf(m);
        if (text || thinking || m.stopReason === "aborted") items.push({ id: String(e.id), role: "assistant", text, thinking, aborted: m.stopReason === "aborted" });
      } else if (e.kind === "pi.reset") {
        items.push({ id: String(e.id), role: "reset", text: "New chat: the assistant no longer sees the messages above." });
      } else if (e.kind === "pi.tool-result" && m) {
        const call = calls.get(m.toolCallId ?? "");
        const text = Array.isArray(m.content) ? (m.content as { type: string; text?: string }[]).filter((c) => c.type === "text").map((c) => c.text).join("\n") : "";
        items.push({ id: String(e.id), role: "tool", text, tool: { name: m.toolName ?? call?.name ?? "?", args: call?.args as Record<string, unknown> | undefined, details: ((e as { details?: unknown }).details ?? (m as { details?: unknown }).details) as NonNullable<ChatItem["tool"]>["details"], isError: m.isError } });
      }
    }
    const live = value.docs["pi.live"] as { run?: unknown; generation?: { message?: unknown }; tools?: ChatView["tools"]; runFailure?: RunFailure } | undefined;
    const msg = live?.generation?.message;
    // Pi records why a run ended without an answer and keeps it until the next run starts; show it in the chat
    // (once, at the end) instead of silently returning to idle. Hidden while a run is going: a kept failure is
    // then history, and a run that continues after it is on its way.
    const runFailure = live?.runFailure;
    if (runFailure && !live?.run) {
      items.push({ id: "runFailure", role: "error", text: runFailureText(runFailure.reason, runFailure.detail), failure: runFailure });
    }
    return { items, busy: !!live?.run, partial: msg ? textOf(msg) : undefined, partialThinking: msg ? thinkingOf(msg) : undefined, tools: live?.tools ?? [], runFailure };
  }

  async close() {
    await this.harness.close(ctx);
  }
}

/** Why a run ended without an answer, in words for the chat (pi's RunFailureReason). */
const RUN_FAILURE_TEXT: Record<string, string> = {
  model_error: "The model's response failed.",
  no_model: "No model is available.",
  aborted: "The run was aborted.",
  reset: "A new chat started before the run could answer.",
  faulted: "The run failed.",
  orphaned: "The run's task could not run.",
  interrupted: "The studio was stopped while the model was answering.",
  restart_limit: "The model kept being cut off and the run gave up.",
  nothing_to_answer: "There was nothing to answer.",
  turn_limit: "The run hit its tool-round limit.",
};

function runFailureText(reason: string, detail?: string): string {
  const base = RUN_FAILURE_TEXT[reason] ?? `The run ended without an answer (${reason}).`;
  return detail ? `${base} ${detail}` : base;
}

/** Parse a grounding answer ({"bbox_2d": [x1, y1, x2, y2]}, 0-1000 grid — Qwen also answers with a list of
 * labelled matches, often fenced) into padded, clamped image pixels (AGENTS.md: model coordinates are
 * approximate). Uses the first match; undefined when the text holds no usable box. */
export function groundBox(text: string, width: number, height: number): Rect | undefined {
  const parse = (s: string) => {
    try {
      return JSON.parse(s) as unknown;
    } catch {
      return undefined;
    }
  };
  const objects: unknown[] = [];
  const arr = text.indexOf("[");
  if (arr >= 0) {
    const parsed = parse(text.slice(arr, text.lastIndexOf("]") + 1));
    // Only a list of objects counts as the list form; a bare {"bbox_2d": [..]} also matches "[" here.
    if (Array.isArray(parsed) && parsed.some((o) => o && typeof o === "object")) objects.push(...parsed);
  }
  if (objects.length === 0) {
    const o = parse(text.slice(text.indexOf("{"), text.lastIndexOf("}") + 1));
    if (o) objects.push(o);
  }
  for (const o of objects) {
    if (!o || typeof o !== "object") continue;
    const b = (o as { bbox_2d?: unknown }).bbox_2d;
    if (!Array.isArray(b) || b.length !== 4 || b.some((n) => typeof n !== "number" || !Number.isFinite(n))) continue;
    const [x1, y1, x2, y2] = b as number[];
    if (x2 <= x1 || y2 <= y1) continue;
    const px = (v: number, size: number) => Math.round((v / 1000) * size);
    const pad = Math.max(4, Math.round(0.02 * Math.max(width, height)));
    const cx = Math.max(0, px(x1, width) - pad), cy = Math.max(0, px(y1, height) - pad);
    return { x: cx, y: cy, w: Math.min(width, px(x2, width) + pad) - cx, h: Math.min(height, px(y2, height) + pad) - cy };
  }
  return undefined;
}

function textOf(m: unknown): string {
  const c = (m as { content?: unknown } | undefined)?.content;
  if (typeof c === "string") return c;
  if (!Array.isArray(c)) return "";
  return (c as { type: string; text?: string }[]).filter((p) => p.type === "text").map((p) => p.text ?? "").join("");
}

function thinkingOf(m: unknown): string {
  const c = (m as { content?: unknown } | undefined)?.content;
  if (!Array.isArray(c)) return "";
  return (c as { type: string; thinking?: string }[]).filter((p) => p.type === "thinking").map((p) => p.thinking ?? "").join("");
}
