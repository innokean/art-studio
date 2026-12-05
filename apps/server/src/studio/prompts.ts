import { readFileSync } from "node:fs";
import sharp from "sharp";
import type { Rect } from "@editor/imaging/pixels.ts";
import type { StudioDefaults } from "../config.ts";
import { PYTHON_PROJECT } from "./files.ts";
import type { Region, StudioStore } from "./store.ts";

/** The agent's interaction mode: who answers its questions and asks for reviews. */
export type StudioMode = "interactive" | "autonomous";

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

/** Interaction policy, appended to the core prompt per mode. */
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

export function orchestratorPrompt(mode: StudioMode, defaults: StudioDefaults, exploreModels = false): string {
  return `${CORE.replace("{EDIT_MP}", String(defaults.editMegapixels))}${INTERACTION[mode].replace(
    "{CANDIDATES}",
    `Make ${plural(defaults.generateCandidates)} per generate and ${plural(defaults.editCandidates)} per edit unless the user asks for more (options, variations, a number).`,
  )}${exploreModels && mode === "autonomous" ? "\n- Model exploration is on: you may try other models from the lists when they plausibly serve the request better; say why." : ""}`;
}

export function filesPrompt(dir: string): string {
  return `Working folder: ${dir}
- bash, read, write and edit_file work there (it is the current directory); file paths outside it are refused. Use it for scripts, SVG, notes and intermediate files.
- Call export_image and import_image as tools, not shell commands. export_image writes an image (vN) there as a PNG; import_image brings a file back as a new image, or composites it over an image (over: vN), e.g. an SVG with text or shapes.
- Each bash call is a fresh shell starting in this folder (cd does not carry over).
- Python: use \`python\` for scripts. Studio supplies the dedicated venv at ${PYTHON_PROJECT}/.venv, already on PATH with numpy, pillow (PIL), opencv (cv2, headless), scipy and scikit-image; no activation is needed. Keep this environment and its locked packages unchanged unless the user asks to modify dependencies. If \`python\` or a supplied package is missing, report incomplete Studio setup (\`npm run setup -- python\`, then restart Studio), rather than switching to system Python.
- Node: require("sharp") works in node scripts run from this folder (it renders SVG too). exiftool is installed. No ImageMagick.
- Fonts for SVG text: DejaVu Sans/Serif/Mono, Liberation Sans/Serif/Mono, Ubuntu, Cantarell, Noto (many scripts). Name one of these in font-family; others fall back.
- Prefer the image tools for image work; use files and scripts for what they cannot do (exact text and graphics, batch work, measurements).`;
}

export type Box = { x: number; y: number; w: number; h: number };
export type PreviewImage = { type: "image"; data: string; mimeType: "image/jpeg" };

/**
 * JPEG preview for the model; `outline` (source pixels) is drawn as a yellow box, or for a painted region as
 * translucent yellow paint, so the model sees exactly what a region covers.
 */
export async function preview(png: Buffer, maxSide: number, crop?: Box, outline?: Box & { strokes?: Region["strokes"] }, grid = false): Promise<PreviewImage> {
  let src = png;
  if (crop) src = await sharp(png).extract({ left: crop.x, top: crop.y, width: crop.w, height: crop.h }).png().toBuffer();
  if (grid) {
    const meta = await sharp(src).metadata();
    const W = meta.width!, H = meta.height!, x0 = crop?.x ?? 0, y0 = crop?.y ?? 0;
    const k = Math.max(W, H) / maxSide;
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
  return { type: "image", data: jpg.toString("base64"), mimeType: "image/jpeg" };
}

/**
 * Shared judge prompt content used by both the agent's `review` tool and `portfolioHost.reviewBatch`,
 * keeping the request, aspect-ratio note, edited-area coordinates, and 1024px previews in sync.
 */
export async function buildJudgeContent(
  store: StudioStore,
  request: string,
  imageIds: string[],
  opts: { includeParents?: boolean; aspectRatioNote?: boolean } = {},
): Promise<({ type: "text"; text: string } | PreviewImage)[]> {
  const content: ({ type: "text"; text: string } | PreviewImage)[] = [{ type: "text", text: `User request: ${request}` }];
  const shown = new Set<string>();
  const aspectNote = opts.aspectRatioNote
    ? ` The image's aspect ratio comes from the render size, not from the direction's wording — a format named in the direction (e.g. "2:3") that the image does not show is not a defect.`
    : "";

  for (const id of imageIds) {
    const v = store.version(id);
    if (!v) throw new Error(`unknown image ${id}`);
    if (opts.includeParents) {
      const parent = v.parent ? store.version(v.parent) : undefined;
      if (parent && !shown.has(parent.id) && !imageIds.includes(parent.id)) {
        shown.add(parent.id);
        content.push(
          { type: "text", text: `${parent.id} (source image the next one was edited from; for comparison only):` },
          await preview(readFileSync(store.assetPath(parent.sha)), 1024),
        );
      }
    }
    const op = v.opId ? store.op(v.opId) : undefined;
    const where =
      op?.kind === "edit" && op.regions.length
        ? ` Edited areas (x,y,w,h in pixels of ${v.width}×${v.height}): ${op.regions.map((r) => `${r.x},${r.y},${r.w},${r.h}`).join("; ")}.`
        : "";
    content.push({ type: "text", text: `${id} (to review).${aspectNote}${where}` }, await preview(readFileSync(store.assetPath(v.sha)), 1024));
  }
  return content;
}

/** Parse a grounding answer ({"bbox_2d": [x1, y1, x2, y2]}, 0-1000 grid) into padded, clamped image pixels. */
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
