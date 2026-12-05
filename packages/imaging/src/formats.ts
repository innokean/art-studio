import sharp from "sharp";

/**
 * Prompt formats of the diffusion families' enhancers, shared by the studio and the backend:
 * which family a recipe belongs to, the Ideogram caption test, image preparation for the
 * enhancers, the Qwen ratio table, and the FLUX.3 element-table records (port of BFL's
 * flux3/bbox.py, tested against the Python output). Pure: no engines, no prompts.
 */

export type PeFamily = "qwen" | "flux3" | "ideogram";

export function peFamily(model: string): PeFamily | null {
  if (model.startsWith("qwen-image-21")) return "qwen";
  if (model === "flux3-klein") return "flux3";
  if (model === "ideogram4") return "ideogram";
  return null;
}

/** An Ideogram JSON caption written directly (by the user or the assistant) needs no magic prompt. */
export function isIdeogramCaption(prompt: string): boolean {
  try {
    const j = JSON.parse(prompt);
    return typeof j === "object" && j !== null && "compositional_deconstruction" in j;
  } catch {
    return false;
  }
}

/** FLUX element-table row ([y_min, x_min, y_max, x_max] on 0-1000). */
export interface BoxRow {
  id: string;
  from?: string;
  bbox?: number[] | null;
  src_bbox?: number[] | null;
  tgt_bbox?: number[] | null;
  desc: string;
}

/** RGB over white, resized to fit `cap` pixels (to a multiple of `multiple` when given), JPEG q92 (pup.policy_reference). */
export async function jpeg(png: Buffer, cap: number, multiple?: number): Promise<Buffer> {
  const m = await sharp(png).metadata();
  let w = m.width!, h = m.height!;
  if (multiple) {
    const floor = (v: number) => Math.max(multiple, Math.floor(v / multiple) * multiple);
    w = Math.max(multiple, Math.round(m.width! / multiple) * multiple);
    h = Math.max(multiple, Math.round(m.height! / multiple) * multiple);
    if (w * h > cap) {
      const beta = Math.sqrt((m.width! * m.height!) / cap);
      w = floor(m.width! / beta);
      h = floor(m.height! / beta);
    }
  } else if (w * h > cap) {
    const s = Math.sqrt(cap / (w * h));
    w = Math.round(w * s);
    h = Math.round(h * s);
  }
  return sharp(png).flatten({ background: "#ffffff" }).resize(w, h, { fit: "fill", kernel: "lanczos3" }).jpeg({ quality: 92 }).toBuffer();
}

/** "[SECTION]" blocks of Ideogram's magic prompt file, keyed in lower case. */
export function iniSections(text: string): Record<string, string> {
  const out: Record<string, string> = {};
  let cur: string | null = null;
  let lines: string[] = [];
  for (const line of text.split("\n")) {
    const s = line.trim();
    if (s.startsWith("[") && s.endsWith("]") && !s.includes(" ")) {
      if (cur) out[cur] = lines.join("\n").trim();
      cur = s.slice(1, -1).toLowerCase();
      lines = [];
    } else lines.push(line);
  }
  if (cur) out[cur] = lines.join("\n").trim();
  return out;
}

export function ratio(w: number, h: number) {
  const gcd = (a: number, b: number): number => (b ? gcd(b, a % b) : a);
  const g = gcd(w, h);
  return `${w / g}:${h / g}`;
}

export function parseJsonObject(s: string): unknown {
  const a = s.indexOf("{"), b = s.lastIndexOf("}");
  if (a < 0 || b <= a) return null;
  try {
    return JSON.parse(s.slice(a, b + 1));
  } catch {
    return null;
  }
}

/** Qwen PE aspect ratio -> output size at ~1 MP (the model card's 2048-scale table, halved). */
const QWEN_SIZES: Record<string, [number, number]> = {
  "1:1": [1024, 1024],
  "4:3": [1200, 896],
  "3:4": [896, 1200],
  "3:2": [1264, 848],
  "2:3": [848, 1264],
  "16:9": [1376, 768],
  "9:16": [768, 1376],
};

export function sizeForRatio(r: string | undefined): { width: number; height: number } | null {
  if (!r) return null;
  const known = QWEN_SIZES[r.trim()];
  if (known) return { width: known[0], height: known[1] };
  const m = /^(\d+(?:\.\d+)?)\s*:\s*(\d+(?:\.\d+)?)$/.exec(r.trim());
  if (!m) return null;
  const a = Number(m[1]) / Number(m[2]);
  if (!(a >= 0.25 && a <= 4)) return null;
  const r16 = (v: number) => Math.round(v / 16) * 16;
  return { width: r16(Math.sqrt(1024 * 1024 * a)), height: r16(Math.sqrt((1024 * 1024) / a)) };
}

// ---- FLUX.3 pup box records (port of flux3/bbox.py) ----

const SCALE = 1000;
const ID = /^[A-Za-z][A-Za-z0-9_]*$/;

export function upsamplingInput(prompt: string, rows: BoxRow[]): string {
  return (
    `ORIGINAL PROMPT:\n${prompt.trim()}\n\n` +
    "LOCKED BOUNDING-BOX ANNOTATIONS ([y_min, x_min, y_max, x_max] on a 0-1000 canvas, with (0, 0) at " +
    "the top-left). This is an authoritative JSON list of dictionaries; preserve every supplied identity, " +
    `provenance value, null, and coordinate exactly:\n${pyJson(rows)}`
  );
}

/** caption, rows: the last '[' from which the rest parses as a JSON list (descs may contain brackets). */
export function splitRows(text: string): [string, unknown[] | null] {
  for (let i = text.length - 1; i >= 0; i--) {
    if (text[i] !== "[") continue;
    try {
      const rows = JSON.parse(text.slice(i));
      if (Array.isArray(rows)) return [text.slice(0, i).trimEnd(), rows];
    } catch {
      /* keep looking */
    }
  }
  return [text.trim(), null];
}

function validBox(box: unknown): number[] | null {
  if (!Array.isArray(box) || box.length !== 4) return null;
  if (box.some((v) => typeof v !== "number" || !Number.isFinite(v))) return null;
  const [y1, x1, y2, x2] = box as number[];
  // max <= 1 means 0-1 coordinates, not the 0-1000 canvas
  if (y1! < 0 || x1! < 0 || y2! <= y1! || x2! <= x1! || y2! > SCALE || x2! > SCALE || Math.max(...(box as number[])) <= 1) return null;
  return [...(box as number[])];
}

type AnyRow = Record<string, unknown>;
const isRow = (r: unknown): r is AnyRow => typeof r === "object" && r !== null && !Array.isArray(r);

function validAdded(row: unknown, caption: string): BoxRow | null {
  if (!isRow(row)) return null;
  const id = row.id, desc = row.desc;
  if (typeof id !== "string" || !ID.test(id) || !caption.includes(`<${id}>`) || typeof desc !== "string" || !desc.trim()) return null;
  const box = validBox(row.bbox);
  if (box) return { id, bbox: box, desc: desc.trim() };
  const origin = row.from, src = row.src_bbox, tgt = row.tgt_bbox;
  const srcBox = src != null ? validBox(src) : null;
  const tgtBox = tgt != null ? validBox(tgt) : null;
  if (
    typeof origin !== "string" ||
    !/^(ref_image_\d+|target)$/.test(origin) ||
    (src != null && !srcBox) ||
    (tgt != null && !tgtBox) ||
    (!srcBox && !tgtBox) ||
    (origin === "target") === (srcBox !== null)
  )
    return null;
  return { id, from: origin, src_bbox: srcBox, tgt_bbox: tgtBox, desc: desc.trim() };
}

function iou(a: number[], b: number[]) {
  const inter = Math.max(0, Math.min(a[2]!, b[2]!) - Math.max(a[0]!, b[0]!)) * Math.max(0, Math.min(a[3]!, b[3]!) - Math.max(a[1]!, b[1]!));
  const union = (a[2]! - a[0]!) * (a[3]! - a[1]!) + (b[2]! - b[0]!) * (b[3]! - b[1]!) - inter;
  return union > 0 ? inter / union : 0;
}

/**
 * The enhancer's answer with the locked boxes re-imposed (bbox.reconcile):
 * 1. a row re-planning a locked box under its own id (IoU >= 0.9) takes the locked id, in rows and <id> citations;
 * 2. locked rows are kept verbatim, adopting the enhancer's desc; its own rows follow if valid.
 */
export function reconcile(text: string, locked: BoxRow[]): string {
  let [caption, parsed] = splitRows(text);
  const rows = parsed ?? [];
  const lockedIds = new Set(locked.map((r) => r.id));
  const rowIds = new Set(rows.filter(isRow).map((r) => r.id));
  const renamed = new Map<string, string>();
  for (const lock of locked) {
    const lockBox = lock.bbox || lock.tgt_bbox || lock.src_bbox;
    if (rowIds.has(lock.id) || !lockBox) continue;
    for (const row of rows) {
      if (!isRow(row) || renamed.has(row.id as string) || lockedIds.has(row.id as string)) continue;
      const box = validBox(row.bbox || row.tgt_bbox || row.src_bbox);
      if (box && iou(box, lockBox) >= 0.9) {
        renamed.set(row.id as string, lock.id);
        break;
      }
    }
  }
  for (const row of rows) if (isRow(row) && renamed.has(row.id as string)) row.id = renamed.get(row.id as string);
  for (const [from, to] of renamed) caption = caption.split(`<${from}>`).join(`<${to}>`);

  const byId = new Map<string, AnyRow>();
  for (const r of rows) if (isRow(r) && typeof r.id === "string") byId.set(r.id, r);
  const out: BoxRow[] = locked.map((lock) => {
    const desc = byId.get(lock.id)?.desc;
    return { ...lock, desc: typeof desc === "string" && desc.trim() ? desc.trim() : lock.desc };
  });
  for (const row of rows) {
    const added = validAdded(row, caption);
    if (added && !out.some((r) => r.id === added.id)) out.push(added);
  }
  return `${caption} ${pyJson(out)}`;
}

/** JSON as Python's json.dumps(ensure_ascii=False) writes it (", " and ": "): the form FLUX.3 prompts were trained on. */
export function pyJson(v: unknown): string {
  if (Array.isArray(v)) return `[${v.map(pyJson).join(", ")}]`;
  if (v && typeof v === "object")
    return `{${Object.entries(v)
      .filter(([, x]) => x !== undefined)
      .map(([k, x]) => `${JSON.stringify(k)}: ${pyJson(x)}`)
      .join(", ")}}`;
  return JSON.stringify(v ?? null);
}
