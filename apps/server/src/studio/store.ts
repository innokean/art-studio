import { closeSync, copyFileSync, existsSync, fsyncSync, mkdirSync, openSync, readFileSync, renameSync, writeSync } from "node:fs";
import { createHash, randomUUID } from "node:crypto";
import { resolve } from "node:path";
import type { ImageOp, ModelParams, PreferenceEvent, Region, ThinkingLevel, UpscaleBack, Version, VoiceSettings } from "@editor/schema";

// The wire types live in packages/schema (shared with the web UI and the CLI); re-exported for server modules.
export type { ImageOp, ModelParams, OpStatus, Region, RegionInput, ThinkingLevel, UpscaleBack, Version } from "@editor/schema";

/**
 * Studio state outside the conversation: content-addressed PNG assets plus one JSON document, both published
 * crash-safely (temp file, fsync, rename, fsync dir). Assets are written before the state that references them.
 * The conversation itself lives in pi-durable (harness.sqlite).
 */

export interface StudioState {
  nextVersion: number;
  nextOp: number;
  nextRegion: number;
  activeModel: string;
  thinking: ThinkingLevel;
  /** Absent = "lanczos". */
  upscale?: UpscaleBack;
  modelParams: Record<string, ModelParams>;
  versions: Version[];
  regions: Region[];
  ops: ImageOp[];
  /** Human 1–5 scores of candidate images (the last 500). */
  preferenceEvents: PreferenceEvent[];
  /** When the current chat began (last New chat); the strip shows images from here on by default. */
  chatStart?: string;
  /** Absent = replies are not spoken, default voice, transcripts go to the message box. */
  voice?: VoiceSettings;
}

/** Atomic write: temp file, fsync, rename, fsync the directory (the project's durability rule). */
export function writeAtomic(dir: string, name: string, data: Buffer | string) {
  mkdirSync(dir, { recursive: true });
  const tmp = resolve(dir, `.${name}.${process.pid}.tmp`);
  const fd = openSync(tmp, "w");
  try {
    if (typeof data === "string") writeSync(fd, data);
    else writeSync(fd, data);
    fsyncSync(fd);
  } finally {
    closeSync(fd);
  }
  renameSync(tmp, resolve(dir, name));
  const dfd = openSync(dir, "r");
  fsyncSync(dfd);
  closeSync(dfd);
}

export class StudioStore {
  readonly dir: string;
  readonly assetDir: string;
  state: StudioState;

  constructor(dir: string) {
    this.dir = dir;
    this.assetDir = resolve(dir, "assets");
    mkdirSync(this.assetDir, { recursive: true });
    const file = resolve(dir, "state.json");
    const bak = resolve(dir, "state.json.bak");
    let loaded: Partial<StudioState> = {};
    if (existsSync(file)) {
      try {
        loaded = JSON.parse(readFileSync(file, "utf8")) as Partial<StudioState>;
      } catch (e) {
        if (existsSync(bak)) {
          console.warn(`studio: state.json is corrupt (${(e as Error).message}); falling back to state.json.bak`);
          loaded = JSON.parse(readFileSync(bak, "utf8")) as Partial<StudioState>;
        } else {
          throw e;
        }
      }
    }
    this.state = {
      nextVersion: 1,
      nextOp: 1,
      nextRegion: 1,
      activeModel: "qwen-image-21",
      thinking: "low",
      modelParams: {},
      versions: [],
      regions: [],
      ops: [],
      preferenceEvents: [],
      ...loaded,
    };
    // Ops that were still queued/running when Studio exited are marked "interrupted" until reconciled
    // against model-service's durable tasks or resumed by their owning tool call.
    let changed = false;
    // ESRGAN upscale-back was removed with sd-server's upscale endpoint; a saved choice falls back to the default.
    if ((this.state.upscale as string | undefined) === "esrgan") {
      delete this.state.upscale;
      changed = true;
    }
    for (const op of this.state.ops) {
      if (op.status === "queued" || op.status === "running") {
        op.status = "interrupted";
        op.finishedAt = new Date().toISOString();
        changed = true;
      }
    }
    if (changed) this.save();
  }

  save() {
    const file = resolve(this.dir, "state.json");
    if (existsSync(file)) {
      try {
        copyFileSync(file, resolve(this.dir, "state.json.bak"));
      } catch {
        // best-effort backup before atomic replacement
      }
    }
    writeAtomic(this.dir, "state.json", JSON.stringify(this.state, null, 1));
  }

  assetPath(sha: string) {
    return resolve(this.assetDir, `${sha}.png`);
  }

  putAsset(png: Buffer): string {
    const sha = createHash("sha256").update(png).digest("hex");
    if (!existsSync(this.assetPath(sha))) writeAtomic(this.assetDir, `${sha}.png`, png);
    return sha;
  }

  addVersion(v: Omit<Version, "id" | "createdAt">): Version {
    const version: Version = { ...v, id: `v${this.state.nextVersion++}`, createdAt: new Date().toISOString() };
    this.state.versions.push(version);
    return version;
  }

  version(id: string): Version | undefined {
    return this.state.versions.find((v) => v.id === id);
  }

  /**
   * Upsert regions (sent with a chat message, or created by mark_region). Labels are allocated by the client from
   * `nextRegion`, and a label never changes meaning:
   * - a `fresh` region (drawn in the UI, never stored) whose label the server has meanwhile given to a different
   *   region (mark_region, before the UI saw it) gets the next free label;
   * - any other region with a known label updates that region in place: the user moved, resized or repainted it.
   * Returns the regions as stored, in order, with their final labels; callers must name them by these.
   */
  putRegions(regions: (Region & { fresh?: boolean })[]): Region[] {
    const stored: Region[] = [];
    for (const { fresh, ...r } of regions) {
      const existing = this.state.regions.find((x) => x.label.toLowerCase() === r.label.toLowerCase());
      const same = existing && existing.version === r.version && existing.x === r.x && existing.y === r.y && existing.w === r.w && existing.h === r.h && JSON.stringify(existing.strokes ?? null) === JSON.stringify(r.strokes ?? null);
      const label = existing && fresh && !same ? `R${this.state.nextRegion}` : r.label;
      this.state.regions = this.state.regions.filter((x) => x.label.toLowerCase() !== label.toLowerCase());
      const kept: Region = { ...r, label };
      // The same region updated or re-sent: keep the creating task, so a resumed mark_region still finds it.
      if (existing && label === existing.label && existing.task) kept.task = existing.task;
      this.state.regions.push(kept);
      stored.push(kept);
      const n = Number(label.replace(/^R/, ""));
      if (Number.isFinite(n)) this.state.nextRegion = Math.max(this.state.nextRegion, n + 1);
    }
    return stored;
  }

  region(label: string): Region | undefined {
    return this.state.regions.find((r) => r.label.toLowerCase() === label.toLowerCase());
  }

  addOp(op: Omit<ImageOp, "id" | "idempotencyKey" | "createdAt" | "status" | "candidates">): ImageOp {
    const full: ImageOp = { ...op, id: `op${this.state.nextOp++}`, idempotencyKey: randomUUID(), status: "queued", candidates: [], createdAt: new Date().toISOString() };
    this.state.ops.push(full);
    this.save();
    return full;
  }

  op(id: string): ImageOp | undefined {
    return this.state.ops.find((o) => o.id === id);
  }

  opForTask(taskId: string): ImageOp | undefined {
    return this.state.ops.find((o) => o.taskId === taskId);
  }

  /** A human score (1–5) of a candidate image; the loop consumes unexploited scores as feedback. */
  score(image: string, score: number): PreferenceEvent {
    if (!this.version(image)) throw new Error(`unknown image ${image}`);
    if (!Number.isInteger(score) || score < 1 || score > 5) throw new Error(`score must be 1-5, got ${score}`);
    const event: PreferenceEvent = { id: `p${this.state.preferenceEvents.length + 1}`, image, score, at: new Date().toISOString() };
    this.state.preferenceEvents = [...this.state.preferenceEvents, event].slice(-500);
    this.save();
    return event;
  }
}
