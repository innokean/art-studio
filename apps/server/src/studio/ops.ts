import type { Catalog } from "../backend.ts";
import type { RenderBudget } from "./budget.ts";
import type { Renderer } from "./renderer.ts";
import type { ImageOp, Region, StudioStore, Version } from "./store.ts";

/**
 * Shared image-op creation, model selection, budget enforcement, and grid-region conversion
 * used by both `StudioAgent` tools and `portfolioHost`.
 */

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

export function seedFor(store: StudioStore, model: string, seed?: number): number {
  return seed ?? store.state.modelParams[model]?.seed ?? Math.floor(Math.random() * 2 ** 31);
}

/** Convert 0-1000 normalized boxes into clamped pixel regions persisted in `store`. */
export function regionsFromGrid(
  store: StudioStore,
  source: Version,
  boxes: { x1: number; y1: number; x2: number; y2: number }[] | null | undefined,
): Region[] {
  if (!boxes?.length) return [];
  const regions: Region[] = boxes.map((r, i) => {
    const x = Math.max(0, Math.min(source.width - 1, Math.round((r.x1 / 1000) * source.width)));
    const y = Math.max(0, Math.min(source.height - 1, Math.round((r.y1 / 1000) * source.height)));
    const w = Math.max(1, Math.min(source.width, Math.round((r.x2 / 1000) * source.width)) - x);
    const h = Math.max(1, Math.min(source.height, Math.round((r.y2 / 1000) * source.height)) - y);
    return { label: `R${store.state.nextRegion + i}`, version: source.id, x, y, w, h };
  });
  const stored = store.putRegions(regions);
  store.save();
  return stored;
}

/**
 * Create (or resume) a diffusion op keyed by `taskId`, enforcing `budget` only on initial
 * admission (never double-counting a resumed op), and run it through `renderer`.
 */
export async function runImageOp(
  deps: { store: StudioStore; renderer: Renderer; budget?: RenderBudget | null },
  taskId: string,
  make: () => Omit<ImageOp, "id" | "idempotencyKey" | "createdAt" | "status" | "candidates">,
  opts: {
    onState?: (s: string) => void;
    priority?: "interactive" | "batch";
    exhaustedSuffix?: string;
    signal?: AbortSignal;
  } = {},
): Promise<ImageOp> {
  const { store, renderer, budget } = deps;
  const existing = store.opForTask(taskId);
  if (existing?.status === "done") return existing; // receipt: a resumed call does not render again
  const isNew = !existing;
  const op = existing ?? store.addOp(make());
  // Budget is charged only when first admitting the op; resuming an interrupted op does not double-count it.
  if (isNew && budget && !budget.take(op.n)) {
    op.status = "failed";
    op.error = `render budget exhausted (${budget.max} candidate images per run)${opts.exhaustedSuffix ?? ""}`;
    store.save();
    return op;
  }
  return renderer.run(op, opts.onState, opts.priority ?? "interactive", opts.signal);
}
