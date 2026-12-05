/** In-turn cap on diffusion renders (plan 2026-11-03 §9): a budget of candidate images shared by every
 * generate/edit of a run. CPU tools (heal, adjust, clone, warp) are not counted. When it is exhausted the
 * op fails with an error result that tells the orchestrator to finish, instead of rendering. */
export class RenderBudget {
  private used: number;
  readonly max: number;

  constructor(max: number, used = 0) {
    if (!Number.isFinite(max) || max < 1) throw new Error(`render budget must be >= 1, got ${max}`);
    if (!Number.isFinite(used) || used < 0) throw new Error(`render budget usage must be >= 0, got ${used}`);
    this.used = used;
    this.max = max;
  }

  get spent(): number {
    return this.used;
  }

  /** Try to reserve n candidate slots (the op's n); false when fewer than n remain. */
  take(n: number): boolean {
    if (this.used + n > this.max) return false;
    this.used += n;
    return true;
  }
}
