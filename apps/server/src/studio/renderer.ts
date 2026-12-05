import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { BackendError, TERMINAL, type BackendClient, type Catalog, type EnhancePrompts, type SdTaskResult, type TaskView } from "../backend.ts";
import { finalizeCandidate, prepareRender, type PreparedRender, type PrepareOptions, type SampleOverrides } from "./image-pipeline.ts";
import type { ImageOp, StudioStore } from "./store.ts";

/**
 * Sampling overrides sent with a task, on top of the recipe defaults: the user's settings-panel
 * overrides, then the tool's per-call overrides (a sweep), which win for this render only.
 */
export function samplingOverrides(
  user: { sample_steps?: number; sample_method?: string; txt_cfg?: number } | undefined,
  perCall: { sample_steps?: number; txt_cfg?: number } | undefined,
): SampleOverrides {
  const o = user ?? {};
  const ov = perCall ?? {};
  return {
    ...(o.sample_steps || ov.sample_steps ? { sample_steps: ov.sample_steps ?? o.sample_steps } : {}),
    ...(o.sample_method ? { sample_method: o.sample_method } : {}),
    ...(o.txt_cfg !== undefined || ov.txt_cfg !== undefined ? { txt_cfg: ov.txt_cfg ?? o.txt_cfg } : {}),
  };
}

/**
 * Runs generate and edit ops via `ImagePipeline` + `model-service` `/api/tasks`:
 * prepares inputs/enhancements locally, persists the submitted task body before submitting so
 * resume never re-enhances or triggers a 409 idempotency mismatch, supports cancelling even during
 * prompt enhancement, waits across restarts, runs local masked compositing, imports candidates
 * into `StudioStore`, and acks finished tasks on `model-service`.
 */
export class Renderer {
  private readonly store: StudioStore;
  private readonly backend: BackendClient;
  private readonly catalog: Catalog;
  private readonly enhancePrompts: EnhancePrompts;
  private readonly sessionId: string;
  private readonly storeKey: string;
  private readonly inFlight = new Map<string, { controller: AbortController; taskId?: string }>();
  private readonly cancelled = new Set<string>();

  constructor(store: StudioStore, backend: BackendClient, catalog: Catalog, enhancePrompts: EnhancePrompts, sessionId: string) {
    this.store = store;
    this.backend = backend;
    this.catalog = catalog;
    this.enhancePrompts = enhancePrompts;
    this.sessionId = sessionId;
    this.storeKey = createHash("sha256").update(store.dir).digest("hex").slice(0, 12);
  }

  /** Cancel every in-flight op (including ones still being enhanced/prepared); returns one of their ids (or null). */
  async cancelCurrent(): Promise<string | null> {
    const entries = [...this.inFlight.entries()];
    for (const [opId, entry] of entries) {
      this.cancelled.add(opId);
      entry.controller.abort(new Error("cancelled"));
      if (entry.taskId) await this.backend.cancelTask(entry.taskId).catch(() => {});
    }
    return entries[0]?.[0] ?? null;
  }

  private save(op: ImageOp, patch: Partial<ImageOp>) {
    Object.assign(op, patch);
    this.store.save();
  }

  private readVersionBytes(id: string): Buffer {
    const v = this.store.version(id);
    if (!v) throw new Error(`unknown image ${id}`);
    return readFileSync(this.store.assetPath(v.sha));
  }

  private async prepare(op: ImageOp, priority: "interactive" | "batch", opts: PrepareOptions = {}): Promise<PreparedRender> {
    const seed = ((op.seed % 2 ** 32) + 2 ** 32) % 2 ** 32;
    const references = (op.references ?? []).map((id) => ({ id, bytes: this.readVersionBytes(id) }));
    const sampleOverrides = samplingOverrides(this.store.state.modelParams[op.model], op.paramOverrides);
    return prepareRender(
      {
        kind: op.kind === "edit" ? "edit" : "generate",
        recipeId: op.model,
        prompt: op.prompt,
        n: op.n,
        seed,
        idempotencyKey: op.idempotencyKey ?? `${this.storeKey}:${op.id}`,
        label: `${op.id} ${op.kind} ${op.model}`,
        sessionId: this.sessionId,
        priority,
        ...(op.width && op.height ? { width: op.width, height: op.height } : {}),
        ...(op.enhance !== undefined ? { enhance: op.enhance } : {}),
        ...(Object.keys(sampleOverrides).length ? { sampleOverrides } : {}),
        references,
        ...(op.kind === "edit" ? { sourceBytes: this.readVersionBytes(op.source!) } : {}),
        regions: op.regions.map((r) => ({
          x: r.x,
          y: r.y,
          w: r.w,
          h: r.h,
          label: r.label,
          ...(r.note ? { note: r.note } : {}),
          ...(r.strokes?.length ? { strokes: r.strokes } : {}),
        })),
        ...(op.pixels ? { pixels: op.pixels } : {}),
        ...(op.strength !== undefined ? { strength: op.strength } : {}),
        upscaleBack: this.store.state.upscale ?? "lanczos",
      },
      this.catalog,
      this.backend,
      this.enhancePrompts,
      opts,
    );
  }

  /** Wait for a task to end, riding out backend restarts (model-service resumes its tasks). */
  private async settle(taskId: string, op: ImageOp, signal: AbortSignal, onState?: (s: string) => void): Promise<TaskView> {
    let misses = 0;
    for (;;) {
      if (this.cancelled.has(op.id) || signal.aborted) {
        await this.backend.cancelTask(taskId).catch(() => {});
        const latest = await this.backend.task(taskId).catch(() => null);
        if (latest && TERMINAL.has(latest.state)) return latest;
        throw new Error("cancelled");
      }
      try {
        const t = await this.backend.waitTask(taskId, 5000, signal);
        misses = 0;
        if (TERMINAL.has(t.state)) return t;
        onState?.(t.state === "accepted" ? "queued" : `rendering ${op.n} × ${op.model}`);
      } catch (e) {
        if (this.cancelled.has(op.id) || signal.aborted) {
          await this.backend.cancelTask(taskId).catch(() => {});
          throw new Error("cancelled");
        }
        if (e instanceof BackendError && e.status === 404) throw e;
        if (++misses > 120) throw e;
        onState?.("waiting for model-service");
        await new Promise((r) => setTimeout(r, 5000));
      }
    }
  }

  /**
   * Startup reconciliation: model-service tasks survive Studio restarts, so any op left
   * "interrupted" with a known `jobId` whose task already committed on model-service is
   * imported and acked immediately.
   */
  async reconcileInterrupted(): Promise<number> {
    let imported = 0;
    for (const op of this.store.state.ops) {
      if (op.status !== "interrupted" || !op.jobId) continue;
      if (op.kind !== "generate" && op.kind !== "edit") continue;
      try {
        const t = await this.backend.task(op.jobId);
        if (t.state !== "committed") continue;
        const prepared = await this.prepare(op, "interactive", {
          reuseTaskBody: op.submittedTask ?? {
            kind: "sd",
            recipe: op.model,
            prompt: op.plan?.prompt ?? op.enhanced?.prompt ?? op.prompt,
            width: op.plan?.width ?? op.width ?? 1024,
            height: op.plan?.height ?? op.height ?? 1024,
            n: op.n,
            seed: op.seed,
          },
          reuseEnhanced: op.enhanced ?? null,
        });
        await this.import(op, t, prepared);
        imported++;
      } catch {
        // Ignore missing tasks, unreachable backend, or removed recipes during best-effort startup recovery.
      }
    }
    return imported;
  }

  async run(op: ImageOp, onState?: (s: string) => void, priority: "interactive" | "batch" = "interactive", signal?: AbortSignal): Promise<ImageOp> {
    const controller = new AbortController();
    const onExternalAbort = () => {
      this.cancelled.add(op.id);
      controller.abort(signal?.reason ?? new Error("cancelled"));
      const taskId = this.inFlight.get(op.id)?.taskId;
      if (taskId) void this.backend.cancelTask(taskId).catch(() => {});
    };
    signal?.addEventListener("abort", onExternalAbort, { once: true });
    if (signal?.aborted) onExternalAbort();

    const entry: { controller: AbortController; taskId?: string } = { controller, taskId: op.jobId };
    this.inFlight.set(op.id, entry);
    this.save(op, { status: "running", startedAt: new Date().toISOString(), error: undefined });

    try {
      if (this.cancelled.has(op.id) || controller.signal.aborted) throw new Error("cancelled");

      let t: TaskView | undefined;
      if (op.jobId) {
        t = await this.backend.task(op.jobId, controller.signal).catch((e) => (e instanceof BackendError && e.status === 404 ? undefined : Promise.reject(e)));
      }

      // Reuse persisted taskBody when resuming (or when jobId already resolved to a task) so prompt
      // enhancement never reruns and the idempotency payload never changes.
      const reuseTaskBody =
        op.submittedTask ??
        (t
          ? {
              kind: "sd",
              recipe: op.model,
              prompt: op.plan?.prompt ?? op.enhanced?.prompt ?? op.prompt,
              width: op.plan?.width ?? op.width ?? 1024,
              height: op.plan?.height ?? op.height ?? 1024,
              n: op.n,
              seed: op.seed,
            }
          : undefined);

      const prepared = await this.prepare(op, priority, {
        signal: controller.signal,
        reuseTaskBody,
        reuseEnhanced: op.enhanced ?? null,
        onState,
      });

      if (this.cancelled.has(op.id) || controller.signal.aborted) throw new Error("cancelled");

      if (!t) {
        // Persist the exact submitted task body + enhanced prompt BEFORE submit so a crash or
        // timeout before saving `jobId` replays the identical payload on resume.
        if (!op.submittedTask) {
          this.save(op, {
            submittedTask: prepared.taskBody,
            ...(prepared.enhanced ? { enhanced: prepared.enhanced } : {}),
          });
        }
        onState?.("submitting");
        const submitOpts = {
          signal: controller.signal,
          onRetry: (e: BackendError, ms: number) => onState?.(`${e.type ?? "busy"}, retrying in ${Math.ceil(ms / 1000)}s`),
        };
        try {
          t = await this.backend.submitTask(prepared.taskBody, submitOpts);
        } catch (e) {
          // Rare recovery: an unreferenced blob was GC'd between HEAD and submit. Re-upload blobs
          // once while keeping the exact same prompt & taskBody.
          if (e instanceof BackendError && e.status === 400 && /blob not uploaded/i.test(e.message)) {
            await this.prepare(op, priority, {
              signal: controller.signal,
              reuseTaskBody: prepared.taskBody,
              reuseEnhanced: prepared.enhanced,
              forceBlobUpload: true,
              onState,
            });
            t = await this.backend.submitTask(prepared.taskBody, submitOpts);
          } else {
            throw e;
          }
        }
        entry.taskId = t.id;
        this.save(op, { jobId: t.id });
      } else {
        entry.taskId = t.id;
      }

      if (this.cancelled.has(op.id) || controller.signal.aborted) {
        await this.backend.cancelTask(t.id).catch(() => {});
      }
      if (!TERMINAL.has(t.state)) t = await this.settle(t.id, op, controller.signal, onState);
      onState?.("importing");
      await this.import(op, t, prepared);
    } catch (e) {
      this.save(op, {
        status: this.cancelled.has(op.id) || controller.signal.aborted ? "cancelled" : "failed",
        error: String((e as Error).message ?? e),
        finishedAt: new Date().toISOString(),
      });
    } finally {
      signal?.removeEventListener("abort", onExternalAbort);
      this.inFlight.delete(op.id);
      this.cancelled.delete(op.id);
    }
    return op;
  }

  /** Task result → finalized assets, versions, and op record. Idempotent on resume; acks model-service on completion. */
  private async import(op: ImageOp, t: TaskView, prepared: PreparedRender) {
    const store = this.store;
    const res = t.result as SdTaskResult | null | undefined;
    const rawImages = res?.images ?? [];
    const existingByIndex = store.state.versions.filter((v) => v.opId === op.id);
    const candidates: string[] = [];
    const blend: NonNullable<ImageOp["blend"]> = [];

    for (let i = 0; i < rawImages.length; i++) {
      const img = rawImages[i]!;
      const already = existingByIndex[i];
      if (already) {
        candidates.push(already.id);
        continue;
      }
      const rawBytes = await this.backend.getBlob(img.blob);
      const fin = await finalizeCandidate(rawBytes, prepared);
      const sha = store.putAsset(fin.png);
      const raw = op.kind === "edit" ? store.putAsset(rawBytes) : undefined;
      const v = store.addVersion({
        sha,
        width: fin.width,
        height: fin.height,
        name: `${op.id}·${candidates.length + 1}`,
        parent: op.source,
        opId: op.id,
        ...(raw ? { raw } : {}),
      });
      candidates.push(v.id);
      if (fin.blend) blend.push({ version: v.id, ...fin.blend } as NonNullable<ImageOp["blend"]>[number]);
    }

    const first = rawImages[0];
    const error = t.state === "committed" ? undefined : t.error || `task ${t.state}`;
    this.save(op, {
      candidates,
      ...(blend.length ? { blend } : {}),
      ...(prepared.enhanced ? { enhanced: prepared.enhanced } : {}),
      ...(first
        ? {
            plan: prepared.edit
              ? { context: prepared.edit.plan.context, width: prepared.edit.plan.width, height: prepared.edit.plan.height, prompt: prepared.promptSent }
              : { width: prepared.width, height: prepared.height, prompt: prepared.promptSent },
            params: {
              ...prepared.paramsSent,
              seed: op.seed,
              n: op.n,
              width: prepared.width,
              height: prepared.height,
              references: prepared.refsSentIds,
              ...(op.strength !== undefined ? { strength: op.strength } : {}),
            },
            renderMs: rawImages.reduce((n, c) => n + c.renderMs, 0),
          }
        : {}),
      status: t.state === "cancelled" || this.cancelled.has(op.id) ? "cancelled" : candidates.length ? "done" : "failed",
      error,
      finishedAt: new Date().toISOString(),
    });
    if (TERMINAL.has(t.state)) {
      try {
        await this.backend.ackTask?.(t.id);
      } catch {
        // best-effort retention ack; the candidates are already durably stored in StudioStore
      }
    }
  }
}
