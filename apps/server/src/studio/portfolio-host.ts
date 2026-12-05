/**
 * The real PortfolioHost: adapts Studio (Renderer + judge + store) to the portfolio driver
 * (portfolio-run.ts, plan 2026-11-04 §3). Batch semantics:
 * - renderBatch submits every op of the batch as a backend job with batch priority at once, so the
 *   backend sees the whole batch: enhancements first, renders grouped by recipe (spec §7).
 * - reviewBatch runs the judge one image at a time (judges_1: multi-image ranking showed
 *   position bias) through direct streamSimple calls on the backend's /v1.
 * Both are idempotent per job id: renders leave receipts (ImageOp.taskId — a resumed batch
 * finds its op instead of rendering twice), and a re-executed review simply re-asks the judge
 * (an answer can only be lost by a crash before the journal saved it, and re-asking is safe).
 * Judge token use from these direct calls is added to agent.usage() (the pi ledger only sees
 * conversation turns).
 */
import { readFileSync } from "node:fs";
import { normalizeContext, type AssistantMessage } from "@earendil-works/pi-ai";
import { BACKGROUND_CONTEXT as ctx } from "@earendil-works/chord/context";
import type { PortfolioHost } from "./portfolio-run.ts";
import type { Studio } from "./app.ts";
import type { RenderBudget } from "./budget.ts";
import type { Region } from "./store.ts";
import { enhanceFor, modelFor, preview } from "./agent.ts";
import { JUDGE_PROMPT, parseReview } from "./review.ts";

type Preview = Awaited<ReturnType<typeof preview>>;

/** Stream one judge answer to completion; returns its text and token use. */
async function judgeOnce(s: Studio, content: ({ type: "text"; text: string } | Preview)[]): Promise<{ text: string; input: number; output: number }> {
  const events = s.agent.judgeApi.streamSimple(
    s.agent.judge,
    normalizeContext({
      systemPrompt: JUDGE_PROMPT,
      messages: [{ role: "user", timestamp: Date.now(), content }],
    }),
    // thinkingLevel medium and the thinking budget match the review conversation path (agent.ts review tool).
    { apiKey: "local", reasoning: "medium" },
  );
  let final: AssistantMessage | undefined;
  let failure: string | undefined;
  for await (const e of events) {
    if (e.type === "done") final = e.message;
    else if (e.type === "error") failure = e.error.errorMessage ?? `judge stream ${e.reason}`;
  }
  if (failure) throw new Error(failure);
  if (!final) throw new Error("judge produced no answer");
  return {
    text: final.content.filter((c) => c.type === "text").map((c) => c.text).join(""),
    input: final.usage?.input ?? 0,
    output: final.usage?.output ?? 0,
  };
}

/** The real host for `runPortfolio`. `budget` is the RenderBudget the run was opened with. */
export function portfolioHost(s: Studio, budget: RenderBudget, first: { image: string | null; references: string[]; model?: string }): PortfolioHost {
  // Direct judge calls bypass the pi ledger; add their tokens to the judge role.
  const judgeUse = { input: 0, output: 0 };

  return {
    async submitTurn(requestId, text, imageVersion) {
      // imageVersion (an improve turn's current image) overrides the run's --image attachment;
      // submit() sends a preview whenever it differs from the last one it sent.
      const { submission } = await s.agent.submit(requestId, text, imageVersion ?? first.image, [], s.resolveModel(first.model), first.references);
      return { wait: async () => { await submission.wait(ctx); } };
    },
    view: () => s.agent.view(),

    async renderBatch(jobs, ctl) {
      const out = new Map<string, { version: string; opId: string; model: string; enhanced?: string | null; error?: string }>();
      const one = async (job: (typeof jobs)[number]) => {
        try {
          const model = modelFor("generate", s.catalog.generate, job.model ?? undefined, s.store.state.activeModel);
          let op = s.store.opForTask(job.jobId);
          if (op?.status !== "done") {
            op ??= await makeOp(job, model);
            if (!budget.take(op.n)) {
              // Same message shape the in-turn cap uses (the CLI counts spent ops by its absence).
              op.status = "failed";
              op.error = `render budget exhausted (${budget.max} candidate images per run)`;
              s.store.save();
            } else {
              await s.renderer.run(op, () => {}, "batch");
            }
          }
          if (op.status === "done" && op.candidates[0]) {
            out.set(job.jobId, { version: op.candidates[0], opId: op.id, model: op.model, enhanced: op.enhanced && !op.enhanced.error ? op.enhanced.prompt : null });
          } else {
            out.set(job.jobId, { version: "", opId: op.id, model: op.model, error: op.error ?? `render ${op.status}` });
          }
        } catch (e) {
          out.set(job.jobId, { version: "", opId: s.store.opForTask(job.jobId)?.id ?? "", model: job.model ?? "", error: String((e as Error).message ?? e) });
        }
      };
      // Ops are created in job order (op ids and budget follow the batch), then rendered together.
      const admitted: (typeof jobs)[number][] = [];
      for (const job of jobs) {
        if (ctl?.deadlineReached() || ctl?.pauseRequested?.()) break; // the job stays admitted; a resumed run re-executes it (§7)
        admitted.push(job);
      }
      await Promise.all(admitted.map(one));
      return out;
    },

    async reviewBatch(jobs, ctl) {
      const out = new Map<string, { text: string; parsed: ReturnType<typeof parseReview>; ms?: number; error?: string }>();
      for (const job of jobs) {
        if (ctl?.deadlineReached() || ctl?.pauseRequested?.()) break; // the review stays pending; a resumed run re-asks (§7)
        const t0 = Date.now();
        try {
          const v = s.store.version(job.version);
          if (!v) throw new Error(`unknown image ${job.version}`);
          // Same context the review tool sends: the request verbatim, the image, and for edits where the changed areas are.
          const op = v.opId ? s.store.op(v.opId) : undefined;
          const where = op?.kind === "edit" && op.regions.length ? ` Edited areas (x,y,w,h in pixels of ${v.width}×${v.height}): ${op.regions.map((r) => `${r.x},${r.y},${r.w},${r.h}`).join("; ")}.` : "";
          const answer = await judgeOnce(s, [
            { type: "text", text: `User request: ${job.request}` },
            { type: "text", text: `${job.version} (to review). The image's aspect ratio comes from the render size, not from the direction's wording — a format named in the direction (e.g. "2:3") that the image does not show is not a defect.${where}` },
            await preview(readFileSync(s.store.assetPath(v.sha)), 1024),
          ]);
          judgeUse.input += answer.input;
          judgeUse.output += answer.output;
          out.set(job.taskId, { text: answer.text, parsed: parseReview(answer.text), ms: Date.now() - t0 });
        } catch (e) {
          out.set(job.taskId, { text: "", parsed: parseReview(""), error: String((e as Error).message ?? e) });
        }
      }
      return out;
    },

    async effects() {
      // Review answers are only ever in the journal (completeReview); a lost answer re-asks
      // the judge under the same task id. So reconcile reattaches ops and nothing else.
      return { ops: s.store.state.ops, reviewAnswers: new Map() };
    },

    scores: () => s.store.state.preferenceEvents.map((p) => ({ id: p.id, image: p.image, score: p.score })),
    hiddenIds: () => s.store.state.versions.filter((v) => v.hidden).map((v) => v.id),
    swaps: () => s.swaps,

    async usage() {
      const u = await s.agent.usage();
      return {
        orchestrator: u.orchestrator,
        judge: { input: u.judge.input + judgeUse.input, output: u.judge.output + judgeUse.output },
        side: u.side,
      };
    },

    stop: () => s.agent.stop(),
  };

  /** Create the op for one render job: a generate, or an edit of the job's source version
   * (improve, §3 — the orchestrator's 0–1000 regions become clamped pixel regions). */
  async function makeOp(job: { jobId: string; prompt: string; sourceVersion?: string | null; regions?: { x1: number; y1: number; x2: number; y2: number }[] | null; refIds: string[] }, model: string) {
    const common = {
      taskId: job.jobId,
      model,
      prompt: job.prompt,
      n: 1,
      seed: s.store.state.modelParams[model]?.seed ?? Math.floor(Math.random() * 2 ** 31),
      references: job.refIds.length ? job.refIds : undefined,
      // Same enhancer default as the tools: model parameter, else on for FLUX.3/Ideogram.
      enhance: enhanceFor(s.catalog, s.store.state.modelParams[model], model),
    };
    if (!job.sourceVersion) return s.store.addOp({ ...common, kind: "generate", regions: [] });
    const source = s.store.version(job.sourceVersion);
    if (!source) throw new Error(`unknown source image ${job.sourceVersion}`);
    // Regions are marked on the 0–1000 grid of a preview (coordinates are approximate); the
    // store allocates the labels (the region-label rule) and the op records them as stored.
    const regions: Region[] = (job.regions ?? []).map((r, i) => {
      const x = Math.max(0, Math.min(source.width - 1, Math.round((r.x1 / 1000) * source.width)));
      const y = Math.max(0, Math.min(source.height - 1, Math.round((r.y1 / 1000) * source.height)));
      const w = Math.max(1, Math.min(source.width, Math.round((r.x2 / 1000) * source.width)) - x);
      const h = Math.max(1, Math.min(source.height, Math.round((r.y2 / 1000) * source.height)) - y);
      return { label: `R${s.store.state.nextRegion + i}`, version: source.id, x, y, w, h };
    });
    const stored = regions.length ? s.store.putRegions(regions) : [];
    s.store.save();
    return s.store.addOp({ ...common, kind: "edit", source: source.id, regions: stored, pixels: Math.round(s.defaults.editMegapixels * 1024 * 1024) });
  }
}
