/**
 * The real PortfolioHost: adapts Studio (Renderer + judge + store) to the portfolio driver
 * (portfolio-run.ts). Batch semantics:
 * - renderBatch runs ops with bounded concurrency (keeping memory bounded on large edit batches)
 *   and batch priority on model-service.
 * - reviewBatch runs the judge one image at a time through direct streamSimple calls on its registered provider.
 * Both are idempotent per job id: renders leave receipts (`ImageOp.taskId` — a resumed batch
 * finds its op instead of rendering twice or double-counting budget), and a re-executed review
 * simply re-asks the judge.
 */
import { normalizeContext, type AssistantMessage } from "@earendil-works/pi-ai";
import { BACKGROUND_CONTEXT as ctx } from "@earendil-works/chord/context";
import type { PortfolioHost } from "./portfolio-run.ts";
import type { Studio } from "./app.ts";
import type { RenderBudget } from "./budget.ts";
import { enhanceFor, modelFor, regionsFromGrid, runImageOp, seedFor } from "./ops.ts";
import { buildJudgeContent, type PreviewImage } from "./prompts.ts";
import { JUDGE_PROMPT, parseReview } from "./review.ts";

const MAX_BATCH_CONCURRENCY = 4;

/** Stream one judge answer to completion; returns its text and token use. */
async function judgeOnce(s: Studio, content: ({ type: "text"; text: string } | PreviewImage)[]): Promise<{ text: string; input: number; output: number }> {
  const events = s.agent.judgeApi.streamSimple(
    s.agent.judge,
    normalizeContext({
      systemPrompt: JUDGE_PROMPT,
      messages: [{ role: "user", timestamp: Date.now(), content }],
    }),
    // thinkingLevel medium and the thinking budget match the review conversation path (agent.ts review tool).
    // The models collection resolves the selected provider's API key (local or Azure Foundry).
    { reasoning: "medium" },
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
      const { submission } = await s.agent.submit(requestId, text, imageVersion ?? first.image, [], s.resolveModel(first.model), first.references);
      return { wait: async () => { await submission.wait(ctx); } };
    },
    view: () => s.agent.view(),

    async renderBatch(jobs, ctl) {
      const out = new Map<string, { version: string; opId: string; model: string; enhanced?: string | null; error?: string }>();
      const one = async (job: (typeof jobs)[number]) => {
        try {
          const kind = job.sourceVersion ? "edit" : "generate";
          const model = modelFor(kind, kind === "edit" ? s.catalog.edit : s.catalog.generate, job.model ?? undefined, s.store.state.activeModel);
          const op = await runImageOp(
            { store: s.store, renderer: s.renderer, budget },
            job.jobId,
            () => {
              const common = {
                taskId: job.jobId,
                model,
                prompt: job.prompt,
                n: 1,
                seed: seedFor(s.store, model),
                references: job.refIds.length ? job.refIds : undefined,
                enhance: enhanceFor(s.catalog, s.store.state.modelParams[model], model),
              };
              if (!job.sourceVersion) return { ...common, kind: "generate", regions: [] };
              const source = s.store.version(job.sourceVersion);
              if (!source) throw new Error(`unknown source image ${job.sourceVersion}`);
              const regions = regionsFromGrid(s.store, source, job.regions);
              return { ...common, kind: "edit", source: source.id, regions, pixels: Math.round(s.defaults.editMegapixels * 1024 * 1024) };
            },
            { priority: "batch" },
          );
          if (op.status === "done" && op.candidates[0]) {
            out.set(job.jobId, { version: op.candidates[0], opId: op.id, model: op.model, enhanced: op.enhanced && !op.enhanced.error ? op.enhanced.prompt : null });
          } else {
            out.set(job.jobId, { version: "", opId: op.id, model: op.model, error: op.error ?? `render ${op.status}` });
          }
        } catch (e) {
          out.set(job.jobId, { version: "", opId: s.store.opForTask(job.jobId)?.id ?? "", model: job.model ?? "", error: String((e as Error).message ?? e) });
        }
      };

      const admitted: (typeof jobs)[number][] = [];
      for (const job of jobs) {
        if (ctl?.deadlineReached() || ctl?.pauseRequested?.()) break;
        admitted.push(job);
      }

      // Bounded concurrency keeps decoded edit rasters from piling up in RAM on large batches.
      let nextIdx = 0;
      const workerCount = Math.min(MAX_BATCH_CONCURRENCY, admitted.length);
      await Promise.all(
        Array.from({ length: workerCount }, async () => {
          while (nextIdx < admitted.length) {
            const job = admitted[nextIdx++]!;
            await one(job);
          }
        }),
      );
      return out;
    },

    async reviewBatch(jobs, ctl) {
      const out = new Map<string, { text: string; parsed: ReturnType<typeof parseReview>; ms?: number; error?: string }>();
      for (const job of jobs) {
        if (ctl?.deadlineReached() || ctl?.pauseRequested?.()) break;
        const t0 = Date.now();
        try {
          const content = await buildJudgeContent(s.store, job.request, [job.version], { aspectRatioNote: true });
          const answer = await judgeOnce(s, content);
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
}
