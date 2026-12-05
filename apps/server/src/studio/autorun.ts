/**
 * The autonomous loop (plan 2026-11-03 §4/§5): submit a turn, harvest what the store and the
 * transcript say happened (not what the text claims), apply the two-condition stop policy with the
 * plateau rule and hard caps, and pick the next turn's input with human feedback first.
 *
 * The loop depends on a narrow host interface so its tests run against a fake agent; the CLI and
 * (later) POST /api/run adapt the real Studio to it.
 */
import { mkdirSync, renameSync, writeFileSync } from "node:fs";
import { resolve } from "node:path";
import type { ChatItem, ChatView, ImageOp, ParsedReview } from "@editor/schema";
import { BACKGROUND_CONTEXT as ctx } from "@earendil-works/chord/context";
import { parseReview } from "./review.ts";
import { RenderBudget } from "./budget.ts";
import type { Studio } from "./app.ts";
import type { UsageRoles } from "./agent.ts";

/** What the loop needs from a run's agent. The real adapter wraps Studio; tests use a fake. */
export interface AutorunHost {
  /** Submit one user message; pi-durable is idempotent by requestId, so a re-submission is a no-op. */
  submitTurn(requestId: string, text: string, image: string | null): Promise<{ wait(): Promise<void> }>;
  /** Abort the current run (the in-turn time cap; already cancels a rendering op). */
  stop(): Promise<void>;
  view(): Promise<Pick<ChatView, "items" | "busy">>;
  /** The store's ops (source of truth for what rendered, and what it cost). */
  ops(): ImageOp[];
  /** Candidate images rendered so far (the render budget's counter). */
  rendersUsed(): number;
  /** Version ids hidden in the UI (a hide is a kill; it takes best-so-far down with it). */
  hiddenIds(): string[];
  /** Human scores (preference events), oldest first. */
  scores(): { id: string; image: string; score: number }[];
  /** Completed engine swaps so far (run telemetry). */
  swaps(): number;
  /** Cumulative LLM token use by role (pi-durable's pi.usage); the loop diffs it per iteration. */
  usage(): Promise<UsageRoles>;
}

export interface AutorunCaps {
  maxIterations: number;
  maxMinutes: number;
  maxRenders: number;
}

export interface AutorunOptions {
  instruction: string;
  caps: AutorunCaps;
  /** Stable run id: request ids are `run:<runId>:iter:<n>`, so a resumed driver re-submits safely. */
  runId: string;
  /** Directory for run.json and iteration-<n>/ records; omitted = no artifacts. */
  runDir?: string;
  /** Aborted by SIGINT/SIGTERM: the current turn is stopped and the run is marked interrupted (resumable). */
  signal?: AbortSignal;
  /** Iterations already recorded (a resumed run): iteration numbering and request ids continue from it. */
  startIteration?: number;
  /** Prior run state (--resume): the loop continues with the run's memory, not from scratch. */
  resume?: {
    currentImage?: string | null;
    best?: { image: string; majors: number } | null;
    majorsHistory?: number[];
    /** Last structured review per image, from the recorded iterations. */
    reviews?: Record<string, ParsedReview>;
  };
  log?: (line: string) => void;
}

export interface RunResult {
  /** "done": the two-condition stop (zero majors + state: done). "stopped": plateau or a cap. */
  status: "done" | "stopped" | "interrupted";
  reason: string;
  iterations: number;
  best: { image: string; majors: number } | null;
  currentImage: string | null;
}

/** The final `state:` line (plan §5): parsed from the last non-empty line; missing or garbled → null
 * (fail-safe: the loop continues, and every miss is logged — common misses mean the prompt needs work). */
export function parseStateLine(text: string): { verdict: "continue" | "done"; image?: string; reason: string } | null {
  const last = text.split("\n").map((l) => l.trim()).filter(Boolean).pop() ?? "";
  const m = /^state:\s*(continue|done)\s+(v\d+)?\s*(.*)$/i.exec(last);
  if (!m) return null;
  return { verdict: m[1]!.toLowerCase() as "continue" | "done", image: m[2]?.toLowerCase(), reason: m[3]!.trim() };
}

export interface StopInput {
  state: ReturnType<typeof parseStateLine>;
  /** Major defects in the last structured review of the state line's image; null = no such review. */
  majors: number | null;
  caps: { iterationsHit: boolean; minutesHit: boolean; rendersHit: boolean };
  /** Major-defect counts of the reviewed iterations so far (the plateau rule reads the last three). */
  majorsHistory: number[];
  feedbackPending: boolean;
}

/** The two-condition stop policy (plan §5) plus plateau and caps. Feedback always continues: the loop
 * owes a response, and the human's word resets the zero-major result. Cap expiry stops regardless. */
export function decideStop(input: StopInput): { stop: boolean; reason: string; done?: boolean } {
  const { state, majors, caps, majorsHistory, feedbackPending } = input;
  if (caps.iterationsHit) return { stop: true, reason: "iteration cap reached" };
  if (caps.minutesHit) return { stop: true, reason: "time cap reached" };
  if (caps.rendersHit) return { stop: true, reason: "render cap reached" };
  if (majorsHistory.length >= 3) {
    const [a, b, c] = majorsHistory.slice(-3);
    // Never improved across two consecutive reviews (flat or rising): the run is orbiting, not converging.
    if (a! <= b! && b! <= c!) return { stop: true, reason: "plateau: major defects have not fallen for two consecutive reviews" };
  }
  if (feedbackPending) return { stop: false, reason: "human feedback: the loop owes a response" };
  if (state?.verdict === "done") {
    if (majors === null) return { stop: false, reason: "state: done but no review of that image yet — continuing for the missing review" };
    if (majors === 0) return { stop: true, reason: `no major defects and state: done${state.reason ? ` (${state.reason})` : ""}`, done: true };
    return { stop: false, reason: `state: done but ${majors} major defect(s) — continuing` };
  }
  return { stop: false, reason: state ? `state: ${state.verdict}` : "no parsable state: line (fail-safe: continue)" };
}

interface IterationRecord {
  n: number;
  requestId: string;
  startedAt: string;
  endedAt: string;
  /** Human feedback submitted through the UI between the last harvest and this turn. */
  feedback?: string;
  ops: { id: string; kind: string; model: string; prompt?: string; status: string; candidates: string[]; renderMs?: number; error?: string }[];
  reviews: { image: string; review: ParsedReview; ms?: number }[];
  /** Per-iteration telemetry (plan §11 Phase 5): render ms, judge s, engine swaps. */
  renderMs?: number;
  judgeMs?: number;
  swaps: number;
  /** LLM token use of this iteration, by role (delta of the harness's cumulative pi.usage). */
  tokens?: UsageRoles;
  majors?: number;
  minors?: number;
  stateLine: ReturnType<typeof parseStateLine>;
  decision: { stop: boolean; reason: string };
}

function writeJsonAtomic(file: string, value: unknown) {
  const tmp = `${file}.tmp-${process.pid}-${Math.random().toString(36).slice(2)}`;
  writeFileSync(tmp, JSON.stringify(value, null, 2) + "\n");
  renameSync(tmp, file);
}

/** The loop. Returns when the run stops (policy, plateau or cap) or is interrupted. */
export async function runAutonomous(host: AutorunHost, opts: AutorunOptions): Promise<RunResult> {
  const log = opts.log ?? (() => {});
  const t0 = Date.now();
  let cursor = -1; // last transcript item id harvested
  let iteration = opts.startIteration ?? 0;
  let currentImage = opts.resume?.currentImage ?? null;
  let best = opts.resume?.best ?? null;
  let pendingFeedback: string | null = null;
  const reviews = new Map<string, ParsedReview>(Object.entries(opts.resume?.reviews ?? {}));
  const majorsHistory: number[] = [...(opts.resume?.majorsHistory ?? [])];
  let lastDecision: ReturnType<typeof decideStop> = { stop: false, reason: "run started" };
  const records: IterationRecord[] = [];

  const writeState = (status: RunResult["status"], reason: string) => {
    if (!opts.runDir) return;
    writeJsonAtomic(resolve(opts.runDir, "run.json"), {
      runId: opts.runId,
      instruction: opts.instruction,
      caps: opts.caps,
      status,
      reason,
      startedAt: new Date(t0).toISOString(),
      iterations: records,
      currentImage,
      best,
    });
  };
  const writeIteration = (r: IterationRecord) => {
    if (!opts.runDir) return;
    mkdirSync(resolve(opts.runDir, `iteration-${r.n}`), { recursive: true });
    writeJsonAtomic(resolve(opts.runDir, `iteration-${r.n}`, "record.json"), r);
  };

  const timeCapMs = opts.caps.maxMinutes * 60_000;
  let knownOps = new Set(host.ops().map((o) => o.id));
  /** Texts the loop itself submitted; user items with these texts are the driver's turns, not human feedback. */
  const sentTexts = new Set<string>([opts.instruction]);
  /** Score events already consumed; at open, everything on record is history (a resumed run). */
  const seenScoreIds = new Set(host.scores().map((s) => s.id));
  /** Cumulative token use at the last harvest; the iteration's own use is the delta. */
  let usageBefore = await host.usage();

  try {
    if (opts.startIteration) {
      // A resumed run: the transcript already holds the earlier turns. Seed the cursor past them
      // so history is not harvested as feedback, and wait out a turn the crashed driver left running.
      const open = await host.view();
      cursor = Math.max(cursor, ...open.items.map((i) => Number(i.id) || 0));
    }
    while (true) {
      // A resumed driver may find the harness still finishing a turn: wait for it instead of
      // submitting again (its request id would dedupe anyway).
      while ((await host.view()).busy) await new Promise((r) => setTimeout(r, 2000));

      // ---- choose the turn input (priority: human feedback > judge majors > nudge > instruction) ----
      iteration++;
      const requestId = `run:${opts.runId}:iter:${iteration}`;
      const startedAt = iso();
      const feedback = pendingFeedback;
      pendingFeedback = null;
      let text: string;
      if (feedback) {
        text = `Human guidance (this overrides the judge's findings; where the human says nothing, the judge's findings still stand):\n${feedback}`;
      } else {
        const lastReview = currentImage ? reviews.get(currentImage) : undefined;
        if (lastReview && lastReview.defects.some((d) => d.severity === "major")) {
          const majors = lastReview.defects.filter((d) => d.severity === "major");
          text = `The judge found ${majors.length} major defect${majors.length > 1 ? "s" : ""} in ${currentImage}:\n${majors.map((d) => `- where: ${d.where}\n  problem: ${d.problem}${d.fix ? `\n  fix: ${d.fix}` : ""}`).join("\n")}\nFix them (mark_region can locate an area; do not act on minor defects), then review the result and answer with the state: line.`;
        } else if (lastReview) {
          text = `The last review of ${currentImage} found no major defects. Decide yourself and either continue with a concrete tool call or finish. End with the state: line.`;
        } else if (iteration > 1) {
          // A later turn that produced neither a review nor a state line (a question, drift): nudge.
          text = "Decide yourself and either continue with a concrete tool call or finish. End with the state: line.";
        } else {
          text = opts.instruction;
        }
      }

      // ---- run the turn under the in-turn time cap ----
      sentTexts.add(text);
      const swapsAtStart = host.swaps();
      const turn = await host.submitTurn(requestId, text, currentImage);
      let timeCapHit = false;
      const remaining = timeCapMs - (Date.now() - t0);
      const timer = remaining > 0 && remaining < 24 * 3600_000
        ? setTimeout(() => {
            timeCapHit = true;
            void host.stop();
          }, remaining)
        : null;
      try {
        await turn.wait();
      } finally {
        if (timer) clearTimeout(timer);
      }
      if (opts.signal?.aborted) {
        writeState("interrupted", "interrupted (signal)");
        return { status: "interrupted", reason: "interrupted (signal)", iterations: iteration, best, currentImage };
      }

      // ---- harvest from the store and the transcript, not from claims ----
      const view = await host.view();
      const newOps = host.ops().filter((o) => !knownOps.has(o.id));
      knownOps = new Set(host.ops().map((o) => o.id));
      const items = view.items.filter((i) => Number(i.id) > cursor);
      cursor = Math.max(cursor, ...view.items.map((i) => Number(i.id) || 0));
      const turnReviews: { image: string; review: ParsedReview; ms?: number }[] = [];
      let lastAssistant: string | null = null;
      const seenFeedback: string[] = [];
      for (const item of items) {
        if (item.role === "assistant" && item.text.trim()) lastAssistant = item.text;
        if (item.role === "user" && item.data?.text && !sentTexts.has(item.data.text)) seenFeedback.push(item.data.text);
        if (item.role === "tool" && item.tool?.name === "review" && item.tool.details?.review) {
          const image = String((item.tool.args?.images as string[] | undefined)?.[0] ?? "");
          if (image) {
            reviews.set(image, item.tool.details.review);
            turnReviews.push({ image, review: item.tool.details.review, ms: item.tool.details.reviewMs });
          }
        }
      }
      // Feedback that arrived while the turn ran is the next iteration's input: UI chat and scores.
      const newScores = host.scores().filter((s) => !seenScoreIds.has(s.id));
      for (const s of newScores) seenScoreIds.add(s.id);
      if (newScores.length) seenFeedback.push(...newScores.map((s) => `The human scored ${s.image} ${s.score}/5.`));
      if (seenFeedback.length) pendingFeedback = seenFeedback.join("\n");
      const stateLine = lastAssistant ? parseStateLine(lastAssistant) : null;
      if (lastAssistant && !stateLine && !pendingFeedback) log(`iter ${iteration}: no parsable state: line (fail-safe: continue)`);
      if (stateLine?.image) currentImage = stateLine.image;
      if (!currentImage) {
        const cands = newOps.flatMap((o) => o.candidates);
        if (cands.length) currentImage = cands[cands.length - 1]!;
      }
      const majors = currentImage ? (reviews.get(currentImage)?.defects.filter((d) => d.severity === "major").length ?? null) : null;
      if (turnReviews.length && majors !== null) majorsHistory.push(majors);

      // Best-so-far: fewest majors among reviewed images; a hide (kill) takes it down.
      for (const [image, r] of reviews) {
        const m = r.defects.filter((d) => d.severity === "major").length;
        if (!best || m < best.majors) best = { image, majors: m };
      }
      if (best && host.hiddenIds().includes(best.image)) {
        best = null;
        for (const [image, r] of reviews) {
          if (host.hiddenIds().includes(image)) continue;
          const m = r.defects.filter((d) => d.severity === "major").length;
          if (!best || m < best.majors) best = { image, majors: m };
        }
      }

      const decision = decideStop({
        state: stateLine,
        majors,
        caps: {
          iterationsHit: iteration >= opts.caps.maxIterations,
          minutesHit: timeCapHit || Date.now() - t0 >= timeCapMs,
          rendersHit: host.rendersUsed() >= opts.caps.maxRenders,
        },
        majorsHistory,
        feedbackPending: !!pendingFeedback,
      });
      lastDecision = decision;
      // Token use of this iteration: the delta of the harness's cumulative ledgers.
      const usageNow = await host.usage();
      const tokens = diffUsage(usageBefore, usageNow);
      usageBefore = usageNow;
      const record: IterationRecord = {
        n: iteration,
        requestId,
        startedAt,
        endedAt: iso(),
        ...(feedback ? { feedback } : {}),
        ops: newOps.map((o) => ({ id: o.id, kind: o.kind, model: o.model, prompt: o.plan?.prompt ?? o.prompt, status: o.status, candidates: o.candidates, ...(o.renderMs ? { renderMs: o.renderMs } : {}), ...(o.error ? { error: o.error } : {}) })),
        reviews: turnReviews,
        renderMs: newOps.reduce((n, o) => n + (o.renderMs ?? 0), 0) || undefined,
        judgeMs: turnReviews.reduce((n, r) => n + (r.ms ?? 0), 0) || undefined,
        swaps: host.swaps() - swapsAtStart,
        ...(anyUse(tokens) ? { tokens } : {}),
        ...(majors !== null ? { majors } : {}),
        ...(currentImage && reviews.get(currentImage) ? { minors: reviews.get(currentImage)!.defects.filter((d) => d.severity === "minor").length } : {}),
        stateLine,
        decision,
      };
      records.push(record);
      writeIteration(record);
      writeState(decision.done ? "done" : "stopped", decision.reason);
      log(
        `iter ${iteration}: ${newOps.length} op(s), ${turnReviews.length} review(s)` +
          (majors !== null ? `, ${majors} major defect(s) on ${currentImage}` : "") +
          ` → ${decision.stop ? "stop" : "continue"} (${decision.reason})`,
      );
      if (decision.stop) {
        return { status: decision.done ? "done" : "stopped", reason: decision.reason, iterations: iteration, best, currentImage };
      }
    }
  } catch (e) {
    const reason = String((e as Error).message ?? e);
    writeState("interrupted", reason);
    return { status: "interrupted", reason, iterations: iteration, best, currentImage };
  }
}

const iso = () => new Date().toISOString();

const zeroUse = (): UsageRoles => ({ orchestrator: { input: 0, output: 0 }, judge: { input: 0, output: 0 }, side: { input: 0, output: 0 } });

/** Per-role token counts of this iteration (cumulative after minus cumulative before). */
function diffUsage(before: UsageRoles, after: UsageRoles): UsageRoles {
  const out = zeroUse();
  for (const role of ["orchestrator", "judge", "side"] as const) {
    out[role].input = Math.max(0, after[role].input - before[role].input);
    out[role].output = Math.max(0, after[role].output - before[role].output);
  }
  return out;
}

const anyUse = (u: UsageRoles) => Object.values(u).some((r) => r.input > 0 || r.output > 0);

/** The real host: adapts Studio to AutorunHost. `budget` is the RenderBudget the run was opened with. */
export function studioHost(s: Studio, budget: RenderBudget, first: { image: string | null; references: string[]; model?: string }): AutorunHost {
  return {
    async submitTurn(requestId, text, image) {
      const { submission } = await s.agent.submit(requestId, text, image ?? first.image, [], s.resolveModel(first.model), first.references);
      return { wait: async () => { await submission.wait(ctx); } };
    },
    stop: () => s.agent.stop(),
    view: () => s.agent.view(),
    ops: () => s.store.state.ops,
    rendersUsed: () => budget.spent,
    hiddenIds: () => s.store.state.versions.filter((v) => v.hidden).map((v) => v.id),
    scores: () => s.store.state.preferenceEvents.map((p) => ({ id: p.id, image: p.image, score: p.score })),
    swaps: () => s.swaps,
    usage: () => s.agent.usage(),
  };
}
