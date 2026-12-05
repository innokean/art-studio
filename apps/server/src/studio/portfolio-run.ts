/**
 * The portfolio driver (plan 2026-11-04 §3/§6, Phase A): one instruction, a portfolio of
 * `target` final images. Round 1 is the diversity round: `target × variations` distinct prompts
 * (the `brief` turn), one image each, one judge review each, then the `funnel` selects at most
 * `target` keepers; dropped directions are regenerated (`regen`). Improvement of keepers
 * (`improve`) and per-slot freezing details are Phase B — a Phase A run stops best-effort once
 * the funnel has nothing left to start.
 *
 * Batch boundaries (the owner's hard requirement): a round runs as thinking phase (one llama
 * turn) → render batch (driver-executed, one backend job per render, all submitted together) → review batch
 * (driver-executed, judge loaded once) → funnel. Jobs are journalled before admission and
 * reconciled from the store's effects on resume, so a crash anywhere resumes from the latest
 * valid point with no duplicate render and no duplicate review.
 *
 * The orchestrator answers structured turns with a JSON block; the driver validates (§6):
 * expected counts, known slot ids, one decision per candidate. An invalid structured answer is
 * retried once, then the run fails safe — slots keep their prior state and the run stops rather
 * than guess. Host batch failures leave the journal saved and the run resumable ("stopped").
 */
import { existsSync, readFileSync } from "node:fs";
import { join } from "node:path";
import type { ImageOp, ParsedReview } from "@editor/schema";
import {
  PortfolioError,
  addEvidence,
  admitRenderJob,
  admitReviewJob,
  applyFunnel,
  applyHides,
  completeRender,
  completeReview,
  consumeFeedback,
  consumeFeedbackFile,
  currentMajors,
  failRenderJob,
  failReviewJob,
  applyFeedbackFile,
  loadJournal,
  openJournal,
  parseFeedbackFile,
  planImprove,
  promoteOutcomes,
  reconcile,
  rendersRemaining,
  saveJournal,
  slot,
  type EvidenceRecord,
  type Journal,
  type RenderJob,
} from "./portfolio.ts";

/** What the driver needs from a run. The real adapter wraps Studio (Renderer + judge
 * conversation + store); tests use the fake in portfolio-run.test.ts. The batch methods are
 * driver-executed — no orchestrator inference between items (plan §3) — and must be idempotent
 * per job id (a resumed run re-executes jobs a crash left admitted). `ctl.deadlineReached`
 * lets a batch stop between items at the run's deadline (§7): unexecuted jobs stay admitted. */
export interface PortfolioHost {
  submitTurn(requestId: string, text: string, imageVersion?: string | null): Promise<{ wait(): Promise<void> }>;
  view(): Promise<Pick<import("@editor/schema").ChatView, "items" | "busy">>;
  /** Render a batch as backend jobs; every image is imported before the batch returns.
   * A job with `sourceVersion` is an edit of that version (improve, §3); `regions` scope it. */
  renderBatch(jobs: { jobId: string; slotId: string; prompt: string; sourceVersion?: string | null; regions?: import("./portfolio.ts").Region1000[] | null; refIds: string[]; model?: string | null }[], ctl?: { deadlineReached(): boolean; pauseRequested?(): boolean }): Promise<Map<string, { version: string; opId: string; model: string; enhanced?: string | null; error?: string }>>;
  /** Review a batch with the judge pinned; one image per call (position-bias rule). */
  reviewBatch(jobs: { taskId: string; slotId: string; version: string; request: string }[], ctl?: { deadlineReached(): boolean; pauseRequested?(): boolean }): Promise<Map<string, { text: string; parsed: ParsedReview; ms?: number; error?: string }>>;
  /** The store's effects, for reconcile after a crash (plan §5). */
  effects(): Promise<{ ops: ImageOp[]; reviewAnswers: Map<string, { text: string; parsed: ParsedReview; ms?: number }> }>;
  /** Human scores (preference events), oldest first. */
  scores(): { id: string; image: string; score: number }[];
  hiddenIds(): string[];
  swaps(): number;
  usage(): Promise<{ orchestrator: { input: number; output: number }; judge: { input: number; output: number }; side: { input: number; output: number } }>;
  stop(): Promise<void>;
}

export interface PortfolioCaps {
  maxIterations: number;
  maxMinutes: number;
  maxRenders: number;
}

export interface PortfolioOptions {
  instruction: string;
  target: number;
  variations: number;
  caps: PortfolioCaps;
  runId: string;
  /** Directory for portfolio.json; omitted = in-memory only (tests). */
  runDir?: string;
  /** A feedback.json the user dropped into the run folder (§8); consumed exactly once. */
  feedbackFile?: string | null;
  /** For --image runs (§9): every round-one direction renders from this version of the
   * user's source, with the variation shaping the edit instruction. */
  sourceVersion?: string | null;
  /** Reference version ids passed through to every render of every slot (§9). */
  refIds?: string[];
  /** The first SIGINT: pause at the next batch boundary — no new work is admitted, the journal
   * is saved, and the run returns "stopped" so `--resume` picks it up. */
  pauseRequested?: () => boolean;
  log?: (line: string) => void;
}

export interface PortfolioResult {
  status: "done" | "stopped" | "interrupted";
  reason: string;
  rounds: number;
  approved: { slot: string; image: string }[];
  bestInProgress: { slot: string; image: string; majors: number } | null;
  /** The measured phase history (§10 Phase D) from the journal — the report and result.json
   * read it from here; a run stopped on a journal-carrying path always has the full history. */
  records: EvidenceRecord[];
}

// ---- structured answers (§6) ----

export class StructuredError extends Error {}

/** First JSON value in the text: a fenced block or a bare array/object. Trailing prose ignored
 * (a balanced scan — models answer with prose before and after the JSON). */
export function parseJsonBlock(text: string): unknown {
  const fenced = /```(?:json)?\s*\n([\s\S]*?)```/m.exec(text);
  const raw = fenced ? fenced[1]! : text;
  const start = raw.search(/[[{]/);
  if (start < 0) throw new StructuredError("no JSON found");
  // Balanced scan from the first opener, honouring strings and escapes.
  const open = raw[start]!;
  const close = open === "[" ? "]" : "}";
  let depth = 0, inString = false, esc = false;
  for (let i = start; i < raw.length; i++) {
    const c = raw[i]!;
    if (inString) {
      if (esc) esc = false;
      else if (c === "\\") esc = true;
      else if (c === '"') inString = false;
    } else if (c === '"') inString = true;
    else if (c === open) depth += 1;
    else if (c === close && --depth === 0) {
      try {
        return JSON.parse(raw.slice(start, i + 1));
      } catch (e) {
        throw new StructuredError(`invalid JSON: ${(e as Error).message}`);
      }
    }
  }
  throw new StructuredError("unterminated JSON");
}

/** Unescape one layer of JSON string escapes outside a JSON document — flashnext sometimes emits
 * its whole answer escape-encoded (run 20261105-0709 regen:r7 answered the JSON array with every
 * quote and backslash doubled). Anything unrecognized is copied verbatim. */
function unescapeJsonLayer(s: string): string {
  let out = "";
  for (let i = 0; i < s.length; i++) {
    const c = s[i]!;
    if (c === "\\" && i + 1 < s.length) {
      const n = s[++i]!;
      out += n === '"' ? '"' : n === "\\" ? "\\" : n === "n" ? "\n" : n === "t" ? "\t" : n;
    } else out += c;
  }
  return out;
}

/** The `brief` answer: an array of distinct full generation prompts for one chunk of the ask.
 * The driver owns the total (it chunks the brief and counts); the model only fills a chunk, so
 * `expected` is the chunk size — an upper bound on what the model must ever count to (it cannot
 * count to a large ask: runs 20261105-0556/0657 returned 111 and 92 for 96). An overshoot of the
 * chunk is welcome (more diversity; the funnel prunes) — cut beyond twice the chunk to bound noise.
 *
 * Recovery ladder for flashnext's broken answer encoding (run 20261105-0709 regen:r7): the whole
 * array escape-encoded (`\\\"…`), the closing sequence broken (`objects.\""]` — one layer out:
 * `objects.""]`, a stray quote before the final bracket), and the final `]` missing entirely
 * (three regen answers ended with EOS right after `…no mirrors."`). Up to three unescape layers;
 * each is tried as-is, with the trailing quote run repaired, and with the closing bracket
 * appended. The first parse wins, or the last error rethrows. Nothing is invented — a mid-sentence
 * cut yields the model's own words up to the cut. */
function parseBriefCandidates(text: string): unknown {
  let last: unknown;
  let candidate = text;
  for (let layer = 0; layer <= 3; layer++) {
    if (layer > 0) candidate = unescapeJsonLayer(candidate);
    const trimmed = candidate.trimEnd();
    // Unclosed array: the string closed (`…"`) → only `]` is missing; the string is open too → `"]`.
    const closers = [candidate, candidate.replace(/"+\s*]$/, '"]'), `${trimmed}${trimmed.endsWith('"') ? "]" : "\"]"}`];
    for (const t of closers) {
      try {
        return parseJsonBlock(t);
      } catch (e) {
        last = e;
      }
    }
  }
  throw last;
}

export function parseBrief(text: string, expected: number): string[] {
  let v: unknown;
  try {
    v = parseJsonBlock(text);
  } catch (e) {
    // The double-encoded answer of run 20261105-0709 is recoverable deterministically; anything
    // else (e.g. an answer truncated by a mid-array EOS) rethrows — nothing is invented.
    if (!(e instanceof StructuredError)) throw e;
    v = parseBriefCandidates(text);
  }
  if (!Array.isArray(v) || v.some((p) => typeof p !== "string")) throw new StructuredError("brief: expected an array of prompt strings");
  const prompts = (v as string[]).map((p) => p.trim()).filter(Boolean);
  if (!prompts.length) throw new StructuredError(`brief: expected ${expected} prompts, got none`);
  if (prompts.length > 2 * expected) prompts.length = 2 * expected;
  if (new Set(prompts).size !== prompts.length) throw new StructuredError("brief: duplicate prompts");
  return prompts;
}

export interface FunnelAnswer { slotId: string; selection: "selected" | "rejected"; reason?: string }

/** The `funnel` answer: one decision per candidate slot id, nothing else. */
export function parseFunnel(text: string, candidates: string[]): FunnelAnswer[] {
  const v = parseJsonBlock(text);
  if (!Array.isArray(v)) throw new StructuredError("funnel: expected an array of decisions");
  const out: FunnelAnswer[] = [];
  for (const item of v) {
    const d = item as Record<string, unknown>;
    if (typeof d.slotId !== "string" || (d.selection !== "selected" && d.selection !== "rejected")) throw new StructuredError("funnel: each decision needs slotId and selection");
    out.push({ slotId: d.slotId, selection: d.selection, ...(typeof d.reason === "string" && d.reason ? { reason: d.reason } : {}) });
  }
  if (new Set(out.map((d) => d.slotId)).size !== out.length) throw new StructuredError("funnel: a slot was decided twice");
  for (const id of candidates) if (!out.some((d) => d.slotId === id)) throw new StructuredError(`funnel: candidate ${id} has no decision`);
  for (const d of out) if (!candidates.includes(d.slotId)) throw new StructuredError(`funnel: ${d.slotId} is not a candidate`);
  return out;
}

/** The `improve` answer (§3/§10 Phase B): the edit instruction for the one slot the turn saw,
 * with optional scoping regions on the 0–1000 grid (Qwen grounding convention). */
export function parseImprove(text: string, expectedSlotId: string): { slotId: string; plan: { instruction: string; regions?: { x1: number; y1: number; x2: number; y2: number }[] } } {
  const v = parseJsonBlock(text);
  const d = v as Record<string, unknown>;
  if (typeof d.slotId !== "string") throw new StructuredError("improve: expected {\"slotId\", \"instruction\", \"regions\"?}");
  if (d.slotId !== expectedSlotId) throw new StructuredError(`improve: slotId ${d.slotId}, expected ${expectedSlotId}`);
  if (typeof d.instruction !== "string" || !d.instruction.trim()) throw new StructuredError("improve: instruction must be a non-empty string");
  let regions: { x1: number; y1: number; x2: number; y2: number }[] | undefined;
  if (d.regions !== undefined && d.regions !== null) {
    if (!Array.isArray(d.regions)) throw new StructuredError("improve: regions must be an array");
    regions = [];
    for (const r of d.regions) {
      const b = r as Record<string, unknown>;
      const ok = (n: unknown) => typeof n === "number" && Number.isInteger(n) && n >= 0 && n <= 1000;
      if (!ok(b.x1) || !ok(b.y1) || !ok(b.x2) || !ok(b.y2) || (b.x1 as number) >= (b.x2 as number) || (b.y1 as number) >= (b.y2 as number))
        throw new StructuredError("improve: each region needs x1<x2, y1<y2 on the 0-1000 grid");
      regions.push({ x1: b.x1 as number, y1: b.y1 as number, x2: b.x2 as number, y2: b.y2 as number });
    }
  }
  return { slotId: d.slotId, plan: { instruction: d.instruction.trim(), ...(regions?.length ? { regions } : {}) } };
}

/** Structured turns are planning turns: the driver executes renders and reviews itself in other
 * steps, so the orchestrator must only write the decision. The autonomous system prompt says
 * "decide and act" — every structured request repeats the prohibition, because a model that
 * tool-calls here renders outside the journal and burns the budget unaccounted (seen live:
 * a brief turn that generated, edited and reviewed instead of answering). pi-durable exposes no
 * per-request tool gating, so the prompt is the only lever. */
const NO_TOOLS = "This is a planning turn of the run's driver. Do not call any tools — no generate, edit, review, mark_region, inspect, clone, warp, adjust, heal, bash, read, write or edit_file. Images are rendered and reviewed by the driver in other steps. Your entire output for this turn is the written decision asked for below.";

/** Brief prompts per orchestrator turn: large enough to hold a prompt's full variety in context,
 * small enough that the model reliably counts the array (the driver chunks and owns the total). */
const BRIEF_CHUNK = 12;

/** Submit a structured turn; an invalid structured answer is retried once (§6), then fails safe.
 * The answer must be a *new* assistant item: the newest assistant item's (id, text) is
 * snapshotted before the submission and only a different item is parsed. A turn that answers
 * nothing (a stream failure, a run failure) cannot silently promote an older turn's answer —
 * the previous round's funnel array would otherwise validate against the same expected shape
 * ("fail safe" means the turn dies here, not that an old answer is trusted). */
async function structuredTurn<T>(host: PortfolioHost, requestId: string, text: string, parse: (t: string) => T, imageVersion?: string | null, pause?: () => boolean): Promise<T> {
  const latestAssistant = async (): Promise<{ id: string; text: string } | null> => {
    const items = (await host.view()).items;
    for (let i = items.length - 1; i >= 0; i--) {
      const it = items[i] as { id?: string; role?: string; text?: string };
      if (it.role === "assistant") return { id: it.id ?? "", text: it.text ?? "" };
    }
    return null;
  };
  // pi-durable dedupes by requestId: a resubmitted turn whose task already completed replays
  // silently — no new assistant item, so the recorded (unparseable) answer can never be
  // re-validated and a resumed run would fail safe forever (run 20261105-0709 regen:r7). When an
  // attempt yields no fresh answer, the next one runs under a fresh execution id, forcing a real
  // re-run. The tag is unique per process, so every resume gets fresh executions. An interrupted
  // (incomplete) task still resumes on its own id as before.
  let execTag = "";
  for (let attempt = 1; attempt <= 2; attempt++) {
    const before = await latestAssistant();
    await (await host.submitTurn(`${requestId}:${attempt}${execTag}`, text, imageVersion)).wait();
    const after = await latestAssistant();
    const fresh = !!after && (!before || before.id !== after.id || before.text !== after.text);
    const answer = fresh ? after!.text : "";
    try {
      return parse(answer);
    } catch (e) {
      if (!(e instanceof StructuredError)) throw e;
      if (!fresh) execTag = `:x${Date.now().toString(36)}`;
      // A SIGINT pause ends the in-flight turn with a failure; that is not a bad answer — stop
      // cleanly instead of retrying (the journal keeps whatever was journalled).
      if (pause?.()) throw new PauseRequested();
      if (attempt === 2) throw new Error(`${requestId}: orchestrator answer invalid twice — fail-safe error, stopping the run (${e.message})`);
    }
  }
  throw new Error("unreachable");
}

/** The first SIGINT: pause at the next batch boundary, keep the journal, resume later. */
export class PauseRequested extends Error {}

// ---- evidence (§10 Phase D): every phase execution is measured into the journal ----

/** Role token use, as the host reports it. */
type RoleUse = { input: number; output: number };
type PhaseUsage = { orchestrator: RoleUse; judge: RoleUse; side: RoleUse };

interface PhaseMark {
  t0: number;
  swaps0: number;
  use0: PhaseUsage;
}

/** Snapshot before a phase. The counters are exact relative to this point; a restart's reset
 * counters only ever make a *delta* negative, which closePhase clamps to 0. */
async function phaseMark(host: PortfolioHost): Promise<PhaseMark> {
  return { t0: Date.now(), swaps0: host.swaps(), use0: await host.usage() };
}

const uintDelta = (a: number, b: number) => Math.max(0, a - b);
const useDelta = (a: RoleUse, b: RoleUse): RoleUse => ({ input: uintDelta(a.input, b.input), output: uintDelta(a.output, b.output) });

/** Close a phase: measure its deltas and append one evidence record to the journal. */
async function closePhase(host: PortfolioHost, j: Journal, mark: PhaseMark, phase: EvidenceRecord["phase"], round: number, items: number, extra: { reviewMs?: number; reviews?: EvidenceRecord["reviews"] } = {}): Promise<Journal> {
  const use = await host.usage();
  const rec: EvidenceRecord = {
    phase,
    round,
    items,
    ms: Date.now() - mark.t0,
    swaps: uintDelta(host.swaps(), mark.swaps0),
    tokens: { orchestrator: useDelta(use.orchestrator, mark.use0.orchestrator), judge: useDelta(use.judge, mark.use0.judge), side: useDelta(use.side, mark.use0.side) },
    ...extra,
  };
  return addEvidence(j, rec);
}

/** Consecutive failed render jobs of one slot, counting only failures this process observed
 * (older ones belong to a crashed run before — see `processStart`). */
function freshRenderFailures(j: Journal, slotId: string, processStart: number): number {
  const slotJobs = j.jobs.filter((job) => job.kind === "render" && job.slotId === slotId);
  let n = 0;
  for (let i = slotJobs.length - 1; i >= 0 && slotJobs[i]!.state === "failed"; i--) {
    if (((slotJobs[i] as RenderJob).failedAt ?? 0) >= processStart) n++;
  }
  return n;
}

const lastRenderError = (j: Journal, slotId: string): string | undefined => {
  const slotJobs = j.jobs.filter((job) => job.kind === "render" && job.slotId === slotId);
  return slotJobs.at(-1) && slotJobs.at(-1)!.state === "failed" ? (slotJobs.at(-1) as RenderJob).error : undefined;
};

export async function runPortfolio(host: PortfolioHost, opts: PortfolioOptions): Promise<PortfolioResult> {
  const log = opts.log ?? (() => {});
  const journalPath = opts.runDir ? join(opts.runDir, "portfolio.json") : undefined;
  let j: Journal = journalPath && existsSync(journalPath) ? loadJournal(journalPath) : openJournal(opts.target);
  const save = () => journalPath && saveJournal(journalPath, j);
  const deadline = Date.now() + opts.caps.maxMinutes * 60_000;
  const deadlineReached = () => Date.now() >= deadline;
  const records = (): EvidenceRecord[] => j.evidence ?? [];
  // The render fail-safe guards this process against an infinite improve→fail loop. Failures
  // journalled by an earlier process (a crashed run the user chose to resume) must not count:
  // their cause is history — run 20261105-0404 resumed after the sd-server fix stopped on its
  // own two old failures without ever retrying.
  const processStart = Date.now();

  // ---- resume: reattach completed effects before scheduling anything new (plan §5) ----
  j = reconcile(j, await host.effects());
  save();

  try {
    while (true) {
      // A hide in the live UI is a kill (§1.5/§2): every slot whose current image is hidden is
      // mechanically dropped before any scheduling decision — candidates can no longer be
      // funneled in, an approved delivered image leaves the approved count (a replacement is
      // generated under a still-open target). No orchestrator turn is needed.
      const hidden = host.hiddenIds();
      if (hidden.length) {
        const hid = applyHides(j, hidden);
        j = hid.journal;
        if (hid.killed.length) {
          save();
          log(`hide killed: ${hid.killed.join(", ")}`);
        }
      }
      const approved = j.slots.filter((s) => s.work === "approved");
      const active = j.slots.filter((s) => s.selection === "selected" && s.work === "needs-work");
      // Pending human feedback (§1.5) delays the fully-approved stop: a continuation with a
      // review-form submission must run its turn (it may reopen approved slots), §8.
      const freshScores = host.scores().filter((e) => !j.feedback.consumedIds.includes(e.id));
      const filePending = !!opts.feedbackFile && existsSync(opts.feedbackFile!) && !j.feedback.fileConsumed;
      const feedbackPending = freshScores.length > 0 || filePending;
      if (approved.length >= j.target && !feedbackPending) {
        j.phase = "done";
        save();
        return { status: "done", reason: `${approved.length} approved image(s)`, rounds: j.round, approved: approved.map((s) => ({ slot: s.id, image: s.images.at(-1)!.version })), bestInProgress: null, records: records() };
      }
      // ---- hard caps (§7): checked before anything is admitted or consumed; unaddressed
      // feedback stays journalled (watermark not advanced) and is consumed first on resume ----
      if (j.usage.turns >= opts.caps.maxIterations || deadlineReached()) {
        return bestEffort(j, `${j.usage.turns >= opts.caps.maxIterations ? "iteration cap reached" : "time cap reached"}${feedbackPending ? "; human feedback waits unaddressed in the journal" : ""}`);
      }
      // ---- pause (the first SIGINT): stop at the batch boundary, journal intact, resumable ----
      if (opts.pauseRequested?.()) return bestEffort(j, "paused — resume with studio-run --resume");

      // ---- scheduling state (§3): what could run this pass ----
      const openCandidates = j.slots.filter((s) => s.selection === "candidate");
      const renderable = j.slots.filter((s) => {
        if (s.selection === "rejected" || s.work !== "needs-work") return false;
        if (s.edit || !s.images.length) return true;
        // A crash left an admitted render job: re-execute it (same id, same payload).
        return j.jobs.some((job) => job.kind === "render" && job.slotId === s.id && job.state === "admitted");
      });
      const reviewable = j.slots.filter((s) => {
        if (s.selection === "rejected" || s.work !== "needs-work") return false;
        const img = s.images.at(-1);
        if (!img) return false;
        return !img.review || (img.review.state === "pending" && img.review.attempt <= 2) || (img.review.state === "failed" && img.review.attempt < 2);
      });

      // ---- brief / regen: the diversity thinking phase (fairness rule: regen before improve) ----
      if (!openCandidates.length && approved.length + active.length < j.target) {
        const kind = j.slots.length === 0 ? "brief" : "regen";
        const expected = j.slots.length === 0 ? opts.target * opts.variations : j.target - approved.length - active.length;
        const failed = j.slots.filter((s) => s.selection === "rejected").map((s) => `${s.id}: ${s.reason ?? "no reason"}`).join("; ");
        const briefAsk = (n: number) =>
          kind === "brief"
            ? `${NO_TOOLS}\n\nThe request: ${opts.instruction}\n\nDesign principle: generate diversity early, funnel later. Propose ${n} distinctly different full generation prompts for this request — different composition, lighting, style, mood — exploring the request's artistic space. One image will be rendered per prompt. Answer with a JSON array of ${n} prompt strings.`
            : `${NO_TOOLS}\n\nThe request: ${opts.instruction}\n\nThese directions were rejected by the judge: ${failed}. Propose ${n} new, distinctly different generation prompts avoiding those failures. Answer with a JSON array of ${n} prompt strings.`;
        const mark = await phaseMark(host);
        const turnId = `pf:${opts.runId}:${kind}:r${j.round}`;
        // The driver owns the count; the model never counts beyond one chunk (it cannot count to
        // a large ask: runs 20261105-0556/0657 returned 111 and 92 for 96). Each chunk asks for
        // what is still missing and lists what exists, so the totals stay deterministic: at most
        // `expected` prompts, from ceil(expected / BRIEF_CHUNK) + 2 turns.
        const prompts: string[] = [];
        for (let chunk = 0; prompts.length < expected && chunk < Math.ceil(expected / BRIEF_CHUNK) + 2; chunk++) {
          const ask = Math.min(BRIEF_CHUNK, expected - prompts.length);
          const already = prompts.length ? `\n\nAlready proposed (do not repeat these):\n${prompts.map((p) => `- ${p}`).join("\n")}` : "";
          const more = await structuredTurn(host, chunk === 0 ? turnId : `${turnId}:top${chunk}`, `${briefAsk(ask)}${already}`, (t) => parseBrief(t, ask), undefined, opts.pauseRequested);
          prompts.push(...more);
          const deduped = [...new Set(prompts)].slice(0, expected);
          prompts.length = 0;
          prompts.push(...deduped);
          log(`round ${j.round}: ${kind} has ${prompts.length}/${expected} prompt(s) after chunk ${chunk + 1}`);
        }
        for (const p of prompts) {
          j.slots.push({ id: `S${nextSlotId(j)}`, origin: kind === "brief" ? "brief" : "regen", prompt: p, sourceVersion: opts.sourceVersion ?? null, refIds: opts.refIds ?? [], model: null, images: [], selection: "candidate", work: "needs-work", plateau: [] });
        }
        j.phase = kind;
        j.usage.turns += 1;
        j = await closePhase(host, j, mark, kind, j.round, prompts.length);
        save();
        log(`round ${j.round}: ${kind} proposed ${prompts.length} prompt(s)${prompts.length < expected ? ` (${expected - prompts.length} short after the chunk cap)` : ""}`);
        continue;
      }

      // ---- human feedback (plan §1.5/§7/§8): the turn runs before the watermark advances,
      // so a crash mid-turn loses nothing — the retried submission is idempotent by requestId.
      // It stands between the thinking turns and the GPU work (improve/render/review), and
      // after the brief/regen turn so a hard iteration cap (checked at the top of the pass)
      // wins over pending feedback (§7): the feedback stays journalled, unaddressed, and is
      // consumed first when the run is continued. A review-form submission (feedback.json,
      // §8) is validated first — a malformed file fails safe — and its decisions are read by
      // the orchestrator from the turn text; accept/reopen are applied after the turn ran. ----
      if (feedbackPending) {
        let fbFile: import("./portfolio.ts").FeedbackFile | null = null;
        if (filePending) {
          try {
            fbFile = parseFeedbackFile(readFileSync(opts.feedbackFile!, "utf8"));
          } catch (e) {
            if (e instanceof PortfolioError) throw e;
            throw new PortfolioError(`feedback.json could not be read: ${(e as Error).message}`);
          }
        }
        const lines = [
          ...freshScores.map((e) => `The human scored ${e.image} ${e.score}/5.`),
          ...(fbFile
            ? [
                `The human reviewed the delivered portfolio in feedback.json${fbFile.guidance ? ` — guidance: ${fbFile.guidance}` : ""}. Their per-image decisions:`,
                ...fbFile.decisions.map((d) => {
                  const slotId = j.slots.find((s) => s.images.some((i) => i.version === d.image))?.id ?? "?";
                  const bits = [d.score != null ? `scored ${d.score}/5` : null, d.accept ? "accepted as delivered" : null, d.reopen ? "reopened for another pass" : null, d.comment ? `comment: ${d.comment}` : null].filter(Boolean);
                  return `- ${d.image} (${slotId}): ${bits.join("; ") || "no opinion"}`;
                }),
              ]
            : []),
        ];
        const mark = await phaseMark(host);
        // The turn counter disambiguates repeated feedback turns within one round (same dedupe
        // rule as the improve turn's id).
        await (await host.submitTurn(`pf:${opts.runId}:feedback:r${j.round}:t${j.usage.turns}`, `Human guidance (this overrides the judge's findings; where the human says nothing, the judge's findings still stand):\n${lines.join("\n")}`)).wait();
        // Mechanical first, watermarks last (fail safe ordering): applyFeedbackFile can only
        // warn now, but the invariant holds — a failure here must not have already consumed
        // the scores or the file, so the retry re-runs the whole feedback phase.
        let fbApplied: { journal: Journal; warnings: string[] } | null = null;
        if (fbFile) fbApplied = applyFeedbackFile(j, fbFile);
        if (fbApplied) j = fbApplied.journal;
        consumeFeedback(j, freshScores); // watermarks in place, only now that the turn ran
        consumeFeedbackFile(j, filePending);
        for (const w of fbApplied?.warnings ?? []) log(w);
        j.usage.turns += 1;
        j = await closePhase(host, j, mark, "feedback", j.round, freshScores.length + (fbFile?.decisions.length ?? 0));
        save();
        continue; // accept/reopen changed work statuses; recompute the scheduling state
      }

      // ---- improve planning (§10 Phase B): nothing to render or review, but keepers with
      // majors — plan an edit for the oldest active slot; its current image is attached ----
      if (!openCandidates.length && !renderable.length && !reviewable.length && active.length) {
        const s = active[0]!;
        const img = s.images.at(-1)!;
        // Fail safe on an infrastructure fault: two render jobs for this slot in a row both
        // failed (the loop would otherwise plan improve turns forever, each burning budget).
        const failedInARow = freshRenderFailures(j, s.id, processStart);
        if (failedInARow >= 2) return bestEffort(j, `render for ${s.id} failed twice in a row (${lastRenderError(j, s.id) ?? "unknown error"}); stopping fail-safe`);
        const r = img.review;
        const defects = r?.state === "valid" ? r.parsed!.defects.map((d) => `- [${d.severity}] ${d.where}: ${d.problem} (fix: ${d.fix})`).join("\n") : "no valid review of this image";
        const mark = await phaseMark(host);
        const plan = await structuredTurn(
          host,
          // The turn counter disambiguates repeated improve passes for the same slot in one
          // round: requestIds are dedupe keys (pi-durable replays an admitted submission), so
          // a colliding id would silently replay the earlier turn and its answer would be
          // discarded as stale — the fail-safe crash of run 20261105-0404. The counter is
          // journalled, so a resumed run recomputes the same id for the turn still in flight.
          `pf:${opts.runId}:improve:r${j.round}:t${j.usage.turns}:${s.id}`,
          `${NO_TOOLS}\n\nThe request: ${opts.instruction}\n\nDirection of slot ${s.id}: ${s.prompt}\n\nIts current image ${img.version} is attached. The judge's review found:\n${defects}\nverdict: ${r?.parsed?.verdict ?? ""}\n\nPlan one edit of ${img.version} that fixes the defects while keeping what is good. Answer with a JSON object: {"slotId": "${s.id}", "instruction": "<edit instruction>", "regions": [{"x1": …, "y1": …, "x2": …, "y2": …}] on a 0-1000 grid} — regions are optional, only for a strictly local fix.`,
          (t) => parseImprove(t, s.id).plan,
          img.version,
          opts.pauseRequested,
        );
        j = planImprove(j, s.id, plan);
        j.usage.turns += 1;
        j = await closePhase(host, j, mark, "improve", j.round, 1);
        save();
        log(`round ${j.round}: improve planned for ${s.id}`);
        continue;
      }

      // ---- render batch: driver-executed, one lease for the whole batch (plan §3) ----
      if (renderable.length) {
        // §7: a batch that no longer fits the render budget stops cleanly at the latest valid
        // point — the jobs that still fit are admitted and executed this pass, the rest stay
        // planned (their improve plans intact) and are admitted on a later pass. Room 0 is a
        // hard stop.
        const room = rendersRemaining(j, opts.caps.maxRenders);
        if (room < renderable.length) {
          if (room <= 0) return bestEffort(j, "render cap reached");
          log(`render cap: ${room} of ${renderable.length} job(s) fit the remaining budget; rendering those`);
          renderable.length = room;
        }
        const mark = await phaseMark(host);
        const batch: { jobId: string; slotId: string; prompt: string; sourceVersion?: string | null; regions?: { x1: number; y1: number; x2: number; y2: number }[] | null; refIds: string[]; model?: string | null }[] = [];
        for (const s of renderable) {
          // Fail safe on an infrastructure fault here too: a generate slot has no image, so
          // without this it re-admits failed render jobs until the render cap (the loop of
          // run 20261105-0610, sd-server dying on 20 full-size references every pass).
          const failedInARow = freshRenderFailures(j, s.id, processStart);
          if (failedInARow >= 2) return bestEffort(j, `render for ${s.id} failed twice in a row (${lastRenderError(j, s.id) ?? "unknown error"}); stopping fail-safe`);
          const existing = j.jobs.find((job): job is RenderJob => job.kind === "render" && job.slotId === s.id && job.state === "admitted");
          if (existing) {
            batch.push({ jobId: existing.id, slotId: s.id, prompt: existing.edit?.instruction ?? slotPrompt(j, s.id), sourceVersion: existing.edit?.source ?? s.sourceVersion ?? null, regions: existing.edit?.regions ?? null, refIds: s.refIds, model: s.model });
            continue;
          }
          // An improve plan makes this an edit of the slot's current image; the job carries the
          // payload (a resumed batch needs nothing else) and the slot's plan is consumed.
          const edit = s.edit ? { source: s.images.at(-1)!.version, instruction: s.edit.instruction, ...(s.edit.regions ? { regions: s.edit.regions } : {}) } : undefined;
          // Attempt-suffix counts every job the slot ever had, failed ones included: a failed
          // render must never collide with the retry's id (job ids are unique forever).
          const jobId = `render:${opts.runId}:${s.id}:a${j.jobs.filter((job) => job.kind === "render" && job.slotId === s.id).length + 1}`;
          j = admitRenderJob(j, s.id, jobId, edit);
          if (s.edit) slot(j, s.id).edit = undefined;
          batch.push({ jobId, slotId: s.id, prompt: edit?.instruction ?? slotPrompt(j, s.id), sourceVersion: edit?.source ?? s.sourceVersion ?? null, regions: edit?.regions ?? null, refIds: s.refIds, model: s.model });
        }
        save(); // persisted before the GPU call (plan §5)
        j.usage.turns += 1;
        const results = await host.renderBatch(batch, { deadlineReached, pauseRequested: () => !!opts.pauseRequested?.() });
        for (const [jobId, r] of results) {
          j = r.error ? failRenderJob(j, jobId, r.error) : completeRender(j, jobId, { version: r.version, opId: r.opId, model: r.model, enhanced: r.enhanced });
        }
        j.phase = "review";
        j = await closePhase(host, j, mark, "render", j.round, results.size);
        save();
      }

      // ---- review batch: driver-executed, judge pinned for the whole batch ----
      if (reviewable.length) {
        const batch: { taskId: string; slotId: string; version: string; request: string }[] = [];
        for (const s of reviewable) {
          const img = s.images.at(-1)!;
          const attempt = img.review ? (img.review.state === "failed" ? img.review.attempt + 1 : img.review.attempt) : 1;
          const taskId = img.review && img.review.state === "pending" ? img.review.taskId : `rev:${opts.runId}:${s.id}:${img.version}:a${attempt}`;
          if (!img.review || img.review.state === "failed") j = admitReviewJob(j, s.id, img.version, taskId, attempt);
          batch.push({ taskId, slotId: s.id, version: img.version, request: `The user's request (authoritative): ${opts.instruction}\nThis image's direction: ${s.prompt}` });
        }
        if (batch.length) {
          save();
          j.usage.turns += 1;
          const mark = await phaseMark(host);
          const answers = await host.reviewBatch(batch, { deadlineReached, pauseRequested: () => !!opts.pauseRequested?.() });
          for (const [taskId, a] of answers) {
            j = a.error ? failReviewJob(j, taskId, a.error) : completeReview(j, taskId, { text: a.text, parsed: a.parsed, ms: a.ms });
          }
          j = promoteOutcomes(j); // mechanical approve/plateau from the fresh reviews (§2)
          // The reviewed images travel with the record: the report's verdicts and the gallery's
          // review badges come from the evidence history, so they survive a resume. Only the
          // jobs the batch actually executed (or failed) are recorded — jobs a deadline break
          // left behind stay pending for a later batch.
          j = await closePhase(host, j, mark, "review", j.round, answers.size, {
            reviewMs: [...answers.values()].reduce((n, a) => n + (a.ms ?? 0), 0),
            reviews: batch.flatMap((job) => {
              if (!answers.has(job.taskId)) return [];
              const img = j.slots.find((s) => s.id === job.slotId)!.images.find((iv) => iv.version === job.version)!;
              return [{ image: job.version, ms: img.review?.ms, review: img.review?.state === "valid" ? img.review.parsed : undefined }];
            }),
          });
          save();
        }
      }

      // ---- funnel: one creative decision per candidate once every review is in ----
      const candidates = j.slots.filter((s) => s.selection === "candidate");
      // "Decided" = a valid review, or a review that failed twice (unresolved; the funnel sees it
      // as majors unknown). A once-failed review is retried first (§4), never funneled blind.
      const allDecided = candidates.every((s) => {
        const r = s.images.at(-1)?.review;
        return r && (r.state === "valid" || (r.state === "failed" && r.attempt >= 2));
      });
      if (candidates.length && allDecided) {
        // The orchestrator never handles more than the requested image count: above `target`
        // candidates (round 1 holds target × variations), the driver pre-ranks by the judge's
        // major-defect counts and only the best `target` reach the funnel turn; the overflow is
        // rejected mechanically. Stable sort: ties stay in round order.
        const ranked = [...candidates].sort((a, b) => (currentMajors(a) ?? Number.POSITIVE_INFINITY) - (currentMajors(b) ?? Number.POSITIVE_INFINITY));
        const funnelInput = ranked.slice(0, j.target);
        const overflow = ranked.slice(j.target);
        const summary = funnelInput.map((s) => ({ slotId: s.id, majors: currentMajors(s) ?? -1, verdict: s.images.at(-1)!.review!.parsed?.verdict ?? "" }));
        const mark = await phaseMark(host);
        const decisions = await structuredTurn(
          host,
          `pf:${opts.runId}:funnel:r${j.round}`,
          `${NO_TOOLS}\n\nThe request: ${opts.instruction}\n\nRound ${j.round} reviews are in. Keep at most ${j.target} directions to improve; reject the rest (typically most are rubbish). Answer with a JSON array of {"slotId": "S<n>", "selection": "selected"|"rejected", "reason": "..."} covering every slot.\n\n${JSON.stringify(summary)}`,
          (t) => parseFunnel(t, funnelInput.map((s) => s.id)),
          undefined,
          opts.pauseRequested,
        );
        const all = [...decisions, ...overflow.map((s) => ({ slotId: s.id, selection: "rejected" as const, reason: `not in the top ${j.target} by judge score (driver rule)` }))];
        j = applyFunnel(j, all);
        j.round += 1;
        j.usage.turns += 1;
        j = await closePhase(host, j, mark, "funnel", j.round - 1, all.length);
        save();
        log(`round ${j.round - 1}: funnel kept ${decisions.filter((d) => d.selection === "selected").length}${overflow.length ? ` (${overflow.length} below the cut by judge score)` : ""}`);
      } else if (!openCandidates.length && !renderable.length && !reviewable.length && !active.length) {
        return bestEffort(j, "no improvable directions left");
      }
    }
  } catch (e) {
    save();
    if (e instanceof PauseRequested) return bestEffort(j, "paused — resume with studio-run --resume");
    if (e instanceof PortfolioError || (e as Error)?.message?.includes("fail-safe")) throw e;
    // A host batch failure or interruption: the journal is saved; the run resumes from it.
    return { status: "interrupted", reason: (e as Error).message, rounds: j.round, approved: approvedSlots(j), bestInProgress: bestInProgress(j), records: j.evidence ?? [] };
  }
}

function slotPrompt(j: Journal, slotId: string): string {
  return j.slots.find((s) => s.id === slotId)!.prompt;
}

function nextSlotId(j: Journal): number {
  return j.slots.reduce((max, s) => Math.max(max, Number(s.id.slice(1)) || 0), 0) + 1;
}

function approvedSlots(j: Journal) {
  return j.slots.filter((s) => s.work === "approved").map((s) => ({ slot: s.id, image: s.images.at(-1)!.version }));
}

function bestInProgress(j: Journal) {
  let best: { slot: string; image: string; majors: number } | null = null;
  for (const s of j.slots) {
    if (s.selection === "rejected" || s.work === "approved") continue;
    const majors = currentMajors(s);
    if (majors == null) continue;
    if (!best || majors < best.majors) best = { slot: s.id, image: s.images.at(-1)!.version, majors };
  }
  return best;
}

function bestEffort(j: Journal, reason: string): PortfolioResult {
  return { status: "stopped", reason, rounds: j.round, approved: approvedSlots(j), bestInProgress: bestInProgress(j), records: j.evidence ?? [] };
}
