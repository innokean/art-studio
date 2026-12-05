/**
 * The portfolio journal (plan 2026-11-04 §2/§5): the durable state of a portfolio run.
 *
 * One journal per run, written with the store's temp + fsync + rename convention. Every GPU job is
 * journalled BEFORE it is admitted (persist-before-admission), so a crash anywhere — mid render
 * batch, mid review batch, before or after a funnel — resumes from the latest valid point: the
 * journal plus a reconcile pass against the store's effects. Completed work is attached to slots
 * by ids (job id, op id, review task id), never inferred from prompt text or order, and no model
 * claim can promote state: only journalled transitions plus store reconciliation.
 *
 * The three orthogonal dimensions of a slot (plan §2):
 * - review validity  (pending | valid | failed)  — mechanical, fail-closed (§4)
 * - selection        (candidate | selected | rejected) — the funnel's decision
 * - work status      (needs-work | approved | plateaued) — approved is frozen: no new jobs
 *      unless the user re-opens the slot. `plateaued` is set by the driver from the slot's
 *      majors history and is dropped at the next funnel.
 *
 * All transitions are pure (clone in, new journal out) so the invariants are testable without
 * I/O and crash tests can replay them. Invariant violations throw PortfolioError.
 */
import { readFileSync } from "node:fs";
import { basename, dirname } from "node:path";
import type { ImageOp, ParsedReview } from "@editor/schema";
import { writeAtomic } from "./store.ts";

export const JOURNAL_VERSION = 1;

export class PortfolioError extends Error {}

/** Review validity (plan §4): a review is valid only if it has a defects section AND a non-empty
 * verdict. Everything else — empty, prose-only, truncated (the verdict line is last, so a
 * truncation kills it), malformed — is `failed` with the raw answer stored. Zero defects counts
 * as zero majors only for a valid review. */
export type ReviewState = "pending" | "valid" | "failed";

export function reviewValidity(text: string, parsed: ParsedReview): { state: "valid" | "failed"; reason?: string } {
  const trimmed = text.trim();
  if (!trimmed) return { state: "failed", reason: "empty answer" };
  if (!/^defects?\s*:/im.test(trimmed)) return { state: "failed", reason: "no defects section" };
  if (!parsed.verdict.trim()) return { state: "failed", reason: "empty or missing verdict line" };
  return { state: "valid" };
}

/** Selection: the funnel's decision (plan §2). The bound is at most `target` slots selected. */
export type Selection = "candidate" | "selected" | "rejected";

/** Work status. `approved` is terminal and frozen: admitRenderJob/admitReviewJob refuse it. */
export type WorkStatus = "needs-work" | "approved" | "plateaued";

export type Phase = "brief" | "render" | "review" | "funnel" | "improve" | "regen" | "feedback" | "done";

/** One measured phase execution (plan §3/§10 Phase D): what the driver ran, how long it took,
 * and its engine/LLM cost. The batching proof is the record set itself — a render batch is one
 * row for N images, one lease — not turn names. Deltas are relative to the phase's start, exact
 * synchronously; usage/swaps counters can reset on a restart, so a negative delta clamps to 0. */
export interface EvidenceRecord {
  phase: Exclude<Phase, "done">;
  round: number;
  /** Render/review items or prompts/decisions the phase handled (0 = a condition-only phase). */
  items: number;
  /** Wall time of the phase. */
  ms: number;
  /** GPU engine swaps during the phase (the batching proof: one per batch, not per image). */
  swaps: number;
  tokens: { orchestrator: { input: number; output: number }; judge: { input: number; output: number }; side: { input: number; output: number } };
  /** Review phase only: total judge answer time and the reviewed images (the report's
   * per-image verdicts come from these, so the gallery's review badges survive a resume). */
  reviewMs?: number;
  reviews?: { image: string; ms?: number; review?: ParsedReview }[];
}

/** Coordinates on the 0–1000 grid the orchestrator reads off previews (Qwen grounding convention). */
export interface Region1000 {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
}

/** An improve edit (plan §2/§3): an instruction for the slot's current image, optionally scoped
 * to regions the orchestrator marked on the 0–1000 grid. Without regions the edit is whole-image. */
export interface EditPlan {
  instruction: string;
  regions?: Region1000[];
}

export interface ReviewRecord {
  /** The review tool's task id — the receipt key (AGENTS.md: receipt by tool task id). */
  taskId: string;
  state: ReviewState;
  parsed?: ParsedReview;
  /** The raw judge answer; stored when failed, for the report and for debugging. */
  raw?: string;
  ms?: number;
  attempt: number;
}

export interface ImageRecord {
  /** The store version id ("v12") this render produced. Unique across the whole journal. */
  version: string;
  renderOpId: string;
  model: string;
  /** The enhancer's output for this render (render preparation, §9), when the model enhances. */
  enhanced?: string | null;
  review?: ReviewRecord;
}

export interface Slot {
  id: string;
  origin: "brief" | "regen";
  /** The orchestrator's full generation prompt for this direction. */
  prompt: string;
  /** For --image runs: every direction starts from the user's source (plan §9). */
  sourceVersion?: string | null;
  refIds: string[];
  model?: string | null;
  /** One entry per render, in render order. The slot's "current image" is the last entry. */
  images: ImageRecord[];
  selection: Selection;
  work: WorkStatus;
  /** Majors of the current version's valid reviews, oldest first (the per-slot plateau rule). */
  plateau: number[];
  reason?: string;
  /** A planned improve edit (plan §3): the slot's next render edits its current image.
   * Consumed (cleared) when the render job is admitted — the job then carries the payload. */
  edit?: EditPlan;
}

interface JobBase {
  id: string;
  slotId: string;
  /** `admitted` = journalled, not yet reconciled as done. `failed` = the GPU call errored. */
  state: "admitted" | "done" | "failed";
}
export interface RenderJob extends JobBase {
  kind: "render";
  version?: string;
  opId?: string;
  /** Edit render (improve, §3): everything the host needs to re-execute the job after a crash. */
  edit?: { source: string; instruction: string; regions?: Region1000[] };
  error?: string;
  /** When the failure was observed. Lets the driver's fail-safe count only this process's failures. */
  failedAt?: number;
}
export interface ReviewJob extends JobBase {
  kind: "review";
  /** The version the review judges. */
  version: string;
  taskId: string;
  error?: string;
}
export type Job = RenderJob | ReviewJob;

export interface Journal {
  version: number;
  phase: Phase;
  round: number;
  target: number;
  slots: Slot[];
  jobs: Job[];
  /** Feedback watermarks: consumed feedback event ids and whether a feedback.json was taken. */
  feedback: { consumedIds: string[]; fileConsumed?: boolean };
  /** Cumulative accounting for the caps (§7): renders reserved at admission (like RenderBudget),
   * turns = every batch or orchestrator turn the driver ran. */
  usage: { renders: number; turns: number };
  /** Phase/evidence history (§10 Phase D), appended per phase execution. Optional so journals
   * from before the instrumentation still load; the driver appends to it on every save. */
  evidence?: EvidenceRecord[];
}

export function openJournal(target: number): Journal {
  if (!Number.isInteger(target) || target < 1) throw new PortfolioError(`target must be an integer >= 1, got ${target}`);
  return { version: JOURNAL_VERSION, phase: "brief", round: 1, target, slots: [], jobs: [], feedback: { consumedIds: [] }, usage: { renders: 0, turns: 0 } };
}

// ---- persistence (the store's convention: temp + fsync + rename, fsync dir) ----

export function saveJournal(path: string, j: Journal): void {
  writeAtomic(dirname(path), basename(path), JSON.stringify(j, null, 2) + "\n");
}

export function loadJournal(path: string): Journal {
  let j: Journal;
  try {
    j = JSON.parse(readFileSync(path, "utf8")) as Journal;
  } catch (e) {
    throw new PortfolioError(`journal ${path} is unreadable: ${(e as Error).message}`);
  }
  if (j.version !== JOURNAL_VERSION) throw new PortfolioError(`journal ${path} has schema version ${j.version}, expected ${JOURNAL_VERSION}`);
  return j;
}

// ---- helpers ----

export function slot(j: Journal, slotId: string): Slot {
  const s = j.slots.find((s) => s.id === slotId);
  if (!s) throw new PortfolioError(`unknown slot ${slotId}`);
  return s;
}

export function currentImage(s: Slot): ImageRecord | undefined {
  return s.images.at(-1);
}

/** Majors of the current image's valid review; null when there is none (not zero!). */
export function currentMajors(s: Slot): number | null {
  const r = currentImage(s)?.review;
  return r?.state === "valid" ? r.parsed!.defects.filter((d) => d.severity === "major").length : null;
}

function clone(j: Journal): Journal {
  return structuredClone(j);
}

function requireVersion(j: Journal): void {
  if (j.version !== JOURNAL_VERSION) throw new PortfolioError(`journal schema version ${j.version}, expected ${JOURNAL_VERSION}`);
}

function uniqueJobId(j: Journal, id: string): void {
  if (j.jobs.some((job) => job.id === id)) throw new PortfolioError(`duplicate job id ${id}`);
}

/** A slot accepts work only in its active states (plan §2: approved is frozen). */
function admitWork(s: Slot, what: string): void {
  if (s.work === "approved") throw new PortfolioError(`${what}: slot ${s.id} is approved (frozen)`);
  if (s.selection === "rejected") throw new PortfolioError(`${what}: slot ${s.id} is rejected`);
}

// ---- render jobs ----

/** Journalled before the GPU call (plan §5). The caller persists the returned journal, then renders.
 * Admission reserves the render (usage.renders += 1, like RenderBudget.take): a render that later
 * fails has still spent its slot — matching the in-turn budget's semantics. Caps are the driver's
 * admission check (§7): it calls rendersRemaining before admitting. An `edit` payload makes the
 * job an edit of that source version (improve, §3); the driver clears the slot's `edit` plan in
 * the same save, so the job alone carries everything a resumed batch needs. */
export function admitRenderJob(j: Journal, slotId: string, jobId: string, edit?: { source: string; instruction: string; regions?: Region1000[] }): Journal {
  const out = clone(j);
  requireVersion(out);
  uniqueJobId(out, jobId);
  const s = slot(out, slotId);
  admitWork(s, "admitRenderJob");
  if (out.jobs.some((job) => job.kind === "render" && job.slotId === slotId && job.state === "admitted"))
    throw new PortfolioError(`slot ${slotId} already has an admitted render job`);
  out.jobs.push({ kind: "render", id: jobId, slotId, state: "admitted", ...(edit ? { edit } : {}) });
  out.usage.renders += 1;
  out.phase = "render";
  return out;
}

/** Attach the render's effects by id. `version` must be globally unique; duplicates throw. */
export function completeRender(j: Journal, jobId: string, effect: { version: string; opId: string; model: string; enhanced?: string | null }): Journal {
  const out = clone(j);
  requireVersion(out);
  const job = out.jobs.find((job) => job.id === jobId);
  if (!job || job.kind !== "render") throw new PortfolioError(`no admitted render job ${jobId}`);
  if (out.slots.some((s) => s.images.some((i) => i.version === effect.version))) throw new PortfolioError(`version ${effect.version} already journalled`);
  const s = slot(out, job.slotId);
  s.images.push({ version: effect.version, renderOpId: effect.opId, model: effect.model, enhanced: effect.enhanced ?? null });
  job.version = effect.version;
  job.opId = effect.opId;
  job.state = "done";
  return out;
}

export function failRenderJob(j: Journal, jobId: string, error: string): Journal {
  const out = clone(j);
  const job = out.jobs.find((job) => job.id === jobId);
  if (!job || job.kind !== "render") throw new PortfolioError(`no admitted render job ${jobId}`);
  job.state = "failed";
  job.error = error;
  job.failedAt = Date.now();
  return out;
}

/** A failed review batch item: the admission already created the pending record; mark it. */
export function failReviewJob(j: Journal, taskId: string, error: string): Journal {
  const out = clone(j);
  const job = out.jobs.find((job) => job.id === `review:${taskId}`);
  if (!job || job.kind !== "review") throw new PortfolioError(`no admitted review job ${taskId}`);
  const s = slot(out, job.slotId);
  const image = s.images.find((i) => i.version === job.version);
  if (image?.review) image.review.state = "failed";
  job.state = "failed";
  job.error = error;
  return out;
}

// ---- review jobs ----

/** One review admission per attempt (plan §4: bounded retry). The taskId is the receipt key. */
export function admitReviewJob(j: Journal, slotId: string, version: string, taskId: string, attempt = 1): Journal {
  const out = clone(j);
  requireVersion(out);
  uniqueJobId(out, `review:${taskId}`);
  const s = slot(out, slotId);
  admitWork(s, "admitReviewJob");
  const image = s.images.find((i) => i.version === version);
  if (!image) throw new PortfolioError(`slot ${slotId} has no image ${version}`);
  if (image.review && attempt <= image.review.attempt) throw new PortfolioError(`image ${version} already has review attempt ${image.review.attempt}`);
  image.review = { taskId, state: "pending", attempt };
  out.jobs.push({ kind: "review", id: `review:${taskId}`, slotId, version, taskId, state: "admitted" });
  out.phase = "review";
  return out;
}

/** Fail-closed completion (plan §4): validity comes from reviewValidity; a failed review never
 * changes majors and never approves anything. */
export function completeReview(j: Journal, taskId: string, answer: { text: string; parsed: ParsedReview; ms?: number }): Journal {
  const out = clone(j);
  requireVersion(out);
  const job = out.jobs.find((job) => job.id === `review:${taskId}`);
  if (!job || job.kind !== "review") throw new PortfolioError(`no admitted review job ${taskId}`);
  const s = slot(out, job.slotId);
  const image = s.images.find((i) => i.version === job.version);
  if (!image) throw new PortfolioError(`slot ${job.slotId} has no image ${job.version}`);
  const validity = reviewValidity(answer.text, answer.parsed);
  image.review = { taskId, state: validity.state, ms: answer.ms, attempt: image.review?.attempt ?? 1, ...(validity.state === "valid" ? { parsed: answer.parsed } : { raw: answer.text }) };
  if (validity.state === "valid") s.plateau.push(image.review.parsed!.defects.filter((d) => d.severity === "major").length);
  job.state = "done";
  return out;
}

// ---- funnel ----

export interface FunnelDecision { slotId: string; selection: "selected" | "rejected"; reason?: string }

/** The funnel (plan §2/§6): one decision per candidate slot, at most `target` selected in total.
 * A selected slot whose current image has a valid zero-major review becomes `approved` (frozen).
 * A rejected slot can never be approved — selection gates approval. Unknown ids, duplicates,
 * and undecided candidates throw (the driver retries the turn once, then fails safe). */
export function applyFunnel(j: Journal, decisions: FunnelDecision[]): Journal {
  const out = clone(j);
  requireVersion(out);
  const candidates = out.slots.filter((s) => s.selection === "candidate");
  const byId = new Map(decisions.map((d) => [d.slotId, d]));
  for (const d of decisions) {
    const s = out.slots.find((s) => s.id === d.slotId);
    if (!s) throw new PortfolioError(`funnel: unknown slot ${d.slotId}`);
    if (s.selection !== "candidate") throw new PortfolioError(`funnel: slot ${d.slotId} is not a candidate (${s.selection})`);
  }
  if (new Set(decisions.map((d) => d.slotId)).size !== decisions.length) throw new PortfolioError("funnel: a slot was decided twice");
  for (const s of candidates) if (!byId.has(s.id)) throw new PortfolioError(`funnel: candidate ${s.id} has no decision`);
  const selected = out.slots.filter((s) => s.selection === "selected").length;
  // The model cannot count against a large target (run 20261105-0709: it "kept" 79 of 104 for a
  // target of 24 and the throw only poisoned the resume). Clamp instead: keep the room's best by
  // the judge's majors (fewest first, then the answer's order) and reject the overflow.
  const room = out.target - selected;
  const picks = decisions.filter((d) => d.selection === "selected");
  if (picks.length > room) {
    const majors = (id: string) => currentMajors(out.slots.find((s) => s.id === id)!) ?? Number.POSITIVE_INFINITY;
    const kept = [...picks].sort((a, b) => majors(a.slotId) - majors(b.slotId)).slice(0, Math.max(0, room));
    const keep = new Set(kept.map((d) => d.slotId));
    for (const d of decisions) {
      if (d.selection === "selected" && !keep.has(d.slotId)) {
        d.selection = "rejected";
        d.reason = `over target: the funnel proposed ${picks.length} for a target of ${out.target}`;
      }
    }
  }
  for (const d of decisions) {
    const s = slot(out, d.slotId);
    s.selection = d.selection;
    s.reason = d.reason;
    if (d.selection === "selected") applyOutcome(s);
  }
  out.phase = "funnel";
  return out;
}

/** Mechanical per-slot outcome of a valid review (plan §2): zero majors approves the slot
 * (frozen; the caller gates this on selection); majors that stopped falling plateau it —
 * dropped at once (selection → rejected with the plateau as the reason), which frees its
 * place in the `selected ≤ target` bound and feeds the reason to the next regen turn. */
function applyOutcome(s: Slot): void {
  const majors = currentMajors(s);
  if (majors == null) return;
  if (majors === 0) {
    s.work = "approved";
    return;
  }
  const hist = s.plateau;
  if (hist.length >= 2 && hist[hist.length - 1]! >= hist[hist.length - 2]!) {
    s.work = "plateaued";
    s.selection = "rejected";
    s.reason = `plateaued: majors stopped falling (${hist.join(", ")})`;
  }
}

// ---- hides: a hide in the live UI is a kill (plan §1.5/§2, like autorun) ----

/** Mechanical driver transition: every slot whose *current* image is hidden in the UI is
 * removed from the portfolio — selection → rejected (a hide is a kill; it takes best-so-far
 * and any planned improve down with it), an approved one drops out of the approved count so a
 * replacement is generated under a still-open target. Older images (alternatives) hidden have
 * no effect; unhiding does not resurrect — the killed direction stays rejected and the user
 * steers further through the usual feedback paths. Idempotent: killed slots are rejected, so
 * a second pass over the same version ids matches nothing. */
export function applyHides(j: Journal, hiddenVersions: string[]): { journal: Journal; killed: string[] } {
  const out = clone(j);
  const hidden = new Set(hiddenVersions);
  const killed: string[] = [];
  for (const s of out.slots) {
    const img = s.images.at(-1);
    if (!img || !hidden.has(img.version) || s.selection === "rejected") continue;
    s.selection = "rejected";
    s.edit = undefined;
    s.reason = s.work === "approved" ? "hidden in the UI (a hide is a kill; the user took the delivered image down)" : "hidden in the UI (a hide is a kill)";
    if (s.work === "approved") s.work = "needs-work";
    killed.push(s.id);
  }
  return { journal: out, killed };
}

// ---- evidence (plan §10 Phase D): the measured phase history ----

/** Append one measured phase to the journal. The driver records every phase execution, so a
 * resumed run continues the same history (cumulative across the journal, like the caps). */
export function addEvidence(j: Journal, rec: EvidenceRecord): Journal {
  const out = clone(j);
  (out.evidence ??= []).push(rec);
  return out;
}

// ---- improve (plan §3/§10 Phase B) ----

/** Record an improve plan: the slot's next render is an edit of its current image. Only a
 * selected, needs-work keeper can be improved; the plan is journalled so a crash between the
 * improve turn and the render batch resumes with the plan intact. */
export function planImprove(j: Journal, slotId: string, plan: EditPlan): Journal {
  const out = clone(j);
  requireVersion(out);
  const s = slot(out, slotId);
  if (s.selection !== "selected") throw new PortfolioError(`planImprove: slot ${slotId} is ${s.selection}, not selected`);
  admitWork(s, "planImprove");
  if (!s.images.length) throw new PortfolioError(`planImprove: slot ${slotId} has no image to improve`);
  s.edit = plan;
  out.phase = "improve";
  return out;
}

/** Mechanical promotions after valid reviews (plan §2), driver-executed each round. Slots
 * without a valid review of the current image are untouched. */
export function promoteOutcomes(j: Journal): Journal {
  const out = clone(j);
  requireVersion(out);
  for (const s of out.slots) {
    if (s.selection !== "selected" || s.work !== "needs-work") continue;
    applyOutcome(s);
  }
  return out;
}

// ---- feedback (exactly once, plan §8) ----

/** Returns the events not yet consumed and watermarks them. Safe to call repeatedly. */
export function consumeFeedback<T extends { id: string }>(j: Journal, events: T[]): T[] {
  const fresh = events.filter((e) => !j.feedback.consumedIds.includes(e.id));
  j.feedback.consumedIds.push(...fresh.map((e) => e.id));
  return fresh;
}

/** A user's feedback.json (plan §8): taken exactly once. */
export function consumeFeedbackFile(j: Journal, present: boolean): boolean {
  if (!present || j.feedback.fileConsumed) return false;
  j.feedback.fileConsumed = true;
  return true;
}

// ---- the review form's submission (plan §8): schema, validation, transitions ----

/** One per-image decision of the report's review form. `score` and `comment` are guidance for
 * the orchestrator's feedback turn; `accept` (good as delivered) and `reopen` (another pass)
 * are mechanical: they freeze or unfreeze the slot's work status. */
export interface FeedbackDecision {
  image: string;
  slot?: string;
  score?: number;
  accept?: boolean;
  reopen?: boolean;
  comment?: string;
}

/** The report form's serialisation: what feedback.json contains. */
export interface FeedbackFile {
  schema: 1;
  runId?: string;
  guidance?: string;
  decisions: FeedbackDecision[];
}

/** Validate a review-form submission (fail safe: a foreign or malformed file stops the run
 * with a clear message instead of steering the orchestrator with garbage). */
export function parseFeedbackFile(text: string): FeedbackFile {
  let v: unknown;
  try {
    v = JSON.parse(text);
  } catch (e) {
    throw new PortfolioError(`feedback.json is not valid JSON: ${(e as Error).message}`);
  }
  const fb = v as Record<string, unknown>;
  if (fb.schema !== 1) throw new PortfolioError("feedback.json: expected schema 1 (regenerate it from report.html)");
  if (fb.guidance !== undefined && typeof fb.guidance !== "string") throw new PortfolioError("feedback.json: guidance must be a string");
  if (!Array.isArray(fb.decisions)) throw new PortfolioError("feedback.json: decisions must be an array");
  const out: FeedbackDecision[] = [];
  for (const d of fb.decisions) {
    const r = d as Record<string, unknown>;
    if (typeof r.image !== "string" || !r.image.trim()) throw new PortfolioError("feedback.json: every decision needs an image version id");
    if (r.slot !== undefined && typeof r.slot !== "string") throw new PortfolioError("feedback.json: slot must be a string");
    if (r.score !== undefined && (typeof r.score !== "number" || !Number.isInteger(r.score) || r.score < 1 || r.score > 5)) throw new PortfolioError("feedback.json: score must be an integer 1-5");
    if (r.accept !== undefined && typeof r.accept !== "boolean") throw new PortfolioError("feedback.json: accept must be a boolean");
    if (r.reopen !== undefined && typeof r.reopen !== "boolean") throw new PortfolioError("feedback.json: reopen must be a boolean");
    if (r.comment !== undefined && typeof r.comment !== "string") throw new PortfolioError("feedback.json: comment must be a string");
    out.push({ image: r.image, ...(typeof r.slot === "string" ? { slot: r.slot } : {}), ...(typeof r.score === "number" ? { score: r.score } : {}), ...(r.accept === true ? { accept: true } : {}), ...(r.reopen === true ? { reopen: true } : {}), ...(typeof r.comment === "string" && r.comment.trim() ? { comment: r.comment.trim() } : {}) });
  }
  return { schema: 1, ...(typeof fb.runId === "string" ? { runId: fb.runId } : {}), ...(typeof fb.guidance === "string" && fb.guidance.trim() ? { guidance: fb.guidance.trim() } : {}), decisions: out };
}

/** The mechanical half of a submission (plan §8), after the feedback turn ran: accept freezes
 * a slot as delivered (a rejected slot can never be approved — the judge's gate stands);
 * reopen unfreezes an approved slot for another pass. Version ids are globally unique, so an
 * image maps to exactly one slot. A decision that does not apply — a rejected slot accepted,
 * a reopen of a non-approved slot, an image the journal does not know (a stale or hand-edited
 * file, a rejected slot the plain form could still offer) — is **skipped with a warning** and
 * the journal keeps working; throwing here is fail-unsafe, because the feedback turn has
 * already run and the watermark would otherwise eat the file while its mechanical half is
 * lost. The driver logs every warning. */
export function applyFeedbackFile(j: Journal, fb: FeedbackFile): { journal: Journal; warnings: string[] } {
  const out = clone(j);
  requireVersion(out);
  const warnings: string[] = [];
  for (const d of fb.decisions) {
    const owners = out.slots.filter((s) => s.images.some((i) => i.version === d.image));
    if (owners.length !== 1) {
      warnings.push(`feedback.json: image ${d.image} belongs to ${owners.length} slot(s), decision ignored`);
      continue;
    }
    const s = owners[0]!;
    let accept = d.accept === true;
    let reopen = d.reopen === true;
    if (accept && s.selection === "rejected") {
      warnings.push(`feedback.json: ${d.image} (${s.id}) was rejected by the judge — accept ignored, the judge's gate stands`);
      accept = false;
    }
    if (reopen && s.work !== "approved") {
      warnings.push(`feedback.json: ${d.image} (${s.id}) is not approved, so it cannot be reopened — ignored`);
      reopen = false;
    }
    if (accept) s.work = "approved";
    if (reopen) s.work = "needs-work";
  }
  out.phase = "feedback";
  return { journal: out, warnings };
}

// ---- caps (plan §7): cumulative accounting, checked before admission ----

export function rendersRemaining(j: Journal, maxRenders: number): number {
  return maxRenders - j.usage.renders;
}

// ---- reconciliation (plan §5): reattach completed effects after a crash ----

export interface EffectStore {
  /** Ops by id, from the run's Studio store (source of truth for what rendered). */
  ops: ImageOp[];
  /** Judge answers by tool task id, from the transcript. */
  reviewAnswers: Map<string, { text: string; parsed: ParsedReview; ms?: number }>;
}

/** Reattach effects for journalled-but-unfinished jobs. Idempotent: a second pass is a no-op.
 * An admitted render whose op is done in the store completes from the store's truth (model,
 * candidates); an admitted review whose answer exists completes through completeReview's
 * validity contract. Everything else stays admitted for the driver to retry. */
export function reconcile(j: Journal, store: EffectStore): Journal {
  let out = clone(j);
  // Render completion can free nothing else; review completion reads answers only. One pass in
  // job order is enough; the loop keeps a second pass off the table by finishing jobs in order.
  for (const job of out.jobs) {
    if (job.state !== "admitted") continue;
    if (job.kind === "render") {
      const op = store.ops.find((o) => o.id === job.opId || (job.opId == null && o.taskId === job.id.replace(/^render:/, "")));
      if (op && op.status === "done" && op.candidates.length > 0) {
        const version = op.candidates[op.candidates.length - 1]!;
        out = completeRender(out, job.id, { version, opId: op.id, model: op.model, enhanced: op.enhanced?.prompt ?? null });
      }
    } else {
      const answer = store.reviewAnswers.get(job.taskId);
      if (answer) out = completeReview(out, job.taskId, answer);
    }
  }
  return out;
}
