/** Portfolio journal invariants (plan 2026-11-04 §2–§7, Phase A0). Each test names the invariant
 * it pins: review validity fail-closed, persist-before-admission, reconcile-from-effects after a
 * crash at any batch boundary, funnel bounds and gating, exactly-once feedback, cumulative caps. */
import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import assert from "node:assert/strict";
import {
  JOURNAL_VERSION,
  PortfolioError,
  addEvidence,
  admitRenderJob,
  admitReviewJob,
  applyFeedbackFile,
  applyFunnel,
  applyHides,
  completeRender,
  completeReview,
  consumeFeedback,
  consumeFeedbackFile,
  currentMajors,
  loadJournal,
  openJournal,
  parseFeedbackFile,
  reconcile,
  rendersRemaining,
  reviewValidity,
  saveJournal,
  type EffectStore,
  type Journal,
} from "./portfolio.ts";
import type { ParsedReview } from "@editor/schema";

const review = (majors: number, minors = 0, verdict = "v"): ParsedReview => ({
  defects: [
    ...Array.from({ length: majors }, () => ({ where: "w", problem: "p", severity: "major" as const })),
    ...Array.from({ length: minors }, () => ({ where: "w", problem: "p", severity: "minor" as const })),
  ],
  verdict,
});
const answerOf = (majors: number, minors = 0, verdict = "v") => {
  const parsed = review(majors, minors, verdict);
  const lines = parsed.defects.map((d) => `  - where: ${d.where}\n    problem: ${d.problem}\n    severity: ${d.severity}`).join("\n");
  return { text: `defects:\n${lines}\nverdict: ${parsed.verdict}`.replace("defects:\n\n", "defects:\n"), parsed };
};

const withSlots = (n: number, target = Math.min(n, 6)): Journal => {
  const j = openJournal(target);
  for (let i = 1; i <= n; i++) j.slots.push({ id: `S${i}`, origin: "brief", prompt: `p${i}`, sourceVersion: null, refIds: [], model: null, images: [], selection: "candidate", work: "needs-work", plateau: [] });
  return j;
};

/** Render + review one slot through the journal; returns the journalled run. */
function renderAndReview(j: Journal, i: number, answer: { text: string; parsed: ParsedReview }): Journal {
  j = admitRenderJob(j, `S${i}`, `render:t${i}`);
  j = completeRender(j, `render:t${i}`, { version: `v${i}`, opId: `op${i}`, model: "qwen" });
  j = admitReviewJob(j, `S${i}`, `v${i}`, `task${i}`);
  return completeReview(j, `task${i}`, answer);
}

// ---- §4: review validity is fail-closed ----

test("reviewValidity: a well-formed review is valid; garbage is failed, never zero-majors", () => {
  assert.deepEqual(reviewValidity(answerOf(0).text, review(0)), { state: "valid" });
  assert.deepEqual(reviewValidity(answerOf(2).text, review(2)), { state: "valid" });
  // Fenced answers parse and stay valid.
  assert.deepEqual(reviewValidity("```\n" + answerOf(1).text + "\n```", review(1)), { state: "valid" });
  // Failed: empty, prose-only, no defects section, empty verdict line.
  assert.equal(reviewValidity("", review(0)).state, "failed");
  assert.equal(reviewValidity("The image has an extra finger.", review(0)).state, "failed");
  assert.equal(reviewValidity("It looks great.\nverdict: fine", review(0)).state, "failed");
  assert.equal(reviewValidity("defects:\nverdict:", { ...review(0), verdict: "" }).state, "failed");
  // A clean review with no defects and a real verdict is valid — zero majors, the stop gate.
  assert.equal(reviewValidity("defects:\nverdict: clean", review(0)).state, "valid");
});

// ---- §5: persist-before-admission; jobs attach by id ----

test("render jobs: journalled on admission, ids unique, versions unique, frozen/rejected refuse work", () => {
  let j = withSlots(2);
  j = admitRenderJob(j, "S1", "render:t1");
  assert.equal(j.usage.renders, 1);
  assert.equal(j.jobs[0]!.state, "admitted");
  // A duplicate job id or a second admitted render for the same slot is a driver bug.
  assert.throws(() => admitRenderJob(j, "S2", "render:t1"), PortfolioError);
  assert.throws(() => admitRenderJob(j, "S1", "render:t2"), PortfolioError);
  // Complete: the image attaches to its slot by the job.
  j = completeRender(j, "render:t1", { version: "v1", opId: "op1", model: "qwen" });
  assert.equal(j.slots[0]!.images[0]!.version, "v1");
  assert.equal(j.jobs[0]!.state, "done");
  // Versions are global (region-label rule): the same version on another slot throws.
  j = admitRenderJob(j, "S2", "render:t2");
  assert.throws(() => completeRender(j, "render:t2", { version: "v1", opId: "op2", model: "qwen" }), PortfolioError);
});

test("render jobs: approved and rejected slots refuse admission (approved is frozen)", () => {
  const j = withSlots(2);
  j.slots[0]!.work = "approved";
  j.slots[1]!.selection = "rejected";
  assert.throws(() => admitRenderJob(j, "S1", "render:t1"), /frozen/);
  assert.throws(() => admitRenderJob(j, "S2", "render:t2"), /rejected/);
});

// ---- §4/§2: reviews attach to images; fail-closed completion ----

test("reviews: one admission per attempt; a failed review never counts as zero majors", () => {
  let j = withSlots(1);
  j = renderAndReview(j, 1, { text: "The image has an extra finger.", parsed: review(0) });
  assert.equal(j.slots[0]!.images[0]!.review!.state, "failed");
  assert.equal(j.slots[0]!.images[0]!.review!.raw, "The image has an extra finger.");
  assert.equal(currentMajors(j.slots[0]!), null); // no valid review → no majors number at all
  // A second admission for the same attempt is a duplicate; a later attempt number is the retry.
  assert.throws(() => admitReviewJob(j, "S1", "v1", "task-other", 1), PortfolioError);
  j = admitReviewJob(j, "S1", "v1", "task-retry", 2);
  j = completeReview(j, "task-retry", answerOf(0));
  assert.equal(j.slots[0]!.images[0]!.review!.state, "valid");
  assert.equal(currentMajors(j.slots[0]!), 0);
});

// ---- §2: the funnel bounds selection and gates approval ----

test("funnel: one decision per candidate; unknown/duplicate/undecided all throw", () => {
  let j = withSlots(4);
  for (let i = 1; i <= 4; i++) j = renderAndReview(j, i, answerOf(0));
  assert.throws(() => applyFunnel(j, [{ slotId: "S9", selection: "selected" }]), /unknown slot/);
  assert.throws(() => applyFunnel(j, [{ slotId: "S1", selection: "selected" }]), /no decision/);
  const once = [{ slotId: "S1", selection: "selected" as const }, { slotId: "S2", selection: "rejected" as const, reason: "flat" }, { slotId: "S3", selection: "rejected" as const }, { slotId: "S4", selection: "rejected" as const }];
  assert.throws(() => applyFunnel(j, [...once, { slotId: "S1", selection: "rejected" as const }]), /decided twice/);
});

test("funnel: at most target selected; approval requires selection AND a valid zero-major review", () => {
  let j = withSlots(4, 1);
  for (let i = 1; i <= 4; i++) j = renderAndReview(j, i, answerOf(0));
  // All four clean, but target 1: the model's over-selection (run 20261105-0709 kept 79 of 104
  // for a target of 24) is clamped, not fatal — best majors first, then the answer's order.
  const clamped = applyFunnel(j, [{ slotId: "S1", selection: "selected" }, { slotId: "S2", selection: "selected" }, { slotId: "S3", selection: "rejected" }, { slotId: "S4", selection: "rejected" }]);
  assert.equal(clamped.slots[0]!.selection, "selected");
  assert.equal(clamped.slots[1]!.selection, "rejected");
  assert.match(clamped.slots[1]!.reason ?? "", /over target/);
  // Ranking: the fewer majors win even when named later in the answer.
  let jr = withSlots(4, 1);
  jr = renderAndReview(jr, 1, answerOf(2));
  jr = renderAndReview(jr, 2, answerOf(0));
  const ranked = applyFunnel(jr, [{ slotId: "S1", selection: "selected" }, { slotId: "S2", selection: "selected" }, { slotId: "S3", selection: "rejected" }, { slotId: "S4", selection: "rejected" }]);
  assert.equal(ranked.slots[1]!.selection, "selected");
  assert.equal(ranked.slots[0]!.selection, "rejected");
  const out = applyFunnel(j, [{ slotId: "S1", selection: "selected", reason: "best composition" }, { slotId: "S2", selection: "rejected", reason: "flat" }, { slotId: "S3", selection: "rejected" }, { slotId: "S4", selection: "rejected" }]);
  assert.equal(out.slots[0]!.work, "approved"); // selected + valid zero-major review of the current image
  assert.equal(out.slots[1]!.work, "needs-work"); // rejected despite zero majors — selection gates approval
  assert.equal(out.slots[1]!.selection, "rejected");
  // A selected slot with majors stays needs-work and its majors feed the plateau history.
  let j2 = withSlots(1, 1);
  j2 = renderAndReview(j2, 1, answerOf(2));
  const out2 = applyFunnel(j2, [{ slotId: "S1", selection: "selected" }]);
  assert.equal(out2.slots[0]!.work, "needs-work");
  assert.deepEqual(out2.slots[0]!.plateau, [2]);
});

test("funnel: a plateaued slot (no improvement for two consecutive reviews) is dropped to plateaued", () => {
  let j = withSlots(1, 1);
  j = renderAndReview(j, 1, answerOf(3));
  j.slots[0]!.plateau = [3, 3, 3];
  const out = applyFunnel(j, [{ slotId: "S1", selection: "selected" }]);
  assert.equal(out.slots[0]!.work, "plateaued");
});

// ---- §8: feedback is consumed exactly once ----

test("feedback: events and the feedback file are each consumed exactly once", () => {
  const j = withSlots(1);
  const events = [{ id: "p1" }, { id: "p2" }];
  assert.deepEqual(consumeFeedback(j, events), [{ id: "p1" }, { id: "p2" }]);
  assert.deepEqual(consumeFeedback(j, events), []); // watermark holds
  assert.deepEqual(consumeFeedback(j, [{ id: "p3" }]), [{ id: "p3" }]);
  assert.deepEqual(j.feedback.consumedIds, ["p1", "p2", "p3"]);
  assert.equal(consumeFeedbackFile(j, true), true);
  assert.equal(consumeFeedbackFile(j, true), false); // second read: already taken
  assert.equal(j.feedback.fileConsumed, true);
});

// ---- §7: caps are cumulative and checked before admission ----

test("caps: rendersRemaining counts admitted+done across continuations", () => {
  let j = withSlots(2);
  j = admitRenderJob(j, "S1", "render:t1");
  assert.equal(rendersRemaining(j, 3), 2);
  j = completeRender(j, "render:t1", { version: "v1", opId: "op1", model: "qwen" });
  j = admitRenderJob(j, "S2", "render:t2"); // admitted, not yet rendered: still spent
  assert.equal(rendersRemaining(j, 3), 1);
  // A continuation resumes the same journal: the count does not reset.
  const disk = join(mkdtempSync(join(tmpdir(), "journal-")), "run.json");
  saveJournal(disk, j);
  const back = loadJournal(disk);
  assert.equal(back.usage.renders, 2);
  assert.equal(rendersRemaining(back, 3), 1);
});

// ---- §5: reconcile after a crash at a batch boundary ----

/** A fake effect store with crash injection: renders and reviews "happen" in the store, and the
 * crash lands after the store recorded effects but before the journal was updated — the exact
 * boundary the persist-before-admission + reconcile contract must survive. */
function fakeStore(): EffectStore & { renderEffect: (jobId: string, slot: number) => void; reviewEffect: (taskId: string, majors: number) => void } {
  const ops: EffectStore["ops"] = [];
  const reviewAnswers = new Map<string, { text: string; parsed: ParsedReview; ms?: number }>();
  return {
    ops,
    reviewAnswers,
    renderEffect(jobId, slot) {
      const task = jobId.replace(/^render:/, "");
      ops.push({ id: `op-${task}`, kind: "generate", model: "qwen", prompt: "x", n: 1, seed: 0, regions: [], status: "done", candidates: [`v-${task}`], taskId: task, createdAt: "" });
    },
    reviewEffect(taskId, majors) {
      reviewAnswers.set(taskId, answerOf(majors));
    },
  };
}

test("reconcile: a crash mid render batch resumes from the store; no duplicates, second pass a no-op", () => {
  let j = withSlots(4, 6);
  for (let i = 1; i <= 4; i++) j = admitRenderJob(j, `S${i}`, `render:t${i}`);
  const store = fakeStore();
  store.renderEffect("render:t1", 1);
  store.renderEffect("render:t2", 2); // the "crash" lands here: 2 effects exist, journal not updated
  const recovered = reconcile(j, store);
  assert.deepEqual(recovered.slots[0]!.images.map((i) => i.version), ["v-t1"]);
  assert.deepEqual(recovered.slots[1]!.images.map((i) => i.version), ["v-t2"]);
  assert.equal(recovered.jobs[0]!.state, "done");
  assert.equal(recovered.jobs[2]!.state, "admitted"); // t3, t4 stay admitted for the driver to retry
  // Idempotent: reconciling the recovered journal again changes nothing.
  assert.deepEqual(reconcile(recovered, store), recovered);
  // And the two unfinished renders can still complete normally afterwards.
  const done = completeRender(completeRender(recovered, "render:t3", { version: "v-t3", opId: "op-t3", model: "qwen" }), "render:t4", { version: "v-t4", opId: "op-t4", model: "qwen" });
  assert.equal(done.jobs.every((job) => job.state === "done"), true);
});

test("reconcile: an admitted review with a judge answer completes through the validity contract", () => {
  let j = withSlots(1);
  j = admitRenderJob(j, "S1", "render:t1");
  j = completeRender(j, "render:t1", { version: "v1", opId: "op1", model: "qwen" });
  j = admitReviewJob(j, "S1", "v1", "task1");
  const store = fakeStore();
  store.reviewEffect("task1", 0); // the judge finished, the crash hit before the journal update
  const recovered = reconcile(j, store);
  assert.equal(recovered.slots[0]!.images[0]!.review!.state, "valid");
  assert.equal(currentMajors(recovered.slots[0]!), 0);
  // No answer yet → the review stays admitted for the driver to retry.
  let j2 = withSlots(1);
  j2 = admitRenderJob(j2, "S1", "render:t1");
  j2 = completeRender(j2, "render:t1", { version: "v1", opId: "op1", model: "qwen" });
  j2 = admitReviewJob(j2, "S1", "v1", "task2");
  const stillAdmitted = reconcile(j2, fakeStore());
  assert.equal(stillAdmitted.jobs.at(-1)!.state, "admitted");
  assert.equal(stillAdmitted.slots[0]!.images[0]!.review!.state, "pending");
  // A garbage answer → failed with the raw text kept (retried with a later attempt, §4).
  const garbage = fakeStore();
  garbage.reviewAnswers.set("task3", { text: "no.", parsed: review(0) });
  j2 = admitReviewJob(j2, "S1", "v1", "task3", 2);
  const failed = reconcile(j2, garbage);
  assert.equal(failed.slots[0]!.images[0]!.review!.state, "failed");
  assert.equal(failed.slots[0]!.images[0]!.review!.raw, "no.");
});

test("journal: schema version is checked on load; the file round-trips", () => {
  const dir = mkdtempSync(join(tmpdir(), "journal-"));
  try {
    const path = join(dir, "portfolio.json");
    saveJournal(path, withSlots(2));
    const back = loadJournal(path);
    assert.equal(back.version, JOURNAL_VERSION);
    assert.equal(back.slots.length, 2);
    const bad = JSON.parse(readFileSync(path, "utf8")) as Journal;
    bad.version = JOURNAL_VERSION + 1;
    saveJournal(path, bad);
    assert.throws(() => loadJournal(path), /schema version/);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

// ---- §8: the review form's submission (Phase C) ----

test("parseFeedbackFile: schema 1, typed fields, garbage fails safe", () => {
  const fb = parseFeedbackFile(JSON.stringify({ schema: 1, runId: "r", guidance: "more contrast", decisions: [{ image: "v7", slot: "S3", score: 4, accept: true, comment: "  nice  " }] }));
  assert.deepEqual(fb, { schema: 1, runId: "r", guidance: "more contrast", decisions: [{ image: "v7", slot: "S3", score: 4, accept: true, comment: "nice" }] });
  // Optional fields absent, an empty guidance dropped.
  assert.deepEqual(parseFeedbackFile('{"schema":1,"decisions":[{"image":"v1"}]}'), { schema: 1, decisions: [{ image: "v1" }] });
  assert.throws(() => parseFeedbackFile("nope"), /not valid JSON/);
  assert.throws(() => parseFeedbackFile('{"schema":2,"decisions":[]}'), /schema 1/);
  assert.throws(() => parseFeedbackFile('{"schema":1}'), /decisions/);
  assert.throws(() => parseFeedbackFile('{"schema":1,"decisions":[{"score":3}]}'), /image/);
  assert.throws(() => parseFeedbackFile('{"schema":1,"decisions":[{"image":"v1","score":6}]}'), /1-5/);
  assert.throws(() => parseFeedbackFile('{"schema":1,"decisions":[{"image":"v1","accept":"yes"}]}'), /boolean/);
});

test("applyFeedbackFile: accept freezes, reopen unfreezes, judge's gate stands via warnings", () => {
  // S1 rendered and clean (candidate), S2 rejected with majors, S3 selected needs-work.
  let j = withSlots(3, 3);
  j = renderAndReview(j, 1, answerOf(0));
  j = renderAndReview(j, 2, answerOf(2));
  j = renderAndReview(j, 3, answerOf(1));
  j = applyFunnel(j, [
    { slotId: "S1", selection: "selected" },
    { slotId: "S2", selection: "rejected", reason: "r" },
    { slotId: "S3", selection: "selected" },
  ]);
  assert.equal(j.slots[0]!.work, "approved"); // zero majors at the funnel
  const out = applyFeedbackFile(j, { schema: 1, decisions: [{ image: "v1", reopen: true }, { image: "v3", accept: true }] });
  j = out.journal;
  assert.deepEqual(out.warnings, []); // valid decisions produce no warnings
  assert.equal(j.slots[0]!.work, "needs-work"); // the freeze cleared
  assert.equal(j.slots[2]!.work, "approved"); // the user's accept froze it
  assert.equal(j.phase, "feedback");
  // A rejected slot cannot be accepted as delivered (the judge's gate stands) — but the
  // decision is skipped with a warning, and the file was met after the turn, so throwing
  // here (and losing the watermark to the run's failure) would be fail-unsafe.
  const rejected = applyFeedbackFile(out.journal, { schema: 1, decisions: [{ image: "v2", accept: true }] });
  assert.equal(rejected.warnings.length, 1);
  assert.match(rejected.warnings[0]!, /rejected by the judge/);
  assert.equal(rejected.journal.slots[1]!.work, "needs-work"); // nothing changed
  // Reopen needs an approved slot (v1 was unfrozen above).
  const reopenBad = applyFeedbackFile(out.journal, { schema: 1, decisions: [{ image: "v1", reopen: true }] });
  assert.equal(reopenBad.warnings.length, 1);
  assert.match(reopenBad.warnings[0]!, /not approved/);
  // An unknown image is warned about and skipped, the rest of the file still applies.
  const mixed = applyFeedbackFile(out.journal, { schema: 1, decisions: [{ image: "v99", accept: true }, { image: "v3", reopen: true }] });
  assert.equal(mixed.warnings.length, 1);
  assert.match(mixed.warnings[0]!, /belongs to 0 slot/);
  assert.equal(mixed.journal.slots[2]!.work, "needs-work"); // v3's reopen still applied (it was approved)
});

// ---- hides: a hide in the live UI is a kill (plan §1.5, like autorun's best-so-far) ----

test("applyHides: a hidden current image kills its direction, idempotent, alternatives untouched", () => {
  let j = withSlots(4, 2);
  j = renderAndReview(j, 1, answerOf(0));
  j = renderAndReview(j, 2, answerOf(0));
  j = renderAndReview(j, 3, answerOf(1));
  // The funnel selects S1 (its clean review approves it) and S3 (majors → needs-work);
  // S2 is already rejected, S4 was never rendered.
  j = applyFunnel(j, [
    { slotId: "S1", selection: "selected" },
    { slotId: "S2", selection: "rejected", reason: "r" },
    { slotId: "S3", selection: "selected" },
    { slotId: "S4", selection: "rejected" },
  ]);
  assert.equal(j.slots[0]!.work, "approved");
  j.slots[0]!.plateau = [0];
  j.slots[2]!.edit = { instruction: "fix it" }; // a planned improve dies with the hide
  // The user hides v1 (S1's approved delivered image) and v3 (S3's current image).
  const out = applyHides(j, ["v1", "v3"]);
  assert.deepEqual(out.killed.sort(), ["S1", "S3"]);
  for (const id of out.killed) {
    const s = out.journal.slots.find((s) => s.id === id)!;
    assert.equal(s.selection, "rejected");
    assert.match(s.reason!, /hide is a kill/);
    assert.equal(s.edit, undefined);
  }
  // An approved kill drops out of the approved count (work unfrozen, but rejected ⇒ inert).
  assert.equal(out.journal.slots[0]!.work, "needs-work");
  assert.deepEqual(out.journal.slots[0]!.plateau, j.slots[0]!.plateau); // the record survives the kill
  // A hidden alternative (v2 is S2's image, S2 already rejected) changes nothing: S2's own
  // reason stands; S4 was decided at the funnel (never rendered) and stays decided.
  assert.equal(out.journal.slots[1]!.reason, "r");
  assert.equal(out.journal.slots[3]!.selection, "rejected");
  // Idempotent: killed slots are rejected, so re-applying the same ids kills nothing.
  const again = applyHides(out.journal, ["v1", "v3"]);
  assert.deepEqual(again.killed, []);
});

test("addEvidence: records append to the journal and survive the disk round-trip", () => {
  const dir = mkdtempSync(join(tmpdir(), "journal-"));
  try {
    const path = join(dir, "portfolio.json");
    const ms = Date.now() - 5;
    let j = openJournal(2);
    j = addEvidence(j, { phase: "render", round: 1, items: 2, ms, swaps: 1, tokens: { orchestrator: { input: 0, output: 0 }, judge: { input: 0, output: 0 }, side: { input: 0, output: 0 } } });
    j = addEvidence(j, { phase: "review", round: 1, items: 2, ms: ms + 10, swaps: 0, tokens: { orchestrator: { input: 1, output: 2 }, judge: { input: 3, output: 4 }, side: { input: 0, output: 0 } } });
    saveJournal(path, j);
    const back = loadJournal(path);
    assert.equal(back.evidence!.length, 2);
    assert.equal(back.evidence![1]!.phase, "review");
    assert.equal(back.evidence![1]!.tokens.judge.input, 3);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});
