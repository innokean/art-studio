import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import assert from "node:assert/strict";
import { decideStop, parseStateLine, runAutonomous, type AutorunHost, type AutorunOptions } from "./autorun.ts";
import type { UsageRoles } from "./agent.ts";
import type { ChatItem, ImageOp, ParsedReview } from "@editor/schema";

const reviewOf = (majors: number, minors = 0): ParsedReview => ({
  defects: [...Array(majors).fill({ where: "w", problem: "p", severity: "major" as const }), ...Array(minors).fill({ where: "w", problem: "p", severity: "minor" as const })],
  verdict: "v",
});

test("parseStateLine: the plan §5 forms", () => {
  assert.deepEqual(parseStateLine("work done.\nstate: done v12 hands fixed"), { verdict: "done", image: "v12", reason: "hands fixed" });
  assert.deepEqual(parseStateLine("STATE: Continue v3 adding the background"), { verdict: "continue", image: "v3", reason: "adding the background" });
  // v<N> is optional; the reason may be empty only after it.
  assert.deepEqual(parseStateLine("state: done v12"), { verdict: "done", image: "v12", reason: "" });
  // Anchored on the last non-empty line.
  assert.deepEqual(parseStateLine("state: done v12\n\n"), { verdict: "done", image: "v12", reason: "" });
  assert.equal(parseStateLine("state: continue v1 do more\n\nI will continue."), null);
  // Missing or garbled → null (fail-safe).
  assert.equal(parseStateLine("I'm done with the image."), null);
  assert.equal(parseStateLine("state: finished v2"), null);
  assert.equal(parseStateLine("state: done"), null); // no reason, no image: garbled
  assert.equal(parseStateLine(""), null);
});

const BASE = { caps: { iterationsHit: false, minutesHit: false, rendersHit: false }, majorsHistory: [], feedbackPending: false };

test("decideStop: the two conditions, and the boundaries", () => {
  const done = { ...BASE, state: { verdict: "done" as const, image: "v4", reason: "clean" } };
  // Majors 1→0 is the boundary.
  assert.equal(decideStop({ ...done, majors: 1 }).stop, false);
  assert.equal(decideStop({ ...done, majors: 0 }).stop, true);
  assert.equal(decideStop({ ...done, majors: 0 }).done, true);
  // done without a review of the named image → continue for the missing review.
  assert.equal(decideStop({ ...done, majors: null }).stop, false);
  // done with majors > 0 → continue (a flaw finder cannot be a done gate).
  assert.equal(decideStop({ ...done, majors: 2 }).stop, false);
  // done + zero majors, but human feedback pending → continue.
  assert.equal(decideStop({ ...done, majors: 0, feedbackPending: true }).stop, false);
  // continue marker or a garbled/missing marker → continue.
  assert.equal(decideStop({ ...BASE, state: { verdict: "continue", image: "v1", reason: "x" }, majors: 0 }).stop, false);
  assert.equal(decideStop({ ...BASE, state: null, majors: 0 }).stop, false);
});

test("decideStop: caps stop regardless, at exactly the cap", () => {
  const done = { ...BASE, state: { verdict: "done" as const, image: "v4", reason: "clean" }, majors: 0 };
  for (const cap of ["iterationsHit", "minutesHit", "rendersHit"] as const) {
    const d = decideStop({ ...done, caps: { ...BASE.caps, [cap]: true } });
    assert.equal(d.stop, true);
    assert.equal(d.done, undefined); // a cap stop is a clear stop, not a clean done
    assert.match(d.reason, /cap reached/);
  }
});

test("decideStop: plateau after two reviews without improvement", () => {
  const continuing = { ...BASE, majors: 1, state: { verdict: "continue" as const, reason: "x" } as NonNullable<ReturnType<typeof parseStateLine>> };
  // Falling: converging, keep going.
  assert.equal(decideStop({ ...continuing, majorsHistory: [3, 2, 2] }).stop, false);
  assert.equal(decideStop({ ...continuing, majorsHistory: [3, 1, 0] }).stop, false);
  // Flat for two consecutive reviews: plateau.
  const d = decideStop({ ...continuing, majorsHistory: [2, 2, 2] });
  assert.equal(d.stop, true);
  assert.match(d.reason, /plateau/);
  // Rising (edits make it worse): also a plateau — orbiting, not converging.
  assert.equal(decideStop({ ...continuing, majorsHistory: [1, 2, 3] }).stop, true);
});

/** Fake agent: turns are answered by queued steps; records every submit. */
function fakeHost(turns: { items: ChatItem[]; ops?: ImageOp[]; crash?: boolean; scores?: { id: string; image: string; score: number }[] }[], start: { items?: ChatItem[]; ops?: ImageOp[]; busy?: boolean; scores?: { id: string; image: string; score: number }[] } = {}): AutorunHost & { submits: { requestId: string; text: string }[] } {
  const items: ChatItem[] = [...(start.items ?? [])];
  const ops: ImageOp[] = [...(start.ops ?? [])];
  const scores: { id: string; image: string; score: number }[] = [...(start.scores ?? [])];
  /** Cumulative pi.usage stand-in: the orchestrator's turn costs a fixed amount; each review adds judge tokens. */
  const usage: UsageRoles = { orchestrator: { input: 10_000, output: 2_000 }, judge: { input: 0, output: 0 }, side: { input: 0, output: 0 } };
  const submits: { requestId: string; text: string }[] = [];
  const reviews = new Map<string, ParsedReview>();
  return {
    submits,
    scores: () => structuredClone(scores),
    swaps: () => 0,
    usage: async () => structuredClone(usage),
    async submitTurn(requestId, text) {
      submits.push({ requestId, text });
      const step = turns.shift();
      if (!step) throw new Error("fake: no more turns");
      if (step.crash) throw new Error("fake crash after admission");
      usage.orchestrator.input += 500;
      usage.orchestrator.output += 100;
      if (step.items.some((i) => i.role === "tool" && i.tool?.name === "review")) usage.judge = { input: usage.judge.input + 2000, output: usage.judge.output + 300 };
      items.push({ id: String(1000 + items.length), role: "user", text, data: { text, image: null, regions: [], model: "m" } });
      for (const o of step.ops ?? []) ops.push(o);
      if (step.scores) scores.push(...step.scores);
      items.push(...step.items.map((i, k) => ({ ...i, id: String(1000 + items.length + k) })));
      return { wait: async () => {} };
    },
    async stop() {},
    async view() {
      return { items: structuredClone(items), busy: false };
    },
    ops: () => structuredClone(ops),
    rendersUsed: () => ops.filter((o) => o.status === "done").reduce((n, o) => n + o.candidates.length, 0),
    hiddenIds: () => [],
  };
}

const assistant = (text: string): ChatItem => ({ id: "?", role: "assistant", text });
const reviewItem = (image: string, majors: number, minors = 0): ChatItem => ({ id: "?", role: "tool", text: "review", tool: { name: "review", args: { images: [image], request: "r" }, details: { review: reviewOf(majors, minors) } } });

const opts = (runDir?: string): AutorunOptions => ({ instruction: "make a red cube", caps: { maxIterations: 10, maxMinutes: 30, maxRenders: 100 }, runId: "test-run", runDir, log: () => {} });

test("the loop: instruction → majors turn → clean stop; deterministic request ids", async () => {
  const host = fakeHost([
    { items: [assistant("made it\nstate: continue v1 check the hands"), reviewItem("v1", 1)] },
    { items: [assistant("fixed\nstate: done v2 clean"), reviewItem("v2", 0)] },
  ]);
  const r = await runAutonomous(host, opts());
  assert.equal(r.status, "done");
  assert.equal(r.iterations, 2);
  assert.equal(r.currentImage, "v2");
  assert.deepEqual(r.best, { image: "v2", majors: 0 });
  // The second turn carried the judge's major finding.
  assert.match(host.submits[1]!.text, /major defect in v1/);
  // Request ids are deterministic: run:<runId>:iter:<n>.
  assert.deepEqual(host.submits.map((s) => s.requestId), ["run:test-run:iter:1", "run:test-run:iter:2"]);
});

test("the loop: no parsable state line → the nudge goes out; done without review → one more turn", async () => {
  const host = fakeHost([
    { items: [assistant("made it, what do you think?")] },
    { items: [assistant("state: done v1 it is clean"), reviewItem("v1", 0)] },
  ]);
  const r = await runAutonomous(host, opts());
  assert.equal(r.status, "done");
  assert.match(host.submits[1]!.text, /Decide yourself/);
  assert.equal(host.submits.length, 2);
});

test("the loop: a turn already running is waited for, not submitted twice (resume)", async () => {
  // After a crash the harness resumed a turn; the driver must wait for it and harvest it as iteration 1.
  const resumed: ChatItem[] = [
    { id: "5", role: "user", text: "make a red cube", data: { text: "make a red cube", image: null, regions: [], model: "m" } },
    { id: "7", role: "assistant", text: "still working" },
  ];
  const host = fakeHost([{ items: [assistant("state: done v1 clean"), reviewItem("v1", 0)] }], { items: resumed });
  // Simulate the resumed turn still running when the loop opens.
  const view = host.view;
  let busy = true;
  host.view = async () => ({ ...(await view()), busy });
  setTimeout(() => (busy = false), 50);
  const r = await runAutonomous(host, opts());
  assert.equal(r.status, "done");
  // The first submission is iteration 1's request id — the resumed turn's id would dedupe against it.
  assert.equal(host.submits[0]!.requestId, "run:test-run:iter:1");
});

test("the loop: a fake crash after admission marks the run interrupted; ops receipts stay", async () => {
  const op: ImageOp = { id: "op1", kind: "generate", model: "qwen-image-21", prompt: "red cube", n: 2, seed: 1, regions: [], status: "done", candidates: ["v1", "v2"], createdAt: new Date().toISOString() };
  const host = fakeHost([{ ops: [op], items: [assistant("partial")] }, { items: [], crash: true }, { items: [assistant("state: done v2 clean"), reviewItem("v2", 0)] }]);
  const dir = mkdtempSync(join(tmpdir(), "autorun-"));
  try {
    // Run the loop twice against the same fake state: the second run re-submits iter 2, which
    // pi-durable would dedupe by request id, so no turn runs twice.
    const first = await runAutonomous(host, opts(dir));
    assert.equal(first.status, "interrupted");
    const record = JSON.parse(readFileSync(join(dir, "run.json"), "utf8"));
    assert.equal(record.status, "interrupted");
    assert.deepEqual(record.iterations[0].ops.map((o: { candidates: string[] }) => o.candidates), [["v1", "v2"]]);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test("the loop: human feedback via the UI becomes the next turn and outranks the judge", async () => {
  const host = fakeHost([
    { items: [assistant("made it\nstate: continue v1"), reviewItem("v1", 2)] },
    // The owner sends guidance while the judge's majors are pending; it must win.
    { items: [{ id: "?", role: "user", text: "make it blue instead", data: { text: "make it blue instead", image: null, regions: [], model: "m" } }, assistant("ok\nstate: continue v2"), reviewItem("v2", 1)] },
    { items: [assistant("state: done v3 clean"), reviewItem("v3", 0)] },
  ]);
  const r = await runAutonomous(host, opts());
  assert.equal(r.status, "done");
  // Iteration 2 answered the judge's majors; the feedback harvested during it is iteration 3's input.
  assert.match(host.submits[1]!.text, /2 major defects in v1/);
  assert.match(host.submits[2]!.text, /Human guidance/);
  assert.match(host.submits[2]!.text, /make it blue instead/);
  assert.equal(host.submits.length, 3);
});

test("the loop: a UI score becomes the next turn's feedback and outranks judge majors", async () => {
  const host = fakeHost([
    // Turn 1 renders v1, the judge finds majors, and the human scores it 5/5 during the turn.
    { items: [assistant("made it\nstate: continue v1"), reviewItem("v1", 2)], scores: [{ id: "p1", image: "v1", score: 5 }] },
    { items: [assistant("kept the look\nstate: done v1 clean"), reviewItem("v1", 0)] },
  ]);
  const r = await runAutonomous(host, opts());
  assert.equal(r.status, "done");
  // The score beats the judge's majors: iteration 2 carries "Human guidance", not the defect list.
  assert.match(host.submits[1]!.text, /Human guidance/);
  assert.match(host.submits[1]!.text, /The human scored v1 5\/5\./);
  assert.ok(!/major defect/.test(host.submits[1]!.text));
});

test("the loop: iteration records carry telemetry (render ms, judge ms, swaps, tokens)", async () => {
  const op: ImageOp = { id: "op1", kind: "generate", model: "qwen-image-21", prompt: "red cube", n: 2, seed: 1, regions: [], status: "done", candidates: ["v1"], createdAt: new Date().toISOString(), renderMs: 4200 };
  const host = fakeHost([{ ops: [op], items: [assistant("state: done v1 clean"), { ...reviewItem("v1", 0), tool: { name: "review", args: { images: ["v1"], request: "r" }, details: { review: reviewOf(0), reviewMs: 68_000 } } }] }]);
  const dir = mkdtempSync(join(tmpdir(), "autorun-"));
  try {
    await runAutonomous(host, opts(dir));
    const record = JSON.parse(readFileSync(join(dir, "iteration-1", "record.json"), "utf8"));
    assert.equal(record.renderMs, 4200);
    assert.equal(record.judgeMs, 68_000);
    assert.equal(record.swaps, 0);
    assert.equal(record.reviews[0].ms, 68_000);
    // The iteration's own token use, by role: the fake turn spent 500 in / 100 out on the
    // orchestrator and the review 2000 in / 300 out on the judge (deltas, not cumulative).
    assert.deepEqual(record.tokens, { orchestrator: { input: 500, output: 100 }, judge: { input: 2000, output: 300 }, side: { input: 0, output: 0 } });
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});
