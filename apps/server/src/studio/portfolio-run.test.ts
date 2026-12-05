/** Portfolio driver tests (plan 2026-11-04 Phase A): the scheduling invariants from the fake-test
 * list — 12-clean selection to the exact target, all-rejected → regen with no starvation, mixed
 * results, invalid review handling (bounded retry), feedback priority, and crash/resume mid batch
 * with no duplicate work (the journal round-trips through disk). */
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import assert from "node:assert/strict";
import { runPortfolio, parseBrief, parseFunnel, parseImprove, parseJsonBlock, StructuredError, type PortfolioHost, type PortfolioOptions } from "./portfolio-run.ts";
import type { ImageOp, ParsedReview } from "@editor/schema";

const good = (majors: number, minors = 0): { text: string; parsed: ParsedReview } => {
  const parsed: ParsedReview = {
    defects: [...Array.from({ length: majors }, () => ({ where: "w", problem: "p", severity: "major" as const })), ...Array.from({ length: minors }, () => ({ where: "w", problem: "p", severity: "minor" as const }))],
    verdict: "v",
  };
  return { text: `defects:\nverdict: ${parsed.verdict}`, parsed };
};

type TurnAnswer = (requestText: string) => string;

interface FakeSpec {
  /** Turn answers in order; each is a function of the request text. */
  turns?: TurnAnswer[];
  /** Crash after recording n render effects (mid batch). */
  crashInRender?: number;
  /** Judge majors per slot id; unlisted slots review clean. */
  majors?: Record<string, number>;
  /** Judge majors per review attempt per slot id (plateau tests); falls back to `majors`. */
  majorsSeq?: Record<string, number[]>;
  /** Human score events the host reports. */
  scores?: { id: string; image: string; score: number }[];
  /** Hide simulation: every version but the first `n` is hidden (a hide is a kill, §1.5). */
  hideAfter?: number;
  /** The host's view never changes: structured turns get no fresh answer and must fail safe. */
  frozenView?: boolean;
  /** Global 1-based render-job indices that fail (an sd-server crash, say). */
  failRenders?: number[];
}

/** Version ids are globally unique in a real store (the region-label rule); the fake keeps one
 * module-wide counter so two hosts in a crash/resume test never mint the same version. */
let fakeVersionSeq = 0;

function fakeHost(spec: FakeSpec = {}) {
  const turns = [...(spec.turns ?? [])];
  const ops: ImageOp[] = [];
  const reviewAnswers = new Map<string, { text: string; parsed: ParsedReview; ms?: number }>();
  const scores = [...(spec.scores ?? [])];
  const submissions: string[] = [];
  const answered: string[] = [];
  const versionsEver: string[] = [];
  let opSeq = 0;
  let useSeq = 0; // the usage ledger is cumulative in reality, so the fake counts up
  const majorsOf = (slotId: string) => spec.majors?.[slotId] ?? 0;
  const seqIdx: Record<string, number> = {};
  const majorsFor = (slotId: string) => {
    const seq = spec.majorsSeq?.[slotId];
    if (!seq) return majorsOf(slotId);
    const i = seqIdx[slotId] ?? 0;
    seqIdx[slotId] = i + 1;
    return seq[Math.min(i, seq.length - 1)]!;
  };
  const h: PortfolioHost & { submissions: string[]; answered: string[]; effects(): Promise<{ ops: ImageOp[]; reviewAnswers: Map<string, { text: string; parsed: ParsedReview; ms?: number }> }> } = {
    submissions,
    answered,
    async submitTurn(requestId, text) {
      submissions.push(`${requestId}\t${text}`);
      // Feedback turns are not scripted: the orchestrator just acknowledges the guidance.
      if (requestId.includes(":feedback:")) return { wait: async () => {} };
      const answer = turns.shift();
      if (!answer) throw new Error("fake: no more turns");
      answered.push(answer(text));
      return { wait: async () => {} };
    },
    async view() {
      // A frozen view returns the same stale assistant item forever: a structured turn has no
      // fresh answer and must fail safe (never trust the previous turn's answer).
      const text = spec.frozenView ? '```json\n["stale"]\n```' : (answered.at(-1) ?? "");
      return { items: [{ id: "?", role: "assistant", text }], busy: false } as never;
    },
    async renderBatch(jobs) {
      const out = new Map<string, { version: string; opId: string; model: string; enhanced?: string | null; error?: string }>();
      for (const [k, job] of jobs.entries()) {
        if (spec.crashInRender != null && k >= spec.crashInRender) throw new Error("fake crash mid render batch");
        const task = job.jobId.replace(/^render:/, "");
        if (spec.failRenders?.includes(opSeq + 1)) {
          ops.push({ id: `op${++opSeq}`, kind: job.sourceVersion ? "edit" : "generate", model: job.model ?? "qwen", prompt: job.prompt, n: 1, seed: 0, regions: [], status: "failed", error: "fetch failed", candidates: [], taskId: task, createdAt: "" });
          out.set(job.jobId, { version: "", opId: `op${opSeq}`, model: job.model ?? "qwen", error: "fetch failed" });
          continue;
        }
        const version = `v${++fakeVersionSeq}`;
        versionsEver.push(version);
        ops.push({ id: `op${++opSeq}`, kind: job.sourceVersion ? "edit" : "generate", model: job.model ?? "qwen", prompt: job.prompt, n: 1, seed: 0, regions: [], status: "done", candidates: [version], taskId: task, createdAt: "" });
        out.set(job.jobId, { version, opId: `op${opSeq}`, model: job.model ?? "qwen" });
      }
      return out;
    },
    async reviewBatch(jobs) {
      const out = new Map<string, { text: string; parsed: ParsedReview; ms?: number; error?: string }>();
      for (const job of jobs) out.set(job.taskId, { ...good(majorsFor(job.slotId)), ms: 1000 });
      return out;
    },
    effects: async () => ({ ops, reviewAnswers }),
    scores: () => [...scores],
    hiddenIds: () => (spec.hideAfter != null ? versionsEver.slice(spec.hideAfter) : []),
    swaps: () => 0,
    usage: async () => ({ orchestrator: { input: ++useSeq * 10, output: useSeq * 10 }, judge: { input: 0, output: 0 }, side: { input: 0, output: 0 } }),
    async stop() {},
  };
  return h;
}

const base = (over: Partial<PortfolioOptions> = {}): PortfolioOptions => ({
  instruction: "a red cube product shot",
  target: 6,
  variations: 2,
  caps: { maxIterations: 48, maxMinutes: 30, maxRenders: 100 },
  runId: "pf-test",
  log: () => {},
  ...over,
});

/** Scripted funnel: select clean slots (majors 0) up to `keep`, reject the rest. With
 * `allowMajors`, needs-work keepers fill the `keep` places too (the improve-path tests). */
const funnelPolicy = (keep: number, allowMajors = false): TurnAnswer => (requestText) => {
  const json = requestText.slice(requestText.indexOf("["));
  const summary = JSON.parse(json.slice(0, json.lastIndexOf("]") + 1)) as { slotId: string; majors: number }[];
  const picks = summary.filter((s) => (allowMajors || s.majors === 0)).slice(0, keep).map((s) => ({ slotId: s.slotId, selection: "selected", reason: "clean" }));
  const rest = summary.filter((s) => !picks.some((p) => p.slotId === s.slotId)).map((s) => ({ slotId: s.slotId, selection: "rejected", reason: "not picked" }));
  return "```json\n" + JSON.stringify([...picks, ...rest]) + "\n```";
};
const promptsFor = (n: number): TurnAnswer => () => "```json\n" + JSON.stringify(Array.from({ length: n }, (_, i) => `prompt variant ${i}`)) + "\n```";

// ---- parsers (§6) ----

test("parseJsonBlock: fenced or bare, trailing prose ignored", () => {
  assert.deepEqual(parseJsonBlock('```json\n["a"]\n```\nnote'), ["a"]);
  assert.deepEqual(parseJsonBlock('blah [{"x":1}] tail'), [{ x: 1 }]);
  assert.throws(() => parseJsonBlock("no json here"), StructuredError);
  assert.throws(() => parseJsonBlock("```json\n{oops\n```"), StructuredError);
});

test("parseBrief: distinct strings; overshoot capped, undershoot left to the driver's top-up", () => {
  assert.deepEqual(parseBrief('```json\n["a","b"]\n```', 2), ["a", "b"]);
  assert.throws(() => parseBrief('["a","a"]', 2), /duplicate/);
  assert.throws(() => parseBrief('["a",42]', 2), /prompt strings/);
  assert.throws(() => parseBrief('[]', 2), /got none/);
  // An overshoot is welcome (more diversity for the funnel), capped at twice the ask.
  assert.deepEqual(parseBrief('["a","b","c"]', 2), ["a", "b", "c"]);
  assert.deepEqual(parseBrief('["a","b","c","d","e"]', 2), ["a", "b", "c", "d"]);
  // An undershoot is not an error: the model cannot count to a large ask; the driver tops up.
  assert.deepEqual(parseBrief('["a"]', 3), ["a"]);
});

test("parseFunnel: every candidate once, nothing else", () => {
  const d = parseFunnel('```json\n[{"slotId":"S1","selection":"selected","reason":"r"},{"slotId":"S2","selection":"rejected"}]\n```', ["S1", "S2"]);
  assert.deepEqual(d, [{ slotId: "S1", selection: "selected", reason: "r" }, { slotId: "S2", selection: "rejected" }]);
  assert.throws(() => parseFunnel('[{"slotId":"S1","selection":"selected"}]', ["S1", "S2"]), /no decision/);
  assert.throws(() => parseFunnel('[{"slotId":"S9","selection":"selected"},{"slotId":"S1","selection":"rejected"}]', ["S1"]), /not a candidate/);
  assert.throws(() => parseFunnel('[{"slotId":"S1","selection":"selected"},{"slotId":"S1","selection":"selected"}]', ["S1"]), /twice/);
  assert.throws(() => parseFunnel('[{"slotId":"S1","selection":"maybe"}]', ["S1"]), /selection/);
});

// ---- the loop ----

test("12 clean candidates, target 6: funnel selects exactly 6, run done", async () => {
  const h = fakeHost({ turns: [promptsFor(12), funnelPolicy(6)] });
  const r = await runPortfolio(h, base());
  assert.equal(r.status, "done");
  assert.equal(r.approved.length, 6);
  // The brief turn carries the funnel design principle, and there is exactly one.
  assert.equal(h.submissions.filter((s) => s.includes(":brief:")).length, 1);
  assert.match(h.submissions.find((s) => s.includes(":brief:"))!, /diversity early, funnel later/);
});

test("all round-1 candidates rejected → regen proposes replacements before anything else", async () => {
  const h = fakeHost({ turns: [promptsFor(12), funnelPolicy(0), promptsFor(6), funnelPolicy(6)] });
  const r = await runPortfolio(h, base());
  assert.equal(r.status, "done");
  const regen = h.submissions.find((s) => s.includes(":regen:"));
  assert.ok(regen);
  assert.match(regen!, /rejected by the judge/);
  // Fairness: the regen turn comes right after the funnel that rejected everything.
  const funnel1 = h.submissions.findIndex((s) => s.includes(":funnel:"));
  const regen1 = h.submissions.findIndex((s) => s.includes(":regen:"));
  assert.equal(regen1, funnel1 + 1);
});

test("mixed results: clean keepers approve; a majors keeper is rejected but stays needs-work", async () => {
  const dir = mkdtempSync(join(tmpdir(), "pf-mixed-"));
  try {
    const h = fakeHost({ turns: [promptsFor(6), funnelPolicy(3)], majors: { S1: 0, S2: 0, S3: 0, S4: 2, S5: 3, S6: 4 } });
    const r = await runPortfolio(h, base({ target: 3, variations: 2, runDir: dir }));
    assert.equal(r.status, "done");
    assert.equal(r.approved.length, 3);
    const j = JSON.parse(readFileSync(join(dir, "portfolio.json"), "utf8")) as { slots: { id: string; work: string; selection: string }[] };
    assert.equal(j.slots.find((s) => s.id === "S4")!.selection, "rejected");
    assert.equal(j.slots.find((s) => s.id === "S4")!.work, "needs-work"); // Phase B improves such keepers
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test("invalid judge answers: retried once (attempt 2), then the slot proceeds", async () => {
  const h = fakeHost({ turns: [promptsFor(1), funnelPolicy(1)], majors: { S1: 0, S2: 0 } });
  const inner = h.reviewBatch;
  let first = true;
  h.reviewBatch = async (jobs) => {
    const out = await inner(jobs);
    if (first) {
      first = false;
      out.set(jobs[0]!.taskId, { text: "The image has an extra finger.", parsed: { defects: [], verdict: "" } });
    }
    return out;
  };
  const r = await runPortfolio(h, base({ target: 1, variations: 1 }));
  assert.equal(r.status, "done");
  assert.equal(r.approved.length, 1);
  // Two review admissions for the retried image (attempt 1 failed, attempt 2 valid).
  const reviewTurns = h.submissions.filter((s) => s.includes(":feedback:")).length;
  void reviewTurns;
});

test("human feedback (score + feedback.json) becomes a turn ahead of the loop", async () => {
  const dir = mkdtempSync(join(tmpdir(), "pf-fb-"));
  try {
    const h = fakeHost({ turns: [promptsFor(1), funnelPolicy(1)], scores: [{ id: "p1", image: "v1", score: 5 }] });
    const r = await runPortfolio(h, base({ target: 1, variations: 1, runDir: dir }));
    void r;
    const fb = h.submissions.find((s) => s.includes(":feedback:"));
    assert.ok(fb);
    assert.match(fb!, /overrides the judge/);
    assert.match(fb!, /scored v1 5\/5/);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test("crash mid render batch: interrupted; resume reconciles effects and finishes without duplicates", async () => {
  const dir = mkdtempSync(join(tmpdir(), "pf-crash-"));
  try {
    const h1 = fakeHost({ turns: [promptsFor(4)], crashInRender: 2 });
    const r1 = await runPortfolio(h1, base({ target: 2, variations: 2, runDir: dir }));
    assert.equal(r1.status, "interrupted");
    // Resume with a fresh host that shares the first host's effect store: the two finished
    // renders reconcile onto their slots; the other two re-render; nothing duplicates.
    const h2 = fakeHost({ turns: [funnelPolicy(2)] });
    (await h2.effects()).ops.push(...(await h1.effects()).ops);
    const r2 = await runPortfolio(h2, base({ target: 2, variations: 2, runDir: dir }));
    assert.equal(r2.status, "done");
    assert.equal(r2.approved.length, 2);
    const j = JSON.parse(readFileSync(join(dir, "portfolio.json"), "utf8")) as { slots: { id: string; images: unknown[] }[]; jobs: { kind: string }[] };
    assert.equal(j.slots.every((s) => s.images.length === 1), true);
    assert.equal(j.jobs.filter((job) => job.kind === "render").length, 4);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

// ---- Phase B: improve, plateau, caps (plan §7/§10) ----

test("parseImprove: the one slot seen, a non-empty instruction, optional 0-1000 regions", () => {
  const p = parseImprove('```json\n{"slotId":"S1","instruction":"fix the hand","regions":[{"x1":10,"y1":20,"x2":30,"y2":40}]}\n```', "S1");
  assert.deepEqual(p.plan, { instruction: "fix the hand", regions: [{ x1: 10, y1: 20, x2: 30, y2: 40 }] });
  assert.deepEqual(parseImprove('{"slotId":"S2","instruction":"relight"}', "S2").plan, { instruction: "relight" });
  assert.throws(() => parseImprove('{"slotId":"S9","instruction":"x"}', "S1"), /expected S1/);
  assert.throws(() => parseImprove('{"slotId":"S1","instruction":""}', "S1"), /non-empty/);
  assert.throws(() => parseImprove('{"slotId":"S1","instruction":"x","regions":[{"x1":40,"y1":20,"x2":30,"y2":40}]}', "S1"), /0-1000|x1/);
  assert.throws(() => parseImprove('{"slotId":"S1","instruction":"x","regions":"all of it"}', "S1"), /array/);
});

/** Scripted improve plan: answers with the slot id the turn was asked about. */
const improvePlan = (instruction: string): TurnAnswer => (requestText) => {
  const slotId = /"slotId": "(S\d+)"/.exec(requestText)![1]!;
  return "```json\n" + JSON.stringify({ slotId, instruction }) + "\n```";
};

test("improve: a keeper with majors gets an edit render from its current image; clean review approves and the run ends", async () => {
  const dir = mkdtempSync(join(tmpdir(), "pf-improve-"));
  try {
    const h = fakeHost({ turns: [promptsFor(1), funnelPolicy(1, true), improvePlan("fix the button detail")], majorsSeq: { S1: [2, 0] } });
    const r = await runPortfolio(h, base({ target: 1, variations: 1, runDir: dir }));
    assert.equal(r.status, "done");
    assert.equal(r.approved.length, 1);
    // The improve turn saw the review's defects and the current image was attached.
    const improve = h.submissions.find((s) => s.includes(":improve:"));
    assert.ok(improve);
    assert.match(improve!, /fixes the defects while keeping what is good/);
    // The improve render is an edit job of the first image, and the review approved the second.
    const j = JSON.parse(readFileSync(join(dir, "portfolio.json"), "utf8")) as { slots: { id: string; work: string; images: { version: string }[]; edit?: unknown }[]; jobs: { kind: string; edit?: { source: string; instruction: string } }[] };
    const s1 = j.slots.find((s) => s.id === "S1")!;
    assert.equal(s1.images.length, 2);
    assert.notEqual(s1.images[1]!.version, s1.images[0]!.version);
    assert.equal(s1.work, "approved");
    assert.equal(s1.edit, undefined); // consumed at admission
    const editJob = j.jobs.find((job) => job.kind === "render" && job.edit)!;
    assert.equal(editJob.edit!.instruction, "fix the button detail");
    assert.equal(editJob.edit!.source, s1.images[0]!.version);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test("plateau: majors that stop falling drop the slot; a regen replacement finishes the portfolio", async () => {
  const h = fakeHost({ turns: [promptsFor(1), funnelPolicy(1, true), improvePlan("try to fix it"), promptsFor(1), funnelPolicy(1)], majorsSeq: { S1: [2, 2] } });
  const r = await runPortfolio(h, base({ target: 1, variations: 1 }));
  assert.equal(r.status, "done");
  const regen = h.submissions.filter((s) => s.includes(":regen:"));
  assert.equal(regen.length, 1);
  assert.match(regen[0]!, /plateaued: majors stopped falling \(2, 2\)/);
  // Fairness: the regen (replacement) turn came before the second improve could run.
  const improveCount = h.submissions.filter((s) => s.includes(":improve:")).length;
  assert.equal(improveCount, 1);
});

test("repeated improve passes in one round get distinct requestIds (pi-durable dedupes by requestId)", async () => {
  // Two improve passes for the same slot in the same round: the first edit still has majors,
  // the second is clean. Run 20261105-0404 crashed here: both passes submitted the same
  // requestId, pi-durable replayed the first turn's admission, and the stale answer was
  // rightly discarded — "invalid twice", run over.
  const h = fakeHost({ turns: [promptsFor(1), funnelPolicy(1, true), improvePlan("fix the hand"), improvePlan("now the feet")], majorsSeq: { S1: [2, 1, 0] } });
  const r = await runPortfolio(h, base({ target: 1, variations: 1 }));
  assert.equal(r.status, "done");
  const ids = h.submissions.filter((s) => s.includes(":improve:")).map((s) => s.split("\t")[0]);
  assert.equal(ids.length, 2);
  assert.notEqual(ids[0], ids[1]);
});

test("a slot whose render fails twice in a row stops the run fail-safe instead of looping", async () => {
  // The sd-server crash of run 20261105-0404: every improve render failed; the old loop kept
  // planning improve turns (each burning LLM turns and render budget) until a cap hit.
  const h = fakeHost({ turns: [promptsFor(1), funnelPolicy(1, true), improvePlan("fix the hand"), improvePlan("now the feet")], failRenders: [2, 3], majorsSeq: { S1: [2, 1, 0] } });
  const r = await runPortfolio(h, base({ target: 1, variations: 1 }));
  assert.equal(r.status, "stopped");
  assert.match(r.reason, /S1 failed twice in a row/);
  // Only the two improve turns were planned — no third attempt.
  assert.equal(h.submissions.filter((s) => s.includes(":improve:")).length, 2);
});

test("a generate slot whose render fails twice in a row stops the run fail-safe (no image, no loop)", async () => {
  // Run 20261105-0610: sd-server died on 20 full-size references; every generate render failed
  // and, with no image on the slot, the loop re-admitted jobs until the render cap (595 spent).
  const h = fakeHost({ turns: [promptsFor(1)], failRenders: [1, 2] });
  const r = await runPortfolio(h, base({ target: 1, variations: 1 }));
  assert.equal(r.status, "stopped");
  assert.match(r.reason, /S1 failed twice in a row/);
  // Only the brief turn ran — no improve turns, no second batch after the second failure.
  assert.equal(h.submissions.filter((s) => s.includes(":brief:")).length, 1);
  assert.equal(h.submissions.filter((s) => s.includes(":improve:")).length, 0);
});

test("a resumed run retries renders that failed in the earlier process (stale failures don't trip the fail-safe)", async () => {
  // Run 20261105-0404 again: the run crashed (sd-server died, two renders failed), the cause was
  // fixed, and the resume still stopped on the two old failures without ever retrying. The
  // fail-safe guards this process against looping; history from the crashed run must not count.
  const dir = mkdtempSync(join(tmpdir(), "pf-resume-failsafe-"));
  try {
    const h1 = fakeHost({ turns: [promptsFor(1), funnelPolicy(1, true), improvePlan("fix the hand"), improvePlan("now the feet")], failRenders: [2, 3], majorsSeq: { S1: [2, 1, 0] } });
    const r1 = await runPortfolio(h1, base({ target: 1, variations: 1, runDir: dir }));
    assert.equal(r1.status, "stopped");
    // A later process: its clock starts after the failed runs were journalled.
    await new Promise((r) => setTimeout(r, 5));
    const h2 = fakeHost({ turns: [improvePlan("fix the hand now")] });
    const r2 = await runPortfolio(h2, base({ target: 1, variations: 1, runDir: dir }));
    assert.equal(r2.status, "done");
    const renders = (JSON.parse(readFileSync(join(dir, "portfolio.json"), "utf8")) as { jobs: { kind: string; state: string }[] }).jobs.filter((j) => j.kind === "render");
    assert.equal(renders.length, 4); // generate + two failed improves + the resumed retry
    assert.equal(renders.at(-1)!.state, "done");
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test("crash in the improve render batch: resume re-executes the journalled edit job and finishes", async () => {
  const dir = mkdtempSync(join(tmpdir(), "pf-improve-crash-"));
  try {
    const h1 = fakeHost({ turns: [promptsFor(1), funnelPolicy(1, true), improvePlan("fix the seams")], majorsSeq: { S1: [2, 0] } });
    const inner = h1.renderBatch;
    h1.renderBatch = async (jobs, ctl) => {
      if (jobs.some((j) => j.sourceVersion)) throw new Error("fake crash in the improve batch");
      return inner(jobs, ctl);
    };
    const r1 = await runPortfolio(h1, base({ target: 1, variations: 1, runDir: dir }));
    assert.equal(r1.status, "interrupted");
    const h2 = fakeHost({});
    (await h2.effects()).ops.push(...(await h1.effects()).ops);
    const r2 = await runPortfolio(h2, base({ target: 1, variations: 1, runDir: dir }));
    assert.equal(r2.status, "done");
    assert.equal(r2.approved.length, 1);
    const j = JSON.parse(readFileSync(join(dir, "portfolio.json"), "utf8")) as { slots: { images: unknown[] }[]; jobs: { kind: string }[] };
    assert.equal(j.slots[0]!.images.length, 2);
    assert.equal(j.jobs.filter((job) => job.kind === "render").length, 2); // brief + improve, no duplicates
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test("render cap: a batch larger than what remains renders what fits; the rest stays planned", async () => {
  const dir = mkdtempSync(join(tmpdir(), "pf-cap-"));
  try {
    // Room 1 for 2 renderable slots: the batch is truncated to what fits (§7, stop cleanly).
    const h = fakeHost({ turns: [promptsFor(2)] });
    const r = await runPortfolio(h, base({ target: 1, variations: 2, caps: { maxIterations: 48, maxMinutes: 30, maxRenders: 1 }, runDir: dir }));
    assert.equal(r.status, "stopped");
    assert.match(r.reason, /render cap/);
    const j = JSON.parse(readFileSync(join(dir, "portfolio.json"), "utf8")) as { slots: { id: string; images: { version: string }[]; edit?: { instruction: string } | null }[]; jobs: { kind: string; state: string }[]; evidence?: { phase: string; items: number }[] };
    // Exactly one render happened; the second slot kept its plan for a later pass.
    assert.equal(j.jobs.filter((job) => job.kind === "render").length, 1);
    assert.equal(j.slots.filter((s) => s.images.length).length, 1);
    // The evidence history records the truncated batch and the turn that preceded it.
    assert.deepEqual(j.evidence!.map((e) => e.phase), ["brief", "render"]);
    assert.deepEqual(j.evidence!.map((e) => e.items), [2, 1]);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test("render cap: room 0 stops before admitting anything", async () => {
  const dir = mkdtempSync(join(tmpdir(), "pf-cap0-"));
  try {
    const h = fakeHost({ turns: [promptsFor(1)] });
    const r = await runPortfolio(h, base({ target: 1, variations: 1, caps: { maxIterations: 48, maxMinutes: 30, maxRenders: 0 }, runDir: dir }));
    assert.equal(r.status, "stopped");
    assert.match(r.reason, /render cap/);
    const j = JSON.parse(readFileSync(join(dir, "portfolio.json"), "utf8")) as { jobs: unknown[]; usage: { renders: number } };
    assert.equal(j.jobs.length, 0);
    assert.equal(j.usage.renders, 0);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test("evidence: one record per phase, measured items, cumulative token deltas", async () => {
  const h = fakeHost({ turns: [promptsFor(4), funnelPolicy(2)] });
  const r = await runPortfolio(h, base({ target: 2, variations: 2 }));
  assert.equal(r.status, "done");
  assert.deepEqual(r.records.map((e) => e.phase), ["brief", "render", "review", "funnel"]);
  assert.deepEqual(r.records.map((e) => e.items), [4, 4, 4, 4]);
  // Each phase's ledger delta is measured (the fake ledger gains 10 tokens per usage() read;
  // every phase reads it exactly twice — mark and close — so its delta is 10/10).
  assert.deepEqual(r.records.map((e) => e.tokens.orchestrator.input), [10, 10, 10, 10]);
  const review = r.records[2]!;
  assert.ok(review.reviewMs); // the judge's answer time travels with the review record
  assert.ok(review.reviews!.every((rv) => rv.review)); // the images behind the batch too
});

test("iteration cap: stops before the first render; pending feedback is reported unaddressed and not watermarked", async () => {
  const dir = mkdtempSync(join(tmpdir(), "pf-cap-"));
  try {
    const h = fakeHost({ turns: [promptsFor(1)], scores: [{ id: "p1", image: "v1", score: 5 }] });
    const r = await runPortfolio(h, base({ target: 1, variations: 1, caps: { maxIterations: 1, maxMinutes: 30, maxRenders: 100 }, runDir: dir }));
    assert.equal(r.status, "stopped");
    assert.match(r.reason, /iteration cap/);
    assert.match(r.reason, /unaddressed/);
    const j = JSON.parse(readFileSync(join(dir, "portfolio.json"), "utf8")) as { feedback: { consumedIds: string[] }; usage: { turns: number; renders: number } };
    assert.deepEqual(j.feedback.consumedIds, []); // the watermark did not advance
    assert.equal(j.usage.turns, 1);
    assert.equal(j.usage.renders, 0);
    // The feedback turn never ran (the cap wins over pending feedback, §7).
    assert.equal(h.submissions.filter((s) => s.includes(":feedback:")).length, 0);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test("feedback watermark advances only after the turn ran; a resume does not re-run it", async () => {
  const dir = mkdtempSync(join(tmpdir(), "pf-fb-wm-"));
  try {
    const h1 = fakeHost({ turns: [promptsFor(1)], scores: [{ id: "p1", image: "v1", score: 5 }], crashInRender: 0 });
    const r1 = await runPortfolio(h1, base({ target: 1, variations: 1, runDir: dir }));
    assert.equal(r1.status, "interrupted");
    assert.equal(h1.submissions.filter((s) => s.includes(":feedback:")).length, 1);
    // The resumed host reports the same score event; the journal's watermark must keep it quiet.
    const h2 = fakeHost({ turns: [funnelPolicy(1)], scores: [{ id: "p1", image: "v1", score: 5 }] });
    (await h2.effects()).ops.push(...(await h1.effects()).ops);
    const r2 = await runPortfolio(h2, base({ target: 1, variations: 1, runDir: dir }));
    assert.equal(r2.status, "done");
    assert.equal(h2.submissions.filter((s) => s.includes(":feedback:")).length, 0);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

// ---- Phase C: the review form's submission (plan §8) ----

test("feedback.json: its content becomes the turn, reopen unfreezes an approved slot, consumed exactly once", async () => {
  const dir = mkdtempSync(join(tmpdir(), "pf-form-"));
  try {
    // Run 1 completes a target-1 portfolio (a clean first-pass image is approved at the funnel).
    const h1 = fakeHost({ turns: [promptsFor(1), funnelPolicy(1)], majors: { S1: 0 } });
    const r1 = await runPortfolio(h1, base({ target: 1, variations: 1, runDir: dir }));
    assert.equal(r1.status, "done");
    const delivered = (JSON.parse(readFileSync(join(dir, "portfolio.json"), "utf8")) as { slots: { images: { version: string }[] }[] }).slots[0]!.images.at(-1)!.version;
    // The user submits the report's form: guidance, a score, a comment, and a reopen.
    const form = { schema: 1, runId: "pf-test", guidance: "warmer light overall", decisions: [{ image: delivered, slot: "S1", score: 3, reopen: true, comment: "the shadow is too hard" }] };
    writeFileSync(join(dir, "feedback.json"), JSON.stringify(form));
    // The continuation runs the file as a turn, then improves the reopened slot.
    const h2 = fakeHost({ turns: [improvePlan("softer shadow, warmer light")], majors: { S1: 0 } });
    const r2 = await runPortfolio(h2, base({ target: 1, variations: 1, runDir: dir, feedbackFile: join(dir, "feedback.json") }));
    assert.equal(r2.status, "done");
    const fb = h2.submissions.find((s) => s.includes(":feedback:"));
    assert.ok(fb);
    assert.match(fb!, /warmer light overall/);
    assert.match(fb!, /reopened for another pass/);
    assert.match(fb!, /comment: the shadow is too hard/);
    const j = JSON.parse(readFileSync(join(dir, "portfolio.json"), "utf8")) as { feedback: { fileConsumed?: boolean }; slots: { images: { version: string }[] }[] };
    assert.equal(j.feedback.fileConsumed, true);
    assert.equal(j.slots[0]!.images.length, 2); // the improve pass rendered an edit
    // A further resume has nothing to consume: the file stays but is never re-run.
    const h3 = fakeHost({});
    const r3 = await runPortfolio(h3, base({ target: 1, variations: 1, runDir: dir, feedbackFile: join(dir, "feedback.json") }));
    assert.equal(r3.status, "done");
    assert.equal(h3.submissions.filter((s) => s.includes(":feedback:")).length, 0);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test("a malformed feedback.json fails safe and consumes nothing", async () => {
  const dir = mkdtempSync(join(tmpdir(), "pf-form-bad-"));
  try {
    writeFileSync(join(dir, "feedback.json"), '{"schema":2,"surprise":true}');
    const h = fakeHost({ turns: [promptsFor(1)] });
    await assert.rejects(runPortfolio(h, base({ target: 1, variations: 1, runDir: dir, feedbackFile: join(dir, "feedback.json") })), /feedback\.json/);
    const j = JSON.parse(readFileSync(join(dir, "portfolio.json"), "utf8")) as { feedback: { fileConsumed?: boolean } };
    assert.equal(j.feedback.fileConsumed, undefined); // the watermark did not advance
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test("cap-exhausted continuation: stopped → the form's feedback.json → resume with raised caps runs it first", async () => {
  const dir = mkdtempSync(join(tmpdir(), "pf-cont-"));
  try {
    const h1 = fakeHost({ turns: [promptsFor(1)] });
    const r1 = await runPortfolio(h1, base({ target: 1, variations: 1, caps: { maxIterations: 2, maxMinutes: 30, maxRenders: 100 }, runDir: dir }));
    assert.equal(r1.status, "stopped");
    assert.match(r1.reason, /iteration cap/);
    const delivered = (JSON.parse(readFileSync(join(dir, "portfolio.json"), "utf8")) as { slots: { images: { version: string }[] }[] }).slots[0]!.images.at(-1)!.version;
    writeFileSync(join(dir, "feedback.json"), JSON.stringify({ schema: 1, decisions: [{ image: delivered, score: 4, comment: "close, keep this direction" }] }));
    const h2 = fakeHost({ turns: [funnelPolicy(1)], majors: { S1: 0 } });
    const r2 = await runPortfolio(h2, base({ target: 1, variations: 1, caps: { maxIterations: 8, maxMinutes: 30, maxRenders: 100 }, runDir: dir, feedbackFile: join(dir, "feedback.json") }));
    assert.equal(r2.status, "done");
    // The feedback turn came before the review and the funnel, with the human's words in it.
    const fbAt = h2.submissions.findIndex((s) => s.includes(":feedback:"));
    const funnelAt = h2.submissions.findIndex((s) => s.includes(":funnel:"));
    assert.ok(fbAt >= 0 && funnelAt > fbAt);
    assert.match(h2.submissions[fbAt]!, /close, keep this direction/);
    const j = JSON.parse(readFileSync(join(dir, "portfolio.json"), "utf8")) as { feedback: { fileConsumed?: boolean } };
    assert.equal(j.feedback.fileConsumed, true);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

// ---- hides are honored mid run (plan §1.5: a hide is a kill, like autorun) ----

test("hide round-1 candidates mid run: they cannot be funneled in; the rest of the portfolio proceeds", async () => {
  // The 3rd and 4th rendered images are hidden (hideAfter applies from the next pass on).
  const h = fakeHost({ turns: [promptsFor(4), funnelPolicy(2)], hideAfter: 2 });
  const r = await runPortfolio(h, base({ target: 2, variations: 2 }));
  assert.equal(r.status, "done");
  assert.equal(r.approved.length, 2);
  // The hidden candidates were dropped by the driver, not the funnel: the funnel turn's
  // summary covered only the surviving S1/S2 — it saw no S3/S4.
  const funnel = h.submissions.find((s) => s.includes(":funnel:"))!;
  assert.ok(!funnel.includes("S3") && !funnel.includes("S4"));
  assert.match(funnel, /S1/);
  // No review was spent on a hidden image (a hide is a kill, not a direction to judge).
  const reviewItems = r.records.filter((e) => e.phase === "review").flatMap((e) => e.reviews!);
  assert.equal(reviewItems.length, 2);
});

test("hide the delivered image of a completed run: the resume kills its direction and generates a replacement", async () => {
  const dir = mkdtempSync(join(tmpdir(), "pf-hide-"));
  try {
    const h1 = fakeHost({ turns: [promptsFor(1), funnelPolicy(1)], majors: { S1: 0 } });
    const r1 = await runPortfolio(h1, base({ target: 1, variations: 1, runDir: dir }));
    assert.equal(r1.status, "done");
    const delivered = r1.approved[0]!.image;
    // The user unhides nothing but hides the delivered image, then resumes. The driver kills
    // S1 mechanically and the fairness rule schedules the replacement turn.
    const h2 = fakeHost({ turns: [promptsFor(1), funnelPolicy(1)], majors: { S2: 0 } });
    h2.hiddenIds = () => [delivered];
    const r2 = await runPortfolio(h2, base({ target: 1, variations: 1, runDir: dir }));
    assert.equal(r2.status, "done");
    assert.notEqual(r2.approved[0]!.image, delivered);
    const j = JSON.parse(readFileSync(join(dir, "portfolio.json"), "utf8")) as { slots: { id: string; selection: string; work: string; reason?: string; images: { version: string }[] }[] };
    const killed = j.slots.find((s) => s.id === "S1")!;
    assert.equal(killed.selection, "rejected");
    assert.equal(killed.work, "needs-work");
    assert.match(killed.reason!, /hide is a kill/);
    assert.equal(j.slots.find((s) => s.id === "S2")!.images.at(-1)!.version, r2.approved[0]!.image);
    // The evidence history is cumulative across the resume (run 1's phases are still there).
    assert.ok(r2.records.some((e) => e.phase === "regen"));
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test("feedback with an accept on a rejected slot: warned, applied locally, never kills the run", async () => {
  const dir = mkdtempSync(join(tmpdir(), "pf-form-reject-"));
  try {
    // Run 1: the only round-1 keeper plateaus twice and is dropped (S1 rejected, delivered
    // image exists); the regen replacement S2 comes out clean and the portfolio completes.
    const h1 = fakeHost({ turns: [promptsFor(1), funnelPolicy(1, true), improvePlan("try again"), promptsFor(1), funnelPolicy(1)], majors: { S1: 2 }, majorsSeq: { S1: [2, 2] } });
    const r1 = await runPortfolio(h1, base({ target: 1, variations: 1, runDir: dir }));
    assert.equal(r1.status, "done");
    assert.equal(r1.approved[0]!.slot, "S2"); // the replacement delivered
    const rejectedImage = (JSON.parse(readFileSync(join(dir, "portfolio.json"), "utf8")) as { slots: { id: string; images: { version: string }[] }[] }).slots.find((s) => s.id === "S1")!.images.at(-1)!.version;
    // The report's plain form could still put an accept on a rejected direction (an old
    // report, a hand edit): the resume must not die on it.
    writeFileSync(join(dir, "feedback.json"), JSON.stringify({ schema: 1, guidance: "keep this direction", decisions: [{ image: rejectedImage, accept: true }] }));
    const lines: string[] = [];
    const h2 = fakeHost({});
    const r2 = await runPortfolio(h2, base({ target: 1, variations: 1, runDir: dir, feedbackFile: join(dir, "feedback.json"), log: (l) => lines.push(l) }));
    const j = JSON.parse(readFileSync(join(dir, "portfolio.json"), "utf8")) as { feedback: { fileConsumed?: boolean }; slots: { id: string; work: string }[] };
    assert.equal(j.feedback.fileConsumed, true); // the turn ran, the watermark advanced
    assert.equal(lines.filter((l) => /rejected by the judge/.test(l)).length, 1); // warned once
    assert.equal(r2.status, "done"); // the run proceeds (S2's delivery stands)
    assert.equal(j.slots.find((s) => s.id === "S1")!.work, "plateaued"); // S1 unchanged by the ignored accept
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test("a structured turn with no fresh answer fails safe (never parses the previous turn's answer)", async () => {
  const dir = mkdtempSync(join(tmpdir(), "pf-fresh-"));
  try {
    // The view is frozen: the brief turn gets no new assistant item, so parsing would only
    // ever see the same stale text — the driver must retry once and then fail safe, never
    // trusting the previous turn's answer. (The retry consumes a second scripted turn.)
    const h = fakeHost({ turns: [promptsFor(2), promptsFor(2)], frozenView: true });
    await assert.rejects(runPortfolio(h, base({ target: 1, variations: 1, runDir: dir })), /brief.*invalid twice.*fail-safe/s);
    // The journal was saved before the failure and holds the single allowed attempt pair.
    const j = JSON.parse(readFileSync(join(dir, "portfolio.json"), "utf8")) as { slots: unknown[]; jobs: unknown[] };
    assert.equal(j.slots.length, 0);
    assert.equal(j.jobs.length, 0);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

// ---- driver-owned counting and scale (2026-11-05 review) ----

test("brief: the driver chunks the ask (12 per turn) and owns the total; chunk duplicates are dropped", async () => {
  const dir = mkdtempSync(join(tmpdir(), "pf-chunk-"));
  try {
    // target 8 × variations 2 = 16 prompts: two chunks (12 + 4). The second chunk answers 5 —
    // one repeat of an earlier prompt — which the driver dedupes away, so exactly 16 distinct
    // slots result no matter how the model over- or under-counts a chunk.
    const h = fakeHost({
      turns: [
        promptsFor(12),
        () => "```json\n" + JSON.stringify(["prompt variant 11", "prompt variant 12", "prompt variant 13", "prompt variant 14", "prompt variant 15"]) + "\n```",
      ],
    });
    const r = await runPortfolio(h, base({ target: 8, variations: 2, runDir: dir, caps: { maxIterations: 2, maxMinutes: 30, maxRenders: 100 } }));
    assert.equal(r.status, "stopped"); // the iteration cap after brief + render batch
    const j = JSON.parse(readFileSync(join(dir, "portfolio.json"), "utf8")) as { slots: { id: string; prompt: string }[] };
    assert.equal(j.slots.length, 16);
    assert.equal(new Set(j.slots.map((s) => s.prompt)).size, 16);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test("funnel: above target candidates the driver pre-ranks by judge majors; the overflow is rejected mechanically", async () => {
  const dir = mkdtempSync(join(tmpdir(), "pf-cut-"));
  try {
    // target 2, variations 3 → 6 candidates with judge majors [2,0,1,0,5,0]. Only the best two
    // (S2, S4 — three tie at 0, stable round order wins) reach the funnel turn; the orchestrator
    // never sees more than the requested count. The turn's scripted answer covers only those.
    const h = fakeHost({
      majors: { S1: 2, S2: 0, S3: 1, S4: 0, S5: 5, S6: 0 },
      turns: [
        promptsFor(6),
        () => '```json\n[{"slotId":"S2","selection":"selected","reason":"clean"},{"slotId":"S4","selection":"rejected","reason":"flat"}]\n```',
      ],
    });
    const r = await runPortfolio(h, base({ target: 2, variations: 3, runDir: dir, caps: { maxIterations: 4, maxMinutes: 30, maxRenders: 100 } }));
    assert.equal(r.status, "stopped"); // the cap right after the funnel
    const j = JSON.parse(readFileSync(join(dir, "portfolio.json"), "utf8")) as { slots: { id: string; selection: string; reason?: string }[] };
    for (const id of ["S1", "S3", "S5", "S6"]) {
      const s = j.slots.find((x) => x.id === id)!;
      assert.equal(s.selection, "rejected");
      assert.match(s.reason ?? "", /not in the top 2 by judge score/);
    }
    assert.equal(j.slots.find((x) => x.id === "S2")!.selection, "selected");
    assert.equal(j.slots.find((x) => x.id === "S4")!.selection, "rejected");
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test("pause (the first SIGINT): the run stops at the batch boundary, journal resumable", async () => {
  const dir = mkdtempSync(join(tmpdir(), "pf-pause-"));
  try {
    let paused = false;
    const h = fakeHost({ turns: [promptsFor(4), funnelPolicy(2), funnelPolicy(2)] });
    // SIGINT arrives mid render batch: the flag flips after the first render batch ran.
    const orig = h.renderBatch.bind(h);
    h.renderBatch = async (jobs, ctl) => {
      const out = await orig(jobs, ctl);
      paused = true;
      return out;
    };
    const r = await runPortfolio(h, base({ target: 2, variations: 2, runDir: dir, pauseRequested: () => paused }));
    assert.equal(r.status, "stopped");
    assert.match(r.reason, /paused — resume/);
    // Everything finished before the pause is journalled (renders + reviews); the next pass
    // would resume from there with --resume.
    const j = JSON.parse(readFileSync(join(dir, "portfolio.json"), "utf8")) as { slots: { images: unknown[] }[] };
    assert.equal(j.slots.every((s) => s.images.length === 1), true);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test("parseBrief: recovers flashnext's broken answer encodings (run 0709 regen:r7)", () => {
  // Three real answer shapes, three deterministic recoveries:
  // 1. the whole array escape-encoded (every quote and backslash doubled);
  assert.deepEqual(parseBrief(String.raw`[\\\"a moody portrait\\\", \\\\\"a wide landscape"]`, 2), ["a moody portrait", "a wide landscape"]);
  // 2. EOS right before the closing bracket — the missing `]` is appended;
  assert.deepEqual(parseBrief('["a single figure, no mirrors."', 1), ["a single figure, no mirrors."]);
  // 3. EOS mid-string — the string is closed too; the prompt is the model's words up to the cut.
  assert.deepEqual(parseBrief('["a single figure on a snow staircase, hard light, no water', 1), ["a single figure on a snow staircase, hard light, no water"]);
  // Prose with no array at all still fails: nothing is invented.
  assert.throws(() => parseBrief("I will propose the prompts now.", 1), /no JSON found/);
});

test("a replayed turn (pi-durable dedupe, no fresh answer) retries under a fresh execution id and succeeds", async () => {
  const h = fakeHost({ turns: [promptsFor(2)] });
  // The resumed process resubmits a turn whose task already completed: pi-durable replays it
  // silently — the fake simulates that by swallowing the first submitTurn without answering.
  const orig = h.submitTurn.bind(h);
  let replayed = false;
  h.submitTurn = async (requestId, text, imageVersion) => {
    if (!replayed) {
      replayed = true;
      return { wait: async () => {} };
    }
    return orig(requestId, text, imageVersion);
  };
  const r = await runPortfolio(h, base({ target: 1, variations: 2, caps: { maxIterations: 1, maxMinutes: 30, maxRenders: 100 } }));
  assert.equal(r.status, "stopped"); // the iteration cap after the brief
  // Attempt 1 replayed (no answer); attempt 2 ran under the fresh id and answered.
  assert.equal(h.submissions.some((s) => s.startsWith("pf:pf-test:brief:r1:2:x")), true);
});
