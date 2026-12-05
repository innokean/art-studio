/** The report's portfolio table and review form (plan 2026-11-04 §8, Phase C): the journal's
 * state is rendered as a table; the form serialises to exactly the schema the driver validates
 * (parseFeedbackFile). The page must work with no server (python3 -m http.server on the folder). */
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import assert from "node:assert/strict";
import { renderReport, writeReport, type PortfolioReport } from "./report.ts";
import type { StudioState } from "./store.ts";

const state = {
  versions: [
    { sha: "sha-a", width: 64, height: 64, name: "op1·1", opId: "op1", id: "v1", createdAt: "" },
    { sha: "sha-b", width: 64, height: 64, name: "op2·1", opId: "op2", id: "v2", parent: "v1", createdAt: "" },
  ],
  ops: [],
  preferenceEvents: [{ id: "p1", image: "v2", score: 4 }],
} as unknown as StudioState;

const portfolio: PortfolioReport = {
  target: 1,
  round: 2,
  slots: [
    {
      id: "S1",
      prompt: 'a red cube <script>alert("xss")</script>',
      selection: "selected",
      work: "approved",
      images: [
        { version: "v1", review: { state: "valid", parsed: { defects: [{ where: "w", problem: "p", severity: "major" }], verdict: "good bones" } } },
        { version: "v2", review: { state: "valid", parsed: { defects: [], verdict: "clean" } } },
      ],
    },
  ],
};

const page = (p?: PortfolioReport, feedbackPath?: string) => renderReport({ run: { runId: "r1", instruction: "a red cube", status: "done", reason: "1 approved image(s)" }, state, ...(p ? { portfolio: p, ...(feedbackPath ? { feedbackPath } : {}) } : {}) });

test("the review table shows slot, status, delivered over alternatives, judge verdict and the score input", () => {
  const html = page(portfolio, "/runs/r1/feedback.json");
  assert.match(html, /<h2>Review the delivered portfolio<\/h2>/);
  assert.match(html, /S1/);
  assert.match(html, /approved/);
  assert.match(html, /0 major, 0 minor — clean/); // the delivered image's review
  assert.match(html, /v2 · delivered/); // stacked figures, delivered on top…
  assert.match(html, /v1 · alternative/); // …the alternative beneath it
  assert.match(html, /<option value="4" selected>/); // the preference event's score preselected
  // Thumbnails resolve through the store's assets, relatively (no server), and open in a popup window.
  assert.match(html, /studio\/assets\/sha-b\.png/);
  assert.match(html, /window\.open\(this\.href, 'image-preview'/);
});

test("the review form serialises exactly the driver's feedback.json schema", () => {
  const html = page(portfolio, "/runs/r1/feedback.json");
  // The destination path and the resume command are shown verbatim.
  assert.match(html, /\/runs\/r1\/feedback\.json/);
  assert.match(html, /studio-run --resume/);
  // One row per slot with an image: score 1-5, accept (needs-work) or reopen (approved), comment.
  assert.match(html, /data-image="v2" data-slot="S1"/);
  assert.match(html, /class="reopen"/); // the slot is approved → reopen, not accept
  assert.doesNotMatch(html, /class="accept"/);
  assert.match(html, /fb-guidance/);
  // The inline serialiser produces the schema the driver validates.
  assert.match(html, /schema: 1/);
  assert.match(html, /a\.download = "feedback\.json"/);
});

test("the form only renders with a journal and a destination; escaping holds", () => {
  assert.doesNotMatch(page(), /fb-submit/); // no journal → no form
  const html = page(portfolio, "/runs/r1/feedback.json");
  assert.doesNotMatch(html, /<script>alert/); // the prompt is escaped everywhere
  assert.match(html, /&lt;script&gt;/);
});

test("a judge-rejected slot gets no accept and no reopen — its score and comment still steer", () => {
  const withRejected: PortfolioReport = {
    target: 1,
    round: 2,
    slots: [
      { id: "S1", prompt: "p", selection: "selected", work: "needs-work", images: [{ version: "v1" }] },
      { id: "S2", prompt: "q", selection: "rejected", work: "plateaued", reason: "plateaued", images: [{ version: "v2", review: { state: "valid", parsed: { defects: [], verdict: "clean but off" } } }] },
    ],
  };
  const html = page(withRejected, "/runs/r1/feedback.json");
  // S1 (needs-work) offers accept; S2 (rejected) offers neither accept nor reopen.
  assert.match(html, /class="accept"/);
  assert.equal([...html.matchAll(/class="accept"/g)].length, 1);
  assert.equal([...html.matchAll(/class="reopen"/g)].length, 0);
  assert.match(html, /judge-rejected/);
});

test("a portfolio journal's evidence history drives the iteration table (the batching proof)", () => {
  const dir = mkdtempSync(join(tmpdir(), "report-ev-"));
  try {
    const journal = {
      target: 1,
      round: 2,
      evidence: [
        { phase: "brief", round: 1, items: 2, ms: 100, swaps: 0, tokens: { orchestrator: { input: 1200, output: 900 }, judge: { input: 0, output: 0 }, side: { input: 0, output: 0 } } },
        { phase: "render", round: 1, items: 2, ms: 40_000, swaps: 1, tokens: { orchestrator: { input: 0, output: 0 }, judge: { input: 0, output: 0 }, side: { input: 0, output: 0 } } },
        { phase: "review", round: 1, items: 2, ms: 5_000, swaps: 0, tokens: { orchestrator: { input: 0, output: 0 }, judge: { input: 800, output: 300 }, side: { input: 0, output: 0 } }, reviewMs: 4_000, reviews: [{ image: "v1", ms: 2_000, review: { defects: [], verdict: "clean" } }] },
      ],
      slots: [
        { id: "S1", prompt: "a cube", selection: "selected", work: "approved", images: [{ version: "v1", review: { state: "valid", ms: 2_000, parsed: { defects: [], verdict: "clean" } } }] },
      ],
    };
    writeFileSync(join(dir, "portfolio.json"), JSON.stringify(journal));
    writeReport(dir, state);
    const html = readFileSync(join(dir, "report.html"), "utf8");
    // The phases are rows with their measured items and swaps; the review verdict rode along.
    assert.match(html, /<td>brief<\/td>/);
    assert.match(html, /<td>render<\/td>/);
    assert.match(html, /<td>review<\/td>/);
    assert.match(html, /studio\/assets\/sha-a\.png/); // thumbs resolve
    // The render batch: one row for 2 items and 40 s (one lease, no swap per image).
    const row = /<tr>\s*<td>2<\/td>\s*<td>2<\/td>\s*<td>40\.0 s<\/td>/.exec(html);
    assert.ok(row);
    assert.match(html, /clean/); // the gallery card shows the delivered image's verdict
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});
