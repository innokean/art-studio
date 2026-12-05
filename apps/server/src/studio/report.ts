/**
 * Static run report (plan §11 Phase 5): report.html in the run folder, written from run.json
 * and the run's studio store. It must work with no server: images are referenced by their
 * relative path under the run folder (`studio/assets/<sha>.png`).
 */
import { existsSync, readFileSync, writeFileSync } from "node:fs";
import { basename, join } from "node:path";
import type { StudioState } from "./store.ts";

/** Everything report.html needs: run.json plus the run's studio state. `portfolio` (the
 * journal, plan §8) adds the portfolio table and the review form; `feedbackPath` is the exact
 * destination the form tells the user to save the download into. */
interface ReportInput {
  run: {
    runId?: string;
    instruction?: string;
    status?: string;
    reason?: string;
    iterations?: unknown[];
  };
  state: StudioState;
  portfolio?: PortfolioReport;
  feedbackPath?: string;
}

const esc = (s: unknown) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]!);

interface IterationLike {
  n: number;
  startedAt?: string;
  feedback?: string;
  ops?: { id: string; kind: string; model: string; status: string; renderMs?: number; error?: string }[];
  /** Evidence phase rows (portfolio journals) carry an item/batch count directly. */
  items?: number;
  reviews?: { image: string; ms?: number; review?: { defects?: { severity: string }[] } }[];
  renderMs?: number;
  judgeMs?: number;
  swaps?: number;
  tokens?: Record<"orchestrator" | "judge" | "side", { input?: number; output?: number }>;
  majors?: number;
  minors?: number;
  stateLine?: { verdict: string; image?: string; reason?: string } | null;
  decision?: { stop: boolean; reason: string };
}

/** The portfolio journal as the report reads it (plan §8): the table's rows and the review
 * form's rows. Only what renderReport needs; the journal is the source of truth. */
export interface PortfolioReport {
  target: number;
  round: number;
  slots: {
    id: string;
    prompt: string;
    selection: string;
    work: string;
    reason?: string;
    images: { version: string; review?: { state: string; parsed?: { defects?: { severity: string; where?: string; problem?: string }[]; verdict?: string } } }[];
  }[];
}

/** The review form's row set: one row per slot that has a delivered (latest) image. */
function formRows(p: PortfolioReport) {
  return p.slots.filter((s) => s.images.length > 0);
}

/** The portfolio review (plan §8): the journal's table and the review form are one table —
 * plain HTML + a little inline JS, no server. Submitting downloads feedback.json — the user
 * saves it into the run folder and continues the run with `studio-run --resume <dir>`. The
 * driver validates the file and consumes it once. */
function portfolioReview(p: PortfolioReport, runId: string, feedbackPath: string, scores: Map<string, number>, asset: (version: string) => string | null): string {
  const rows = formRows(p)
    .map((s) => {
      const delivered = s.images.at(-1);
      const alts = s.images.slice(0, -1);
      const review = delivered?.review;
      const judge = !review
        ? "unreviewed"
        : review.state === "valid"
          ? (() => {
              const defects = review.parsed?.defects ?? [];
              const majors = defects.filter((d) => d.severity === "major").length;
              const minors = defects.filter((d) => d.severity === "minor").length;
              return `${majors} major, ${minors} minor — ${esc(review.parsed?.verdict ?? "")}`;
            })()
          : esc(review.state);
      // Clickable: opens the full-size PNG in its own popup window (a shared window per
      // report, so repeated clicks don't multiply tabs). Falls back to a normal link.
      const thumb = (v: string, label: string) => {
        const src = asset(v);
        const img = src ? `<a href="${src}" onclick="window.open(this.href, 'image-preview', 'popup=true,width=960,height=960'); return false;"><img loading="lazy" src="${src}" alt="${esc(v)}"></a>` : esc(v);
        return `<figure class="cell">${img}<figcaption>${esc(v)} · ${label}</figcaption></figure>`;
      };
      const decision = s.work === "approved"
        ? `<label><input type="checkbox" class="reopen"> reopen (another pass)</label>`
        : s.selection !== "rejected"
          ? `<label><input type="checkbox" class="accept"> accept as delivered</label>`
          : `<span class="name" title="the judge rejected this direction; the score/comment still steer the run">judge-rejected</span>`;
      const score = delivered ? scores.get(delivered.version) : undefined;
      return `<tr class="fb-row" data-image="${esc(delivered!.version)}" data-slot="${esc(s.id)}">
  <td><strong>${esc(s.id)}</strong><br><span class="name">${esc(s.selection)}</span></td>
  <td>${esc(s.work)}${s.reason ? `<br><span class="reason">${esc(s.reason)}</span>` : ""}</td>
  <td class="images">${delivered ? thumb(delivered.version, "delivered") + alts.map((i) => thumb(i.version, "alternative")).join("") : "—"}</td>
  <td class="prompt">${esc(s.prompt)}</td>
  <td class="reason">${judge}</td>
  <td class="decision">${decision}</td>
  <td><select name="score-${esc(s.id)}"><option value="">—</option>${[1, 2, 3, 4, 5].map((n) => `<option value="${n}"${score === n ? " selected" : ""}>${n}</option>`).join("")}</select></td>
  <td><textarea class="comment" rows="1" placeholder="comment (optional)"></textarea></td>
</tr>`;
    })
    .join("\n");
  return `<h2>Review the delivered portfolio</h2>
<p class="meta">Score each image (1–5), tick what applies, comment, and add any overall guidance below. Submitting downloads <code>feedback.json</code> — save it into <code>${esc(feedbackPath)}</code>, then continue the run with <code>studio-run --resume ${esc(feedbackPath.replace(/\/feedback\.json$/, ""))}</code>. The next continuation consumes the file exactly once; scores and comments steer the orchestrator, <em>accept</em> freezes a direction as delivered, <em>reopen</em> gives an approved one another pass.</p>
<form id="fb-form" data-run-id="${esc(runId)}" onsubmit="return false">
<table class="portfolio review">
<colgroup><col class="c-slot"><col class="c-status"><col class="c-images"><col class="c-prompt"><col class="c-judge"><col class="c-decision"><col class="c-score"><col class="c-comment"></colgroup>
<tr><th>slot</th><th>status</th><th>images</th><th>direction (the slot's prompt)</th><th>judge</th><th>decision</th><th>your score</th><th>comment</th></tr>
${rows || '<tr><td colspan="8">no delivered images</td></tr>'}
</table>
<p><label>Overall guidance<br><textarea id="fb-guidance" rows="3" style="width:100%"></textarea></label></p>
<p><button type="button" id="fb-submit">Download feedback.json</button></p>
</form>
<script>
for (const t of document.querySelectorAll("textarea.comment")) {
  const grow = () => { t.style.height = "auto"; t.style.height = t.scrollHeight + "px"; };
  t.addEventListener("input", grow);
  grow();
}
document.getElementById("fb-submit").addEventListener("click", () => {
  const decisions = [];
  for (const row of document.querySelectorAll("tr.fb-row")) {
    const d = { image: row.dataset.image, slot: row.dataset.slot };
    const score = row.querySelector("select").value;
    if (score) d.score = Number(score);
    const accept = row.querySelector("input.accept");
    if (accept && accept.checked) d.accept = true;
    const reopen = row.querySelector("input.reopen");
    if (reopen && reopen.checked) d.reopen = true;
    const comment = row.querySelector("textarea.comment").value.trim();
    if (comment) d.comment = comment;
    if (d.score != null || d.accept || d.reopen || d.comment) decisions.push(d);
  }
  const guidance = document.getElementById("fb-guidance").value.trim();
  const fb = { schema: 1, runId: document.getElementById("fb-form").dataset.runId, guidance: guidance || undefined, decisions };
  const blob = new Blob([JSON.stringify(fb, null, 2)], { type: "application/json" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "feedback.json";
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
});
</script>`;
}

export function renderReport(input: ReportInput): string {
  const iterations = (input.run.iterations ?? []) as IterationLike[];
  const scores = new Map(input.state.preferenceEvents.map((p) => [p.image, p.score]));
  const shaOf = new Map(input.state.versions.map((v) => [v.id, v.sha]));
  const asset = (version: string): string | null => {
    const sha = shaOf.get(version);
    return sha ? `studio/assets/${esc(sha)}.png` : null;
  };
  const ops = input.state.ops;
  const totals = {
    renders: ops.reduce((n, o) => n + o.candidates.length, 0),
    renderMs: ops.reduce((n, o) => n + (o.renderMs ?? 0), 0),
    swaps: iterations.reduce((n, i) => n + (i.swaps ?? 0), 0),
    enhance: ops.reduce((n, o) => n + (o.enhanced?.tokens ? o.enhanced.tokens.prompt + o.enhanced.tokens.completion : 0), 0),
    tokens: iterations.reduce(
      (t, i) => {
        for (const r of ["orchestrator", "judge", "side"] as const) {
          t.in += i.tokens?.[r]?.input ?? 0;
          t.out += i.tokens?.[r]?.output ?? 0;
        }
        return t;
      },
      { in: 0, out: 0 },
    ),
  };

  const iterationRows = iterations
    .map((it) => {
      const reviewMs = (it.reviews ?? []).reduce((n, r) => n + (r.ms ?? 0), 0);
      const state = it.stateLine ? `${esc(it.stateLine.verdict)}${it.stateLine.image ? ` ${esc(it.stateLine.image)}` : ""}` : "—";
      const feedback = it.feedback ? `<span class="fb" title="${esc(it.feedback)}">👤</span>` : "";
      const tk = it.tokens;
      const use = (r: "orchestrator" | "judge" | "side") => (tk && (tk[r]?.input || tk[r]?.output) ? `${fmtK(tk[r]?.input)}/${fmtK(tk[r]?.output)}` : "—");
      return `<tr>
  <td>${it.n}${feedback}</td>
  <td>${it.items ?? it.ops?.length ?? 0}</td>
  <td>${fmtMs(it.renderMs)}</td>
  <td>${fmtMs(reviewMs || undefined)}</td>
  <td>${it.swaps ?? 0}</td>
  <td>${use("orchestrator")}</td>
  <td>${use("judge")}</td>
  <td>${it.majors ?? "—"}</td>
  <td>${it.minors ?? "—"}</td>
  <td>${state}</td>
  <td class="reason">${esc(it.decision?.reason ?? "")}</td>
</tr>`;
    })
    .join("\n");

  return `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>run ${esc(input.run.runId ?? "")}</title>
<style>
  body { font: 14px/1.45 system-ui, sans-serif; margin: 2rem; color: #222; max-width: 148rem; }
  h1 { font-size: 1.2rem; } h2 { font-size: 1rem; margin-top: 2rem; }
  table { border-collapse: collapse; }
  th, td { border: 1px solid #ccc; padding: 0.25rem 0.6rem; text-align: left; vertical-align: top; }
  td.reason { font-size: 0.85rem; color: #555; }
  .fb { cursor: help; }
  .name { color: #777; }
  .meta { color: #555; }
  /* The review table: fixed column widths, ~1.8× the previous table. Balanced for reading:
   * status and decision match, the direction prompt is the widest text column, and the
   * comment box matches it. Images ≈ 1.5× their previous size. */
  table.review { table-layout: fixed; width: 100%; }
  .c-slot { width: 5rem; } .c-status { width: 15rem; } .c-images { width: 19.5rem; }
  .c-prompt { width: 32rem; } .c-judge { width: 20rem; } .c-decision { width: 15rem; }
  .c-score { width: 6rem; } .c-comment { width: 32rem; }
  td.prompt { font-size: 0.85rem; overflow-wrap: break-word; }
  td.images figure.cell { margin: 0 0 0.6rem; }
  td.images figure.cell:last-child { margin-bottom: 0; }
  td.images img { width: 100%; height: auto; display: block; }
  td.images figcaption { font-size: 0.75rem; color: #777; }
  textarea.comment { width: 100%; resize: vertical; overflow: hidden; }
  #fb-form td { vertical-align: top; }
</style>
</head>
<body>
<h1>run ${esc(input.run.runId ?? "")}</h1>
<p class="meta">${esc(input.run.status ?? "?")} — ${esc(input.run.reason ?? "")}<br>
${esc(input.run.instruction ?? "")}</p>
<p class="meta">${ops.length} op(s), ${totals.renders} image(s) rendered, ${fmtMs(totals.renderMs)} total render time, ${totals.swaps} engine swap(s), ${iterations.length} iteration(s)</p>

<h2>Iterations</h2>
<table>
<tr><th>#</th><th>ops</th><th>render</th><th>judge</th><th>swaps</th><th>tokens orch (in/out)</th><th>tokens judge</th><th>majors</th><th>minors</th><th>state</th><th>decision</th></tr>
${iterationRows || "<tr><td colspan=11>no iterations recorded</td></tr>"}
</table>

<p class="meta">Token totals: ${fmtK(totals.tokens.in)} in / ${fmtK(totals.tokens.out)} out (orchestrator + judge + grounding)${totals.enhance ? `, prompt enhancer ${fmtK(totals.enhance)}` : ""}.</p>

${input.portfolio && input.feedbackPath ? portfolioReview(input.portfolio, input.run.runId ?? "", input.feedbackPath, scores, asset) : ""}
</body>
</html>
`;
}

function fmtMs(ms?: number) {
  if (!ms) return "—";
  return ms >= 60_000 ? `${(ms / 60_000).toFixed(1)} min` : ms >= 1000 ? `${(ms / 1000).toFixed(1)} s` : `${ms} ms`;
}

const fmtK = (n?: number) => (n == null ? "—" : n >= 10_000 ? `${(n / 1000).toFixed(1)}k` : String(n));

/** Write report.html into the run folder. Reads run.json from disk; safe to call once at the end.
 * Portfolio runs (plan 2026-11-04) have no run.json: the journal (portfolio.json) drives the
 * report — one pseudo-iteration per journal round, plus the portfolio table and the review
 * form (§8), whose feedback.json destination is this run folder. */
export function writeReport(runDir: string, state: StudioState): void {
  let run: ReportInput["run"];
  let portfolio: PortfolioReport | undefined;
  if (existsSync(join(runDir, "run.json"))) {
    run = JSON.parse(readFileSync(join(runDir, "run.json"), "utf8")) as ReportInput["run"];
  } else {
    const j = JSON.parse(readFileSync(join(runDir, "portfolio.json"), "utf8")) as {
      target: number;
      round: number;
      evidence?: { phase: string; items: number; ms: number; swaps: number; tokens: Record<"orchestrator" | "judge" | "side", { input: number; output: number }>; reviewMs?: number; reviews?: { image: string; ms?: number; review?: { defects?: { severity: string }[] } }[] }[];
      slots: { id: string; prompt: string; selection: string; work: string; reason?: string; images: { version: string; review?: { state: string; parsed?: { defects?: { severity: string }[] }; ms?: number } }[] }[];
    };
    const result = existsSync(join(runDir, "result.json")) ? JSON.parse(readFileSync(join(runDir, "result.json"), "utf8")) as { status?: string; reason?: string } : {};
    // The run's instruction is on record in config.json (the journal does not carry it).
    const config = existsSync(join(runDir, "config.json")) ? JSON.parse(readFileSync(join(runDir, "config.json"), "utf8")) as { instruction?: string } : {};
    // Iterations = the evidence history (plan §10 Phase D): one row per measured phase, so the
    // table shows the batching (a render batch with N items is one row, one swap) and the
    // per-phase token/swap budgets. A journal with no evidence (older than the instrumentation)
    // falls back to the old single pseudo-iteration. Per-image reviews always ride the
    // review-phase rows so the gallery's review badges survive.
    const reviewed = j.slots.flatMap((s) => s.images.map((img) => ({ image: img.version, ms: img.review?.ms, review: img.review?.state === "valid" ? img.review.parsed : undefined })));
    const ev = j.evidence ?? [];
    const iterations: IterationLike[] = ev.length
      ? ev.map((e, i) => ({
          n: i + 1,
          items: e.items,
          swaps: e.swaps,
          tokens: e.tokens,
          renderMs: e.phase === "render" ? e.ms : undefined,
          reviews: e.phase === "review" ? e.reviews : undefined,
          stateLine: { verdict: e.phase },
        }))
      : reviewed.length
        ? [{ n: 1, reviews: reviewed }]
        : [];
    run = {
      runId: basename(runDir),
      instruction: config.instruction,
      status: result.status,
      reason: result.reason,
      iterations,
    };
    portfolio = {
      target: j.target,
      round: j.round,
      slots: j.slots.map((s) => ({ id: s.id, prompt: s.prompt, selection: s.selection, work: s.work, ...(s.reason ? { reason: s.reason } : {}), images: s.images.map((i) => ({ version: i.version, ...(i.review ? { review: { state: i.review.state, ...(i.review.parsed ? { parsed: i.review.parsed } : {}) } } : {}) })) })),
    };
  }
  writeFileSync(join(runDir, "report.html"), renderReport({ run, state, ...(portfolio ? { portfolio, feedbackPath: join(runDir, "feedback.json") } : {}) }));
}
