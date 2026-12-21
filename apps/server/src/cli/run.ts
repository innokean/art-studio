/**
 * studio-run: one instruction, an autonomous portfolio run (plan 2026-11-04).
 *
 *   npm run studio-run -- "a red cube product shot on white" [options]
 *
 * Options: --image <path>  --ref <path> (repeatable)  --orchestrator <profile|azure/deployment>  --judge <profile|azure/deployment|none>
 *          --model <diffusion model>  --target 6  --variations 2  --max-iterations 48  --max-minutes 600
 *          --max-renders 1000  --serve on|off (default on: the studio UI follows the run)  --port <p>
 *          --runs <dir> (default data/runs)  --resume <dir|latest>
 *
 * Model defaults follow config/studio.json and its environment overrides; explicit flags win.
 */
import { parseArgs } from "node:util";
import { existsSync, mkdirSync, readFileSync, readdirSync, writeFileSync } from "node:fs";
import { basename, join, resolve } from "node:path";
import { loadStudioConfig, repoRoot } from "../config.ts";
import { startHttp } from "../http.ts";
import { selfSignedTls } from "../tls.ts";
import { openStudio } from "../studio/app.ts";
import { runPortfolio } from "../studio/portfolio-run.ts";
import { portfolioHost } from "../studio/portfolio-host.ts";
import { RenderBudget } from "../studio/budget.ts";
import { StudioStore } from "../studio/store.ts";
import { writeReport } from "../studio/report.ts";

const studioUi = loadStudioConfig();
const HELP = `studio-run: one instruction, worked as a portfolio (plan 2026-11-04): a diversity round
of target × variations distinct prompts, one image each, judge-reviewed; the funnel keeps at most
target directions, later rounds improve them; best-effort stop on a cap.

usage: npm run studio-run -- "<instruction>" [options]

  --image <path>          edit an existing picture (imported like a UI upload)
  --ref <path>            style reference (repeatable)
  --orchestrator <name>   backend profile/model id or azure/<deployment> (default ${studioUi.orchestrator}; STUDIO_ORCHESTRATOR)
  --judge <name|none>     backend profile/model id, azure/<deployment>, or none = reviews on the
                          orchestrator in a separate review conversation (default ${studioUi.judge ?? "none"}; STUDIO_JUDGE)
  --model <name>          diffusion model for the run (default: the session's active model)
  --target <n>            portfolio size: approved images wanted (default 6)
  --variations <n>        images per direction in the round-1 diversity sweep (default 2:
                          target × variations distinct prompts, one image each)
  --max-iterations <n>    (48)   --max-minutes <m> (600)   --max-renders <n> (1000)
  --serve on|off          studio UI on the run's data dir while it runs (default on)
  --port <p>              port for --serve (default: config/studio.json)
  --runs <dir>            parent directory for run folders (default data/runs)
  --resume <dir|latest>   continue an interrupted run (its caps/models/instruction apply;
                          "latest" picks the most recent interrupted run in --runs). A
                          feedback.json dropped into the run folder is consumed once.`;

const args = parseArgs({
  allowPositionals: true,
  options: {
    image: { type: "string" },
    ref: { type: "string", multiple: true },
    orchestrator: { type: "string" },
    judge: { type: "string" },
    model: { type: "string" },
    target: { type: "string" },
    variations: { type: "string" },
    "max-iterations": { type: "string" },
    "max-minutes": { type: "string" },
    "max-renders": { type: "string" },
    serve: { type: "string", default: "on" },
    port: { type: "string" },
    runs: { type: "string" },
    resume: { type: "string" },
    help: { type: "boolean", default: false },
  },
});

if (args.values.help || (args.positionals.length !== 1 && !args.values.resume)) {
  console.log(HELP);
  process.exit(args.values.help || args.positionals.length === 1 || args.values.resume ? 0 : 1);
}
const runsDir = args.values.runs ? resolve(args.values.runs) : resolve(repoRoot, "data/runs");

// ---- resolve the run folder: a new one, or the interrupted run --resume names ----
let runDir: string;
if (args.values.resume) {
  if (args.positionals.length || args.values.image || args.values.ref) {
    console.error("studio-run: --resume takes no instruction or --image/--ref (they are already on record)");
    process.exit(1);
  }
  runDir = args.values.resume === "latest" ? latestInterrupted(runsDir) : resolve(args.values.resume);
  if (!existsSync(join(runDir, "config.json"))) {
    console.error(`studio-run: no config.json in ${runDir} (not a studio-run folder)`);
    process.exit(1);
  }
  if (!existsSync(join(runDir, "portfolio.json"))) {
    console.error(`studio-run: no portfolio.json in ${runDir} (a pre-portfolio 11-03 run folder cannot be resumed)`);
    process.exit(1);
  }
} else {
  const instruction = args.positionals[0]!;
  const stamp = new Date();
  const pad = (n: number) => String(n).padStart(2, "0");
  const slug = instruction.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-+|-+$/g, "").split("-").slice(0, 5).join("-").slice(0, 40) || "run";
  runDir = resolve(runsDir, `${stamp.getFullYear()}${pad(stamp.getMonth() + 1)}${pad(stamp.getDate())}-${pad(stamp.getHours())}${pad(stamp.getMinutes())}-${slug}`);
}
mkdirSync(runDir, { recursive: true });
const runId = basename(runDir);

/** "latest": the newest run folder in runsDir worth continuing — first pass, one that never
 * finished (no result.json); failing that, a completed run with an unconsumed review-form
 * submission (feedback.json, §8). Pre-portfolio (11-03) folders are skipped: their format is
 * gone. */
function latestInterrupted(runsDir: string): string {
  if (!existsSync(runsDir)) throw new Error(`no runs directory ${runsDir}`);
  const dirs = readdirSync(runsDir).sort().reverse();
  const worth = (p: string) => existsSync(join(p, "config.json")) && existsSync(join(p, "portfolio.json"));
  for (const d of dirs) {
    const p = join(runsDir, d);
    if (worth(p) && !existsSync(join(p, "result.json"))) return p;
  }
  for (const d of dirs) {
    const p = join(runsDir, d);
    if (worth(p) && existsSync(join(p, "feedback.json"))) return p;
  }
  throw new Error("no resumable portfolio run found in " + runsDir);
}

// New run: everything from the command line. Resume: instruction, caps, models and imported
// images come from the run's config.json, written when the run was first opened. The run's
// progress itself lives in portfolio.json (the journal, plan §5).
const resumed = !!args.values.resume;
const config: {
  instruction: string;
  target: number;
  variations: number;
  caps: { maxIterations: number; maxMinutes: number; maxRenders: number };
  orchestrator: string;
  judge: string;
  model?: string;
  image: string | null;
  references: string[];
} = resumed
  ? await readRunConfig(runDir)
  : {
      instruction: args.positionals[0]!,
      target: Number(args.values.target ?? 6),
      variations: Number(args.values.variations ?? 2),
      caps: {
        maxIterations: Number(args.values["max-iterations"] ?? 48),
        maxMinutes: Number(args.values["max-minutes"] ?? 600),
        maxRenders: Number(args.values["max-renders"] ?? 1000),
      },
      orchestrator: args.values.orchestrator ?? studioUi.orchestrator,
      judge: args.values.judge ?? studioUi.judge ?? "none",
      model: args.values.model,
      image: null,
      references: [],
    };
const { instruction, target, variations, caps, orchestrator, judge } = config;
if (!resumed) {
  for (const [k, v] of Object.entries({ target, variations, ...caps })) if (!Number.isFinite(v) || v < 1) { console.error(`studio-run: --${k} must be a number >= 1`); process.exit(1); }
} else {
  // §7: a cap-exhausted run continues only with an explicit budget increase. Cap flags on the
  // resume command override config.json (and are persisted); without one, a cap-stopped run
  // regenerates the report and stops with the message instead of silently continuing.
  const capKeys = { "max-iterations": "maxIterations", "max-minutes": "maxMinutes", "max-renders": "maxRenders" } as const;
  const raised = Object.keys(capKeys).filter((k) => args.values[k as keyof typeof capKeys] !== undefined);
  for (const k of raised) {
    const v = Number(args.values[k as keyof typeof capKeys]);
    if (!Number.isFinite(v) || v < 1) { console.error(`studio-run: --${k} must be a number >= 1`); process.exit(1); }
    config.caps[capKeys[k as keyof typeof capKeys]] = v;
  }
  if (raised.length) writeFileSync(join(runDir, "config.json"), JSON.stringify(config, null, 2) + "\n");
  const prev = existsSync(join(runDir, "result.json")) ? JSON.parse(readFileSync(join(runDir, "result.json"), "utf8")) as { status?: string; reason?: string } : null;
  if (!raised.length && prev?.status === "stopped" && /cap/.test(prev.reason ?? "")) {
    console.error(`studio-run: ${runId} stopped on a cap (${prev.reason}) and the caps are unchanged.`);
    console.error(`studio-run: pass --max-minutes/--max-renders/--max-iterations to raise the budget; a feedback.json in the folder is consumed first when it continues.`);
    try {
      writeReport(runDir, new StudioStore(resolve(runDir, "studio")).state);
      console.error(`studio-run: report regenerated at ${join(runDir, "report.html")}`);
    } catch (e) {
      console.error(`studio-run: report not regenerated (${(e as Error).message})`);
    }
    process.exit(0);
  }
  // §8: a completed portfolio continues only with a review-form submission to act on. Without
  // feedback.json there is nothing to do — say so instead of opening the studio for nothing.
  if (prev?.status === "done" && !existsSync(join(runDir, "feedback.json"))) {
    console.error(`studio-run: ${runId} is complete (${prev.reason ?? "done"}).`);
    console.error(`studio-run: to continue it, review ${join(runDir, "report.html")}, save its feedback.json download into the run folder and resume again.`);
    process.exit(0);
  }
}

async function readRunConfig(runDir: string) {
  try {
    return JSON.parse(readFileSync(join(runDir, "config.json"), "utf8"));
  } catch {
    console.error(`studio-run: ${runDir}/config.json is missing or unreadable; the run cannot be resumed with its own models`);
    process.exit(1);
  }
}

// The render budget is shared with the resumed run: count what the earlier driver already spent
// (the n it took for each diffusion op; ones the budget itself refused did not spend).
const priorState = resumed ? new StudioStore(resolve(runDir, "studio")).state : null;
const spentBefore = priorState
  ? priorState.ops.filter((o) => (o.kind === "generate" || o.kind === "edit") && !o.error?.startsWith("render budget exhausted")).reduce((n, o) => n + o.n, 0)
  : 0;
const budget = new RenderBudget(caps.maxRenders, spentBefore);
const s = await openStudio({
  dataDir: resolve(runDir, "studio"),
  orchestrator,
  judge,
  mode: "autonomous",
  budget,
});

if (config.model && !s.catalog.generate.includes(config.model)) {
  console.error(`studio-run: ${config.model} is not a generate model the backend offers (available: ${s.catalog.generate.join(", ")})`);
  await s.close();
  process.exit(1);
}

let server: ReturnType<typeof startHttp> | null = null;
if (args.values.serve !== "off") {
  server = startHttp(s, {
    port: Number(args.values.port ?? studioUi.port),
    host: studioUi.host,
    devPort: studioUi.devPort,
    extraHosts: studioUi.extraHosts,
    ...(studioUi.https ? { tls: selfSignedTls(s.store.dir, studioUi.host) } : {}),
  });
  const scheme = studioUi.https ? "https" : "http";
  console.log(`studio-run: the studio UI follows this run at ${studioUi.host === "0.0.0.0" ? `${scheme}://<host>:${args.values.port ?? studioUi.port}` : `${scheme}://${studioUi.host}:${args.values.port ?? studioUi.port}`} — chat there to steer it, hide a candidate to kill it.`);
}
console.log(`studio-run: ${runId} (orchestrator ${orchestrator}, judge ${judge})\n  ${instruction}`);

let signals = 0;
let paused = false;
let closing: Promise<void> | null = null;
const onSignal = () => {
  signals++;
  if (signals === 1) {
    // Pause, don't terminate: the driver stops at the next batch boundary, the journal is closed
    // cleanly, and `--resume` picks the run up. The in-flight orchestrator
    // turn is ended now so the pause is prompt.
    paused = true;
    console.log("\nstudio-run: pausing at the next batch boundary (SIGINT again to stop now)");
    void s.agent.stop();
  } else if (signals === 2) {
    // "Stop now": close the journal and remove the lock before exiting. The backend keeps the
    // engines; its jobs finish there and a resumed run collects them. Bounded, so a stuck
    // shutdown cannot hang the console.
    console.log("\nstudio-run: stopping now");
    closing ??= s.close().catch(() => {});
    const timer = setTimeout(() => process.exit(130), 10_000);
    void closing.finally(() => {
      clearTimeout(timer);
      process.exit(130);
    });
  } else process.exit(130); // the third signal means it
};
process.on("SIGINT", onSignal);
process.on("SIGTERM", onSignal);

// --image / --ref go through the same import path as POST /api/upload. A resumed run reuses
// the imported asset ids recorded in config.json.
const importFile = async (path: string) => s.importImage(readFileSync(path), basename(path));
if (!resumed) {
  config.image = args.values.image ? (await importFile(args.values.image)).id : null;
  config.references = [];
  for (const r of args.values.ref ?? []) config.references.push((await importFile(r)).id);
  writeFileSync(join(runDir, "config.json"), JSON.stringify(config, null, 2) + "\n");
}
const image = config.image;
const references = config.references;

let result;
try {
  result = await runPortfolio(portfolioHost(s, budget, { image, references, model: config.model }), {
    instruction,
    target,
    variations,
    caps,
    runId,
    runDir,
    feedbackFile: join(runDir, "feedback.json"),
    sourceVersion: image,
    refIds: references,
    pauseRequested: () => paused,
    log: (line) => console.log(`studio-run: ${line}`),
  });
} catch (e) {
  // A fail-safe throw must not leave the engines running: the process dies on the uncaught
  // error, and without this the GPU and the lock stay behind it.
  await s.close().catch(() => {});
  throw e;
} finally {
  server?.close();
}

// The run's result is the portfolio state at its best-effort end (plan §7).
console.log(`\nstudio-run: ${result.status} after ${result.rounds} round(s): ${result.reason}`);
for (const a of result.approved) console.log(`  approved: ${a.image} (${a.slot})`);
if (result.bestInProgress) console.log(`  best in progress: ${result.bestInProgress.image} (${result.bestInProgress.slot}, ${result.bestInProgress.majors} major defect(s))`);
console.log(`  report data: ${runDir}/portfolio.json, ${runDir}/report.html`);
// The measured phase history (§10 Phase D): the batching proof on the console too.
if (result.records.length) {
  const sum = (role: "orchestrator" | "judge" | "side") => result.records.reduce((n, r) => n + r.tokens[role].input + r.tokens[role].output, 0);
  const swaps = result.records.reduce((n, r) => n + r.swaps, 0);
  const ms = result.records.reduce((n, r) => n + r.ms, 0);
  const fmtK = (n: number) => (n >= 10_000 ? `${(n / 1000).toFixed(1)}k` : String(n));
  console.log(`  evidence: ${result.records.length} phase(s), ${swaps} engine swap(s), ${fmtK(Math.round(ms / 1000))}s wall, tokens ${fmtK(sum("orchestrator"))} orch / ${fmtK(sum("judge"))} judge / ${fmtK(sum("side"))} side`);
}
if (result.status !== "interrupted") console.log(`  to review and continue: open ${join(runDir, "report.html")}, submit its form into ${join(runDir, "feedback.json")} (save the download there), then studio-run --resume ${runDir}`);
writeFileSync(resolve(runDir, "result.json"), JSON.stringify(result, null, 2) + "\n");
try {
  writeReport(runDir, s.store.state);
} catch (e) {
  console.error(`studio-run: report.html not written (${(e as Error).message})`);
}
await s.close();
process.exit(result.status === "interrupted" ? 1 : 0);
