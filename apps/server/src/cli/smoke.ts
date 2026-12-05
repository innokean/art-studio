/**
 * studio-smoke: the fixed end-to-end scenarios (plan §11 Phase 5). Each scenario is a real
 * `studio-run` subprocess with small caps, run sequentially (one GPU, one owner); afterwards
 * the run folders' run.json metrics are aggregated into summary.json and printed.
 *
 *   npm run studio-smoke                       # all scenarios, configured models
 *   npm run studio-smoke -- --only generate,edit-source
 *   npm run studio-smoke -- --orchestrator qwen3.8 --judge none
 *
 * Output lives under data/runs/smoke-<stamp>/ (or --out): one run folder per scenario plus
 * summary.json. Reference/input images the scenarios need are synthesized with sharp at start.
 */
import { parseArgs } from "node:util";
import { spawn } from "node:child_process";
import { existsSync, mkdirSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import sharp from "sharp";
import { loadStudioConfig, repoRoot } from "../config.ts";

const cliPath = resolve(fileURLToPath(new URL(".", import.meta.url)), "run.ts");

/** The fixed scenarios: an instruction each, plus the run flags that make it exercise its path. */
const SCENARIOS: { name: string; instruction: string; args?: string[] }[] = [
  { name: "generate", instruction: "A red cube product shot on a white background" },
  { name: "mark-region", instruction: "Generate a white coffee mug on a wooden table. Then use mark_region to locate the mug in the picture, and edit inside that region to add steam rising from it." },
  { name: "typography", instruction: "A minimalist poster with the word STUDIO in large clean letters" },
  { name: "with-reference", instruction: "A product shot of a glass vase that follows the palette and mood of the attached reference", args: ["--ref", "<ref>"] },
  { name: "edit-source", instruction: "Turn the background into a warm sunset gradient and leave the object untouched", args: ["--image", "<source>"] },
];

const args = parseArgs({
  allowPositionals: true,
  options: {
    only: { type: "string" },
    orchestrator: { type: "string" },
    judge: { type: "string" },
    out: { type: "string" },
    "max-iterations": { type: "string", default: "2" },
    "max-renders": { type: "string", default: "8" },
    "timeout-minutes": { type: "string", default: "20" },
    help: { type: "boolean", default: false },
  },
});
if (args.values.help) {
  console.log("usage: npm run studio-smoke -- [--only <name,...>] [--orchestrator <p>] [--judge <p|none>] [--out <dir>] [--max-iterations n] [--max-renders n] [--timeout-minutes m]");
  process.exit(0);
}

const cfg = loadStudioConfig();
const orchestrator = args.values.orchestrator ?? cfg.orchestrator;
const judge = args.values.judge ?? cfg.judge ?? "none";

const stamp = new Date();
const pad = (n: number) => String(n).padStart(2, "0");
const outDir = args.values.out
  ? resolve(args.values.out)
  : resolve(repoRoot, `data/runs/smoke-${stamp.getFullYear()}${pad(stamp.getMonth() + 1)}${pad(stamp.getDate())}-${pad(stamp.getHours())}${pad(stamp.getMinutes())}`);
mkdirSync(outDir, { recursive: true });

/** Fixed inputs for the --ref/--image scenarios, synthesized once (no committed binaries). */
const refPng = join(outDir, "ref.png");
const sourcePng = join(outDir, "source.png");
if (!existsSync(refPng)) {
  await sharp(Buffer.from(`<svg width="768" height="512"><defs><linearGradient id="g" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#223355"/><stop offset="1" stop-color="#aa6655"/></linearGradient></defs><rect width="768" height="512" fill="url(#g)"/><circle cx="384" cy="256" r="140" fill="#e8d9b0"/></svg>`)).png().toFile(refPng);
}
if (!existsSync(sourcePng)) {
  await sharp(Buffer.from(`<svg width="768" height="512"><rect width="768" height="512" fill="#88aacc"/><rect x="300" y="180" width="180" height="260" rx="12" fill="#503a2a"/></svg>`)).png().toFile(sourcePng);
}

const names = args.values.only ? args.values.only.split(",").map((s) => s.trim()) : SCENARIOS.map((s) => s.name);
const timeoutMs = Number(args.values["timeout-minutes"]) * 60_000;

interface ScenarioResult {
  name: string;
  runDir: string | null;
  exitCode: number | null;
  status: string | null;
  reason?: string;
  iterations: number;
  renders: number;
  renderMs: number;
  judgeMs: number;
  swaps: number;
  tokensIn: number;
  tokensOut: number;
  majors: number | null;
  minors: number | null;
  error?: string;
}

const results: ScenarioResult[] = [];
for (const scenario of SCENARIOS) {
  if (!names.includes(scenario.name)) continue;
  const sArgs = [
    scenario.instruction,
    "--runs", outDir,
    "--serve", "off",
    "--orchestrator", orchestrator,
    "--judge", judge,
    "--max-iterations", args.values["max-iterations"]!,
    "--max-renders", args.values["max-renders"]!,
    ...(scenario.args ?? []).map((a) => (a === "<ref>" ? refPng : a === "<source>" ? sourcePng : a)),
  ];
  process.stdout.write(`smoke: ${scenario.name} — ${scenario.instruction.slice(0, 60)}…\n`);
  const before = new Set(readdirSync(outDir));
  const t0 = Date.now();
  const exitCode = await new Promise<number | null>((resolveExit) => {
    const child = spawn(process.execPath, [cliPath, ...sArgs], { cwd: repoRoot, stdio: ["ignore", "pipe", "pipe"] });
    let timed = false;
    const timer = setTimeout(() => {
      timed = true;
      child.kill("SIGKILL");
    }, timeoutMs);
    child.stdout.on("data", (d: Buffer) => process.stdout.write(`  ${d.toString().replace(/\n/g, "\n  ")}`));
    child.stderr.on("data", (d: Buffer) => process.stderr.write(`  ! ${d.toString().replace(/\n/g, "\n  ")}`));
    child.on("exit", (code) => {
      clearTimeout(timer);
      resolveExit(timed ? -1 : code);
    });
  });
  const runDir = readdirSync(outDir).filter((d) => !before.has(d) && existsSync(join(outDir, d, "run.json"))).sort()[0] ?? null;
  results.push(await summarize(scenario.name, runDir ? join(outDir, runDir) : null, exitCode));
  writeFileSync(join(outDir, "summary.json"), JSON.stringify(results, null, 2) + "\n");
}

console.log("\nsmoke summary (also in " + join(outDir, "summary.json") + "):");
for (const r of results) {
  console.log(
    `${r.name.padEnd(15)} ${String(r.status ?? `exit ${r.exitCode}`).padEnd(12)} ${r.iterations} it, ${r.renders} img, ${(r.renderMs / 1000).toFixed(0)}s render, ${(r.judgeMs / 1000).toFixed(0)}s judge, ${r.swaps} swaps, ${(r.tokensIn / 1000).toFixed(0)}k/${(r.tokensOut / 1000).toFixed(0)}k tok` +
      (r.majors != null ? `, ${r.majors}M/${r.minors ?? "?"}m` : "") +
      (r.error ? ` — ${r.error}` : ""),
  );
}
const bad = results.filter((r) => r.exitCode !== 0 && r.exitCode !== 1);
process.exit(bad.length ? 1 : 0);

/** Aggregate one scenario's run folder (the one the subprocess just wrote). */
async function summarize(name: string, runDir: string | null, exitCode: number | null): Promise<ScenarioResult> {
  const base: ScenarioResult = { name, runDir, exitCode, status: null, iterations: 0, renders: 0, renderMs: 0, judgeMs: 0, swaps: 0, tokensIn: 0, tokensOut: 0, majors: null, minors: null };
  if (exitCode === -1) return { ...base, error: "timed out" };
  if (!runDir) return { ...base, error: "no run.json written" };
  let run: {
    status?: string;
    reason?: string;
    iterations?: { ops?: { kind: string; renderMs?: number; candidates?: string[] }[]; reviews?: { ms?: number }[]; majors?: number; minors?: number; swaps?: number; tokens?: Record<"orchestrator" | "judge" | "side", { input?: number; output?: number }> }[];
  };
  try {
    run = JSON.parse(readFileSync(join(runDir, "run.json"), "utf8"));
  } catch (e) {
    return { ...base, error: `run.json unreadable: ${(e as Error).message}` };
  }
  base.status = run.status ?? null;
  base.reason = run.reason;
  for (const it of run.iterations ?? []) {
    base.iterations++;
    for (const o of it.ops ?? []) if (o.kind === "generate" || o.kind === "edit") base.renders += o.candidates?.length ?? 0;
    base.renderMs += (it.ops ?? []).reduce((n, o) => n + (o.renderMs ?? 0), 0);
    base.judgeMs += (it.reviews ?? []).reduce((n, r) => n + (r.ms ?? 0), 0);
    base.swaps += it.swaps ?? 0;
    for (const r of ["orchestrator", "judge", "side"] as const) {
      base.tokensIn += it.tokens?.[r]?.input ?? 0;
      base.tokensOut += it.tokens?.[r]?.output ?? 0;
    }
    if (it.majors != null) {
      base.majors = it.majors;
      base.minors = it.minors ?? null;
    }
  }
  return base;
}
