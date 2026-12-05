import { spawn, spawnSync } from "node:child_process";
import { randomBytes } from "node:crypto";
import { accessSync, constants, copyFileSync, existsSync, mkdirSync, readFileSync, renameSync, statSync, writeFileSync } from "node:fs";
import { homedir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { loadStudioConfig } from "../apps/server/src/config.ts";
import { BackendClient, catalogOf } from "../apps/server/src/backend.ts";
import { modelsDir, promptRef, repoRoot, requiredFiles, studioConfigPath, type ResolvedFile, type StudioFile } from "../packages/config/src/index.ts";
import { probeBackend } from "./start.ts";

/**
 * `npm run bootstrap` (run once on a fresh checkout) and `npm run setup -- <subcommand>`
 * (all subsequent Studio config, Python venv, asset, and optional user systemd unit updates).
 *
 * Studio never installs or manages `model-service`'s engine weights or systemd service.
 */

export const STUDIO_SERVICE_NAME = "studio.service";

const HELP = `Usage: npm run bootstrap | npm run setup -- <subcommand>

  bootstrap                         Run once on a fresh checkout: check Node/deps, sync tools/python/.venv
                                    (if uv is installed), build apps/web, check optional assets & model-service
  init [--force]                    Copy config/studio.json -> ignored config/studio.local.json
  python                            Create/sync tools/python/.venv via uv (--locked)
  hf                                Create/sync tools/hf/.venv via uv (Hugging Face CLI for optional assets)
  assets [check|install]            Check or download optional Studio assets (prompts, lama) from studio config
  systemd [--show|--diff|--update]  Show, diff, or safely update ~/.config/systemd/user/studio.service
  check                             Read-only preflight: config, web build, Python venv, hf CLI, assets, model-service`;

export function initLocalStudioConfig(root = repoRoot, force = false): string {
  const src = resolve(root, "config/studio.json");
  const dst = resolve(root, "config/studio.local.json");
  if (existsSync(dst) && !force) throw new Error(`${dst} already exists (pass --force to overwrite)`);
  copyFileSync(src, dst);
  return dst;
}

export function studioUnitPath(): string {
  return join(resolve(process.env.XDG_CONFIG_HOME ?? join(homedir(), ".config")), "systemd/user", STUDIO_SERVICE_NAME);
}

function quote(value: string, exec = false): string {
  if (/[\r\n\0]/.test(value)) throw new Error("Unit paths cannot contain line breaks or NUL");
  const escaped = value.replaceAll("\\", "\\\\").replaceAll('"', '\\"').replaceAll("%", "%%");
  return `"${exec ? escaped.replaceAll("$", () => "$$") : escaped}"`;
}

export function renderStudioUnit(root = repoRoot): string {
  const cfg = loadStudioConfig();
  const cfgFile = studioConfigPath();
  const env: Record<string, string> = {
    STUDIO_CONFIG: cfgFile,
    STUDIO_BACKEND_URL: cfg.backend,
    STUDIO_DATA_DIR: cfg.dataDir,
    STUDIO_MODELS_DIR: modelsDir(),
    HOST: cfg.host,
    PORT: String(cfg.port),
    ...(cfg.https ? { STUDIO_HTTPS: "1" } : {}),
    ...(process.env.STUDIO_BACKEND_TOKEN_FILE ? { STUDIO_BACKEND_TOKEN_FILE: resolve(root, process.env.STUDIO_BACKEND_TOKEN_FILE) } : {}),
  };
  return `[Unit]
Description=Art Studio web server
After=network.target

[Service]
Type=simple
WorkingDirectory=${root.replaceAll("%", "%%")}
ExecStart=${quote(process.execPath, true)} ${quote(join(root, "apps/server/src/main.ts"), true)}
${Object.entries(env)
  .map(([k, v]) => `Environment=${quote(`${k}=${v}`)}`)
  .join("\n")}
KillMode=mixed
Restart=on-failure
RestartSec=5

[Install]
WantedBy=default.target
`;
}

export function diffUnits(installed: string | null, generated: string): string | null {
  if (installed === generated) return null;
  if (installed === null) return generated.trimEnd().split("\n").map((l) => `+ ${l}`).join("\n");
  const oldLines = installed.trimEnd().split("\n");
  const newLines = generated.trimEnd().split("\n");
  const oldSet = new Set(oldLines);
  const newSet = new Set(newLines);
  const out = [...oldLines.filter((l) => !newSet.has(l)).map((l) => `- ${l}`), ...newLines.filter((l) => !oldSet.has(l)).map((l) => `+ ${l}`)];
  return out.length ? out.join("\n") : [...oldLines.map((l) => `- ${l}`), ...newLines.map((l) => `+ ${l}`)].join("\n");
}

function systemctl(args: string[], allowMissing = false): string {
  const r = spawnSync("systemctl", ["--user", ...args], { encoding: "utf8", timeout: 30_000 });
  if (r.error || (r.status !== 0 && !(allowMissing && r.stdout.includes("LoadState=not-found")))) {
    throw new Error(`systemctl --user ${args.join(" ")}: ${r.error?.message ?? (r.stderr || r.stdout).trim()}`);
  }
  return r.stdout;
}

export function updateStudioUnit(opts: { targetPath?: string; skipSystemctl?: boolean; root?: string } = {}): { changed: boolean; path: string; diff: string | null } {
  const path = opts.targetPath ?? studioUnitPath();
  const generated = renderStudioUnit(opts.root ?? repoRoot);
  const installed = existsSync(path) ? readFileSync(path, "utf8") : null;
  const diff = diffUnits(installed, generated);
  if (diff === null) return { changed: false, path, diff: null };

  if (!opts.skipSystemctl) {
    const props = Object.fromEntries(
      systemctl(["show", STUDIO_SERVICE_NAME, "--property=LoadState,ActiveState,FragmentPath"], true)
        .trim()
        .split("\n")
        .filter((l) => l.includes("="))
        .map((l) => [l.slice(0, l.indexOf("=")), l.slice(l.indexOf("=") + 1)]),
    );
    if (props.ActiveState === "active" || props.ActiveState === "activating" || props.ActiveState === "reloading") {
      throw new Error(`${STUDIO_SERVICE_NAME} is ${props.ActiveState}; stop it with "systemctl --user stop studio" before updating`);
    }
    if (props.LoadState !== "not-found" && props.FragmentPath && props.FragmentPath !== path) {
      throw new Error(`another ${STUDIO_SERVICE_NAME} is registered at ${props.FragmentPath}; refusing to update ${path}`);
    }
  }

  mkdirSync(dirname(path), { recursive: true });
  const tmp = `${path}.${randomBytes(6).toString("hex")}.tmp`;
  writeFileSync(tmp, generated, "utf8");
  renameSync(tmp, path);
  if (!opts.skipSystemctl) systemctl(["daemon-reload"]);
  return { changed: true, path, diff };
}

export function studioAssets(cfgPath = studioConfigPath()): { name: string; file: ResolvedFile }[] {
  const raw = JSON.parse(readFileSync(cfgPath, "utf8")) as StudioFile;
  const out: { name: string; file: ResolvedFile }[] = [];
  for (const [k, ref] of Object.entries(raw.prompts ?? {})) {
    for (const file of requiredFiles(promptRef(ref))) out.push({ name: `prompt:${k}`, file });
  }
  if (raw.lama) {
    for (const file of requiredFiles(raw.lama)) out.push({ name: "lama", file });
  }
  return out;
}

export function resolveHfBin(root = repoRoot): string | null {
  const isExec = (p: string) => {
    try {
      accessSync(p, constants.X_OK);
      return statSync(p).isFile();
    } catch {
      return false;
    }
  };
  if (process.env.HF_BIN !== undefined) {
    if (!process.env.HF_BIN.trim()) throw new Error("HF_BIN must not be empty");
    const p = resolve(root, process.env.HF_BIN);
    return isExec(p) ? p : null;
  }
  const venvBin = join(root, "tools/hf/.venv/bin/hf");
  if (isExec(venvBin)) return venvBin;
  const onPath = process.env.PATH?.split(":").map((d) => join(d, "hf")).find(isExec);
  return onPath ?? null;
}

export function ensureHfVenv(root = repoRoot): string {
  const dir = resolve(root, "tools/hf");
  if (!existsSync(join(dir, "pyproject.toml"))) throw new Error(`missing ${join(dir, "pyproject.toml")}`);
  if (!hasUv()) throw new Error("uv is required to initialize tools/hf/.venv (install uv, or install hf on PATH / set HF_BIN)");
  const args = ["sync", ...(existsSync(join(dir, "uv.lock")) ? ["--locked"] : []), "--project", dir];
  const r = spawnSync("uv", args, { stdio: "inherit", timeout: 300_000 });
  if (r.error || r.status !== 0) throw new Error(`uv ${args.join(" ")} failed`);
  const bin = join(dir, ".venv/bin/hf");
  accessSync(bin, constants.X_OK);
  return bin;
}

function hasUv(): boolean {
  const r = spawnSync("uv", ["--version"], { stdio: "ignore", timeout: 10_000 });
  return !r.error && r.status === 0;
}

function syncPythonVenv(root = repoRoot) {
  const dir = resolve(root, "tools/python");
  if (!existsSync(join(dir, "pyproject.toml"))) throw new Error(`missing ${join(dir, "pyproject.toml")}`);
  if (!hasUv()) throw new Error("uv is required to create tools/python/.venv (install uv from https://docs.astral.sh/uv/)");
  const args = ["sync", ...(existsSync(join(dir, "uv.lock")) ? ["--locked"] : []), "--project", dir];
  const r = spawnSync("uv", args, { stdio: "inherit", timeout: 300_000 });
  if (r.error || r.status !== 0) throw new Error(`uv ${args.join(" ")} failed`);
}

function buildWeb(root = repoRoot) {
  const npm = process.platform === "win32" ? "npm.cmd" : "npm";
  const r = spawnSync(npm, ["run", "build", "-w", "apps/web"], { cwd: root, stdio: "inherit", timeout: 180_000 });
  if (r.error || r.status !== 0) throw new Error("building apps/web failed");
}

async function installStudioAssets(assets: { name: string; file: ResolvedFile }[], root = repoRoot) {
  const missing = assets.filter((a) => !existsSync(a.file.path));
  if (!missing.length) {
    console.log("Studio assets: all configured assets are already present.");
    return;
  }
  const localMissing = missing.filter((a) => !a.file.repo);
  if (localMissing.length) {
    throw new Error(`local asset(s) missing (supply manually): ${localMissing.map((a) => a.file.path).join(", ")}`);
  }
  let hf = resolveHfBin(root);
  if (!hf) {
    console.log("hf CLI not found; initializing tools/hf/.venv via uv...");
    hf = ensureHfVenv(root);
  }
  for (const a of missing) {
    const dir = join(modelsDir(), "hf", a.file.repo!);
    mkdirSync(dir, { recursive: true });
    const args = ["download", a.file.repo!, a.file.file!, ...(a.file.revision ? ["--revision", a.file.revision] : []), "--local-dir", dir];
    await new Promise<void>((res, rej) => {
      const child = spawn(hf!, args, { stdio: "inherit", shell: false });
      child.once("error", rej);
      child.once("exit", (code, sig) => (code === 0 ? res() : rej(new Error(`hf download failed (${sig ?? code})`))));
    });
  }
}

async function runCheck() {
  const cfgPath = studioConfigPath();
  const cfg = loadStudioConfig(cfgPath);
  let ok = true;

  console.log(`Studio config: ${cfgPath}`);
  console.log(`Backend URL:   ${cfg.backend}`);
  console.log(`Data dir:      ${cfg.dataDir}`);

  // Read-only writability check on dataDir or nearest existing ancestor
  let probeDir = resolve(cfg.dataDir);
  while (!existsSync(probeDir) && dirname(probeDir) !== probeDir) probeDir = dirname(probeDir);
  try {
    accessSync(probeDir, constants.W_OK | constants.X_OK);
    console.log(`dataDir access: writable (${probeDir})`);
  } catch (e) {
    console.log(`dataDir access: NOT WRITABLE (${(e as Error).message})`);
    ok = false;
  }

  const webBuilt = existsSync(resolve(repoRoot, "apps/web/dist/index.html"));
  console.log(`Web UI build:  ${webBuilt ? "present (apps/web/dist)" : 'MISSING (run "npm run build -w apps/web" or "npm run bootstrap")'}`);
  if (!webBuilt) ok = false;

  const pyBin = resolve(repoRoot, "tools/python/.venv/bin/python");
  console.log(`Python venv:   ${existsSync(pyBin) ? `present (${pyBin})` : 'not initialized (optional; run "npm run setup -- python" with uv)'}`);

  const hfBin = resolveHfBin(repoRoot);
  console.log(`hf CLI:        ${hfBin ?? 'not initialized (optional; run "npm run setup -- hf" with uv)'}`);

  const assets = studioAssets(cfgPath);
  if (!assets.length) {
    console.log("Studio assets: none configured (prompts/lama are optional)");
  } else {
    for (const a of assets) {
      const present = existsSync(a.file.path);
      console.log(`  asset ${a.name}: ${present ? "ok" : "MISSING"} (${a.file.path})`);
      if (!present) ok = false;
    }
  }

  try {
    const alive = await probeBackend(cfg.backend, 2500);
    if (!alive) {
      console.log(`model-service: NOT RUNNING at ${cfg.backend} (start with: systemctl --user start model-service)`);
      ok = false;
    } else {
      const client = new BackendClient(cfg.backend, "studio-check", cfg.backendToken);
      const reg = await client.registry();
      const cat = catalogOf(reg);
      console.log(`model-service: ok (schema v${reg.schemaVersion})`);
      console.log(`  LLM profiles:  ${reg.profiles.map((p) => `${p.id}${p.unavailable ? " [UNAVAILABLE]" : ""}`).join(", ") || "none"}`);
      console.log(`  Generate:      ${cat.generate.join(", ") || "none"}`);
      console.log(`  Edit:          ${cat.edit.join(", ") || "none"}`);
      console.log(`  Audio STT/TTS: ${reg.audio?.stt.map((x) => x.id).join(",") || "none"} / ${reg.audio?.tts.map((x) => x.id).join(",") || "none"}`);
    }
  } catch (e) {
    console.log(`model-service: ERROR (${(e as Error).message})`);
    ok = false;
  }

  if (!ok) process.exitCode = 1;
}

async function runBootstrap() {
  const major = Number(process.versions.node.split(".")[0]);
  if (major < 24) throw new Error(`Node 24+ is required (found ${process.versions.node})`);
  if (!existsSync(resolve(repoRoot, "node_modules"))) {
    throw new Error('node_modules is missing; run "npm install" first');
  }

  if (hasUv()) {
    console.log("Initializing tools/python/.venv via uv...");
    syncPythonVenv(repoRoot);
  } else {
    console.log('Note: "uv" not found on PATH; skipping optional tools/python/.venv (install uv and run "npm run setup -- python" later if needed).');
  }

  console.log("Building Studio web UI (apps/web)...");
  buildWeb(repoRoot);

  const assets = studioAssets();
  const missingHf = assets.filter((a) => a.file.repo && !existsSync(a.file.path));
  if (missingHf.length) {
    console.log(`Downloading ${missingHf.length} configured Studio HF asset(s)...`);
    await installStudioAssets(missingHf, repoRoot);
  }
  const missingLocal = assets.filter((a) => !a.file.repo && !existsSync(a.file.path));
  if (missingLocal.length) {
    console.log(`Local Studio assets missing (supply manually): ${missingLocal.map((a) => `${a.name} (${a.file.path})`).join(", ")}`);
  }

  const cfg = loadStudioConfig();
  const scheme = cfg.https ? "https" : "http";
  const backendUp = await probeBackend(cfg.backend, 2500).catch((e: Error) => {
    console.log(`Warning: ${e.message}`);
    return false;
  });
  if (backendUp) {
    console.log(`Verified model-service at ${cfg.backend}.`);
    console.log(`Ready! Start Studio with: npm start  (opens ${scheme}://${cfg.host}:${cfg.port})`);
  } else {
    console.log(`Studio is built and ready, but model-service is not yet reachable at ${cfg.backend}.`);
    console.log("Start model-service first (e.g. systemctl --user start model-service), then run: npm start");
  }
}

export async function main(args = process.argv.slice(2)) {
  const [sub, ...rest] = args;
  if (!sub || sub === "-h" || sub === "--help") {
    console.log(HELP);
    return;
  }
  if (sub === "bootstrap") return runBootstrap();
  if (sub === "init") {
    const dst = initLocalStudioConfig(repoRoot, rest.includes("--force"));
    console.log(`Created ${dst}`);
    console.log(`Next: set STUDIO_CONFIG=config/studio.local.json in ${join(repoRoot, ".env")}`);
    return;
  }
  if (sub === "python") {
    syncPythonVenv(repoRoot);
    console.log(`Python venv ready at ${resolve(repoRoot, "tools/python/.venv/bin/python")}`);
    return;
  }
  if (sub === "hf") {
    const bin = ensureHfVenv(repoRoot);
    console.log(`hf CLI ready at ${bin}`);
    return;
  }
  if (sub === "assets") {
    const action = rest[0] ?? "check";
    const assets = studioAssets();
    if (action === "check") {
      if (!assets.length) {
        console.log("No optional Studio assets (prompts/lama) configured.");
        return;
      }
      let missing = 0;
      for (const a of assets) {
        const ok = existsSync(a.file.path);
        console.log(`${ok ? "present" : "missing"}: ${a.name} -> ${a.file.path}`);
        if (!ok) missing++;
      }
      if (missing) process.exitCode = 1;
      return;
    }
    if (action === "install") {
      await installStudioAssets(assets);
      return;
    }
    throw new Error(`unknown assets action "${action}"; expected check or install`);
  }
  if (sub === "systemd") {
    const mode = rest.includes("--update") ? "update" : rest.includes("--diff") ? "diff" : "show";
    if (mode === "show") {
      process.stdout.write(renderStudioUnit());
      return;
    }
    if (mode === "diff") {
      const p = studioUnitPath();
      const installed = existsSync(p) ? readFileSync(p, "utf8") : null;
      const d = diffUnits(installed, renderStudioUnit());
      if (d === null) console.log(`Unit is up to date: ${p}`);
      else {
        console.log(installed === null ? `Unit not yet installed at ${p}:\n${d}` : `Diff against ${p}:\n${d}`);
        process.exitCode = 1;
      }
      return;
    }
    const res = updateStudioUnit();
    if (!res.changed) console.log(`Unit is already up to date: ${res.path}`);
    else {
      console.log(`Updated ${res.path} and reloaded systemd:\n${res.diff}`);
      console.log("Start with: systemctl --user start studio");
    }
    return;
  }
  if (sub === "check") return runCheck();

  throw new Error(`unknown setup subcommand "${sub}"\n\n${HELP}`);
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  main().catch((e: unknown) => {
    console.error(`setup: ${(e as Error).message}`);
    process.exitCode = 1;
  });
}
