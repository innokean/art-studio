import { spawn, type ChildProcess } from "node:child_process";
import { resolve } from "node:path";

export interface Command {
  name: string;
  args: string[];
  cwd?: string;
}

export interface LaunchOptions {
  root: string;
  backendUrl: string;
  services: Command[];
  probeTimeoutMs?: number;
}

const object = (v: unknown): v is Record<string, unknown> => !!v && typeof v === "object" && !Array.isArray(v);

/** Verify the configured model-service v2 backend; Studio never creates or manages it. */
export async function probeBackend(url: string, timeoutMs = 2000): Promise<boolean> {
  let registrySeen = false;
  async function get(path: string): Promise<unknown> {
    const response = await fetch(`${url}${path}`, { signal: AbortSignal.timeout(timeoutMs), redirect: "error" });
    if (!response.ok) throw new Error(`${path}: HTTP ${response.status}`);
    return response.json();
  }
  try {
    const registry = await get("/api/registry");
    registrySeen = true;
    if (
      !object(registry) ||
      registry.schemaVersion !== 2 ||
      !Array.isArray(registry.recipes) ||
      !Array.isArray(registry.profiles) ||
      !object(registry.endpoints) ||
      !object(registry.limits) ||
      !registry.recipes.every((r) => object(r) && typeof r.id === "string" && typeof r.generate === "boolean" && typeof r.edit === "boolean") ||
      !registry.profiles.every((p) => object(p) && typeof p.id === "string" && typeof p.name === "string")
    ) {
      throw new Error("/api/registry is not a model-service v2 registry");
    }
    const status = await get("/api/status");
    if (
      !object(status) ||
      !Number.isInteger(status.pid) ||
      (status.pid as number) <= 0 ||
      !Array.isArray(status.devices) ||
      !Number.isInteger(status.activeTasks)
    ) {
      throw new Error("/api/status is not a healthy model-service response");
    }
    return true;
  } catch (error) {
    if (!registrySeen && object(error) && object(error.cause) && error.cause.code === "ECONNREFUSED") return false;
    throw new Error(`Cannot verify model-service at ${url}: ${(error as Error).message}`, { cause: error });
  }
}

/** Own studio/Vite children only, even when model-service belongs to another account. */
export async function launch(options: LaunchOptions): Promise<void> {
  const children: { command: Command; process: ChildProcess; closed: Promise<void> }[] = [];
  let stopping = false;
  let finish!: (error?: Error) => void;
  const ended = new Promise<Error | undefined>((res) => {
    finish = res;
  });
  const stop = () => {
    stopping = true;
    finish();
  };
  process.on("SIGINT", stop);
  process.on("SIGTERM", stop);
  function start(command: Command) {
    const child = spawn(process.execPath, command.args, {
      cwd: command.cwd ?? options.root,
      env: { ...process.env, STUDIO_BACKEND_URL: options.backendUrl, STUDIO_BACKEND: options.backendUrl },
      stdio: "inherit",
      detached: true,
    });
    const closed = new Promise<void>((res) => {
      child.once("error", (error) => {
        if (!stopping) finish(new Error(`${command.name} failed to start: ${error.message}`));
      });
      child.once("close", (code, signal) => {
        if (!stopping) finish(new Error(`${command.name} exited unexpectedly (${signal ?? `code ${code}`})`));
        res();
      });
    });
    children.push({ command, process: child, closed });
  }
  async function guarded<T>(work: Promise<T>): Promise<T> {
    return Promise.race([
      work,
      ended.then((error) => {
        throw error ?? new Error("Startup interrupted");
      }),
    ]);
  }
  let failure: unknown;
  try {
    const ready = await guarded(probeBackend(options.backendUrl, options.probeTimeoutMs));
    if (!ready) {
      throw new Error(
        `model-service at ${options.backendUrl} is unavailable; start it first (e.g. systemctl --user start model-service)`,
      );
    }
    console.log(`start: using model-service at ${options.backendUrl}; it will be left running`);
    for (const service of options.services) start(service);
    failure = await ended;
  } catch (error) {
    if (!stopping) failure = error;
  } finally {
    stopping = true;
    for (const child of [...children].reverse()) {
      if (child.process.exitCode === null && child.process.signalCode === null) child.process.kill("SIGTERM");
    }
    await Promise.all(children.map((child) => child.closed));
    process.off("SIGINT", stop);
    process.off("SIGTERM", stop);
  }
  if (failure) throw failure;
}

export async function main(dev = false) {
  const { loadStudioConfig } = await import("../apps/server/src/config.ts");
  const { repoRoot } = await import("../packages/config/src/index.ts");
  const url = new URL(loadStudioConfig().backend);
  if (url.protocol !== "http:" || url.username || url.password || url.search || url.hash || url.pathname !== "/") {
    throw new Error("STUDIO_BACKEND_URL must be a plain HTTP origin");
  }
  await launch({
    root: repoRoot,
    backendUrl: url.origin,
    services: [
      { name: "studio", args: ["apps/server/src/main.ts"] },
      ...(dev ? [{ name: "Vite", args: [resolve(repoRoot, "node_modules/vite/bin/vite.js")], cwd: resolve(repoRoot, "apps/web") }] : []),
    ],
  });
}

if (import.meta.main) {
  main().catch((error: unknown) => {
    console.error(`start: ${(error as Error).message}`);
    process.exitCode = 1;
  });
}
