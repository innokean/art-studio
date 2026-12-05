import { existsSync, mkdirSync, realpathSync } from "node:fs";
import { dirname, join, relative, resolve, sep } from "node:path";
import type { Context } from "@earendil-works/chord";
import { err, FileError, type Result } from "@earendil-works/pi-durable/env";
import { NodeExecutionEnv } from "@earendil-works/pi-durable/env/node";
import { createNodePhotonImages } from "@earendil-works/pi-durable/images/node";
import { createCodingTools } from "@earendil-works/pi-durable/tools";
import { repoRoot } from "../config.ts";

/** uv project with the assistant's Python packages (tools/python; `npm run setup -- python` creates the venv). */
export const PYTHON_PROJECT = resolve(repoRoot, "tools/python");
export const AGENT_SHELL = resolve(repoRoot, "tools/agent-shell");

/** Absolute path of `p` (relative to `dir`, symlinks resolved) if it lies inside `dir`, else null. */
export function insideDir(dir: string, p: string): string | null {
  const root = realpathSync(dir);
  const abs = resolve(dir, p);
  let probe = abs;
  while (!existsSync(probe)) probe = dirname(probe);
  const real = join(realpathSync(probe), relative(probe, abs));
  return real === root || real.startsWith(root + sep) ? abs : null;
}

/**
 * Execution environment of pi's coding tools: cwd is the assistant's working folder, and every path a file tool
 * resolves (relative, `~/`, `file://`, absolute) must lie inside it. bash runs there but is not confined; the studio
 * trusts its LAN.
 */
class FolderEnv extends NodeExecutionEnv {
  override async absolutePath(path: string, context: Context): Promise<Result<string, FileError>> {
    const r = await super.absolutePath(path, context);
    if (!r.ok) return r;
    if (!insideDir(this.cwd, r.value)) return err(new FileError("permission_denied", `${path} is outside the working folder ${this.cwd}`, path));
    return r;
  }
}

export async function filesWorkspace(dir: string) {
  mkdirSync(dir, { recursive: true });
  // bash finds the tools venv first: `python` has numpy, pillow, opencv, scipy, scikit-image.
  const venv = join(PYTHON_PROJECT, ".venv");
  const shellEnv = existsSync(join(venv, "bin/python")) ? { VIRTUAL_ENV: venv, PATH: `${join(venv, "bin")}:${process.env.PATH ?? ""}` } : undefined;
  // The shell runs at low CPU/IO priority and is the OOM killer's first choice (tools/agent-shell).
  const shellPath = existsSync(AGENT_SHELL) ? AGENT_SHELL : undefined;
  const env = new FolderEnv({ cwd: resolve(dir), ...(shellEnv ? { shellEnv } : {}), ...(shellPath ? { shellPath } : {}) });
  // read returns images too (resized for the model); write and bash as in pi. pi's `edit` becomes `edit_file`:
  // `edit` is the image edit tool.
  const coding = createCodingTools({ images: await createNodePhotonImages() });
  const tools = (coding.tools ?? []).map((t) => (t.name === "edit" ? { ...t, name: "edit_file" } : t));
  return { dir: env.cwd, env, tools };
}
