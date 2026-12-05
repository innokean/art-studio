import { existsSync, mkdirSync, mkdtempSync, rmSync, symlinkSync, writeFileSync } from "node:fs";
import { homedir, tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import assert from "node:assert/strict";
import { BACKGROUND_CONTEXT as ctx } from "@earendil-works/chord/context";
import { filesWorkspace, PYTHON_PROJECT } from "./files.ts";

test("file tools resolve only paths inside the working folder; bash runs there", async () => {
  const root = mkdtempSync(join(tmpdir(), "studio-files-"));
  try {
    const outside = join(root, "outside");
    mkdirSync(outside);
    writeFileSync(join(outside, "secret.txt"), "x");
    const { dir, env, tools } = await filesWorkspace(join(root, "files"));
    symlinkSync(outside, join(dir, "escape"));
    const ok = async (p: string) => (await env.absolutePath(p, ctx)).ok;
    assert.equal(await ok("notes.txt"), true);
    assert.equal(await ok("new/dir/overlay.svg"), true);
    assert.equal(await ok(join(dir, "a.png")), true);
    assert.equal(await ok("../outside/secret.txt"), false);
    assert.equal(await ok(join(outside, "secret.txt")), false);
    assert.equal(await ok("~/.ssh/id_rsa"), false);
    assert.equal(await ok(`file://${homedir()}/x`), false);
    assert.equal(await ok("escape/secret.txt"), false); // symlink out of the folder
    assert.deepEqual(tools.map((t) => t.name).sort(), ["bash", "edit_file", "read", "write"]);
    const inDir = async (d: string) => {
      const r = await env.exec(`test "$(pwd -P)" = "$(cd '${d}' && pwd -P)"`, undefined, ctx);
      return r.ok && r.value.exitCode === 0;
    };
    assert.equal(await inDir(dir), true);
    assert.equal(await inDir(outside), false);
    if (existsSync(join(PYTHON_PROJECT, ".venv"))) {
      const py = await env.exec(`python -c "import numpy, PIL, cv2, scipy, skimage"`, undefined, ctx);
      assert.ok(py.ok && py.value.exitCode === 0, "bash's python is the tools venv");
    }
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});
