import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { once } from "node:events";
import { existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import { openStudio } from "./app.ts";

test("a studio keeps its single-instance lock with its independently located state", async (t) => {
  const dataDir = mkdtempSync(join(tmpdir(), "studio-state-"));
  const owner = spawn(process.execPath, ["-e", "setInterval(() => {}, 1000)"], { stdio: "ignore" });
  t.after(async () => {
    if (owner.exitCode === null && owner.signalCode === null) {
      const closed = once(owner, "close");
      owner.kill("SIGTERM");
      await closed;
    }
    rmSync(dataDir, { recursive: true, force: true });
  });
  const lock = join(dataDir, "studio.pid");
  writeFileSync(lock, String(owner.pid));
  await assert.rejects(openStudio({ dataDir }), /another studio is using/);
  assert.equal(readFileSync(lock, "utf8"), String(owner.pid));

  // A stale lock is reclaimed, and a failed open releases it for the next start.
  const closed = once(owner, "close");
  owner.kill("SIGTERM");
  await closed;
  const previous = process.env.STUDIO_BACKEND_URL;
  process.env.STUDIO_BACKEND_URL = "invalid-backend-url";
  try {
    await assert.rejects(openStudio({ dataDir }), /URL/);
    assert.equal(existsSync(lock), false);
  } finally {
    if (previous === undefined) delete process.env.STUDIO_BACKEND_URL;
    else process.env.STUDIO_BACKEND_URL = previous;
  }
});
