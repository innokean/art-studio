import assert from "node:assert/strict";
import { chmodSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import { diffUnits, renderStudioUnit, resolveHfBin, STUDIO_SERVICE_NAME, updateStudioUnit } from "./setup.ts";

test("resolveHfBin honors precedence: HF_BIN -> tools/hf/.venv/bin/hf -> PATH", () => {
  const tmp = mkdtempSync(join(tmpdir(), "studio-hf-"));
  const prevHf = process.env.HF_BIN;
  const prevPath = process.env.PATH;
  try {
    const venvDir = join(tmp, "tools/hf/.venv/bin");
    const pathDir = join(tmp, "pathbin");
    const explicitDir = join(tmp, "explicit");
    mkdirSync(venvDir, { recursive: true });
    mkdirSync(pathDir, { recursive: true });
    mkdirSync(explicitDir, { recursive: true });

    const pathHf = join(pathDir, "hf");
    writeFileSync(pathHf, "#!/bin/sh\n");
    chmodSync(pathHf, 0o755);

    delete process.env.HF_BIN;
    process.env.PATH = pathDir;
    assert.equal(resolveHfBin(tmp), pathHf);

    const venvHf = join(venvDir, "hf");
    writeFileSync(venvHf, "#!/bin/sh\n");
    chmodSync(venvHf, 0o755);
    assert.equal(resolveHfBin(tmp), venvHf);

    const explicitHf = join(explicitDir, "custom-hf");
    writeFileSync(explicitHf, "#!/bin/sh\n");
    chmodSync(explicitHf, 0o755);
    process.env.HF_BIN = explicitHf;
    assert.equal(resolveHfBin(tmp), explicitHf);
  } finally {
    if (prevHf === undefined) delete process.env.HF_BIN;
    else process.env.HF_BIN = prevHf;
    process.env.PATH = prevPath;
    rmSync(tmp, { recursive: true, force: true });
  }
});

test("studio systemd unit renders ExecStart and updates atomically", () => {
  assert.equal(STUDIO_SERVICE_NAME, "studio.service");
  const unit = renderStudioUnit();
  assert.match(unit, /Description=Art Studio web server/);
  assert.match(unit, /ExecStart=.*apps\/server\/src\/main\.ts"/);
  assert.match(unit, /Environment="STUDIO_BACKEND_URL=http:\/\/127\.0\.0\.1:8095"/);
  assert.equal(diffUnits("a\nb\n", "a\nb\n"), null);
  assert.equal(diffUnits("a\nold\n", "a\nnew\n"), "- old\n+ new");

  const dir = mkdtempSync(join(tmpdir(), "studio-unit-"));
  try {
    const target = join(dir, "studio.service");
    const first = updateStudioUnit({ targetPath: target, skipSystemctl: true });
    assert.equal(first.changed, true);
    assert.equal(readFileSync(target, "utf8"), unit);
    const second = updateStudioUnit({ targetPath: target, skipSystemctl: true });
    assert.equal(second.changed, false);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});
