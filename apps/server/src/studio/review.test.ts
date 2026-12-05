import { test } from "node:test";
import assert from "node:assert/strict";
import { parseReview } from "./review.ts";

test("parseReview: the exact §6 format", () => {
  const r = parseReview(
    `defects:
  - where: left hand
    problem: six fingers
    fix: remove the extra finger
    severity: major
  - where: horizon
    problem: slight wobble
    fix: straighten the line
    severity: minor
verdict: two clear defects; the rest of the image is fine`,
  );
  assert.deepEqual(r.defects, [
    { where: "left hand", problem: "six fingers", fix: "remove the extra finger", severity: "major" },
    { where: "horizon", problem: "slight wobble", fix: "straighten the line", severity: "minor" },
  ]);
  assert.equal(r.verdict, "two clear defects; the rest of the image is fine");
});

test("parseReview: numbered bullets, bold keys, capital severity, trailing period", () => {
  const r = parseReview(
    `**Defects**

1. **Where**: the cup
   **Problem**: it floats above the table.
   **Fix**: add a shadow.
   **Severity**: Minor.
2. Where: background sky
   Problem: banding artefacts
   Severity: major

**Verdict**: usable after fixes: ground the cup`,
  );
  assert.deepEqual(r.defects, [
    { where: "the cup", problem: "it floats above the table.", fix: "add a shadow.", severity: "minor" },
    { where: "background sky", problem: "banding artefacts", severity: "major" },
  ]);
  assert.equal(r.verdict, "usable after fixes: ground the cup");
});

test("parseReview: wrapped values continue the previous field", () => {
  const r = parseReview(
    `defects:
  - where: right figure's raised hand
    problem: the fingers merge into the cup rim so the grip
      reads as pinching rather than holding
    severity: major
verdict: one major finding`,
  );
  assert.equal(r.defects.length, 1);
  assert.equal(r.defects[0].problem, "the fingers merge into the cup rim so the grip reads as pinching rather than holding");
  assert.equal(r.defects[0].severity, "major");
});

test("parseReview: a defect with no readable severity counts as major", () => {
  const r = parseReview(
    `defects:
  - where: left edge
    problem: stray speck
verdict: minor cleanup`,
  );
  assert.equal(r.defects.length, 1);
  assert.equal(r.defects[0].severity, "major");
});

test("parseReview: empty verdict line and a fenced answer (glm)", () => {
  const r = parseReview(
    "```json\ndefects:\n  - where: hands\n    problem: mitten blobs\n    severity: minor\nverdict:\n```",
  );
  assert.deepEqual(r.defects, [{ where: "hands", problem: "mitten blobs", severity: "minor" }]);
  assert.equal(r.verdict, "");
});

test("parseReview: no defects at all", () => {
  const r = parseReview(`defects:
  (none — every deliberate stylistic choice was left alone)

verdict: the image matches the request; nothing to fix`);
  assert.deepEqual(r.defects, []);
  assert.equal(r.verdict, "the image matches the request; nothing to fix");
});

test("parseReview: prose around the format is ignored", () => {
  const r = parseReview(
    `Let me go through the image carefully.

defects:
  - where: telescope
    problem: held to the snout instead of the eye
    severity: major

I considered the flat style and left it alone.

verdict: one structural error`,
  );
  assert.deepEqual(r.defects, [{ where: "telescope", problem: "held to the snout instead of the eye", severity: "major" }]);
  assert.equal(r.verdict, "one structural error");
});
