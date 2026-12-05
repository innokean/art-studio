import { test } from "node:test";
import assert from "node:assert/strict";
import { reconcile, type BoxRow } from "./formats.ts";

test("FLUX pup answers keep the locked region boxes (same result as BFL's bbox.reconcile)", () => {
  const locked: BoxRow[] = [{ id: "region_1", from: "ref_image_0", src_bbox: [100, 200, 300, 400], tgt_bbox: [100, 200, 300, 400], desc: "add circular glasses" }];
  // pup renamed the locked row (IoU >= 0.9) and moved its boxes, added one valid row, one invalid row and one uncited row.
  const answer =
    `The woman now wears thin round glasses <hat_glasses>; a bird <bird_1> sits on the sill, and <ghost> lurks. ` +
    `[{"id": "hat_glasses", "from": "ref_image_0", "src_bbox": [102, 201, 301, 399], "tgt_bbox": [105, 205, 298, 395], "desc": "Round wire-rimmed glasses on the woman's face."}, ` +
    `{"id": "bird_1", "from": "target", "src_bbox": null, "tgt_bbox": [500, 600, 600, 700], "desc": "A small sparrow."}, ` +
    `{"id": "ghost", "from": "target", "src_bbox": [1, 2, 3, 4], "tgt_bbox": [500, 600, 600, 700], "desc": "invalid: target with src"}, ` +
    `{"id": "uncited", "bbox": [10, 10, 20, 20], "desc": "not cited"}]`;
  // Expected output produced by flux3/bbox.py (python) on the same input.
  const expected =
    `The woman now wears thin round glasses <region_1>; a bird <bird_1> sits on the sill, and <ghost> lurks. ` +
    `[{"id": "region_1", "from": "ref_image_0", "src_bbox": [100, 200, 300, 400], "tgt_bbox": [100, 200, 300, 400], "desc": "Round wire-rimmed glasses on the woman's face."}, ` +
    `{"id": "bird_1", "from": "target", "src_bbox": null, "tgt_bbox": [500, 600, 600, 700], "desc": "A small sparrow."}]`;
  assert.equal(reconcile(answer, locked), expected);
});
