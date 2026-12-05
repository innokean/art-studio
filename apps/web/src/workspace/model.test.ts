import { describe, expect, it } from "vitest";
import { mergeServerRegions, type Region } from "./model";

const local = (id: string, label: string, x: number, synced?: boolean): Region => ({ id, label, imageId: "v1", rect: { x, y: 0, w: 10, h: 10 }, note: "", ...(synced ? { synced } : {}) });
const stored = (label: string, x: number) => ({ label, version: "v1", x, y: 0, w: 10, h: 10 });

describe("mergeServerRegions", () => {
  it("adds regions the server created (mark_region) without touching local ones", () => {
    const mine = local("r1", "R1", 5, true);
    const { regions, next } = mergeServerRegions([mine], [stored("R1", 0), stored("R2", 50)], 3);
    expect(regions.map((r) => [r.label, r.rect.x, r.synced])).toEqual([["R1", 5, true], ["R2", 50, true]]);
    expect(regions[0]).toBe(mine); // a synced local region keeps its local edits (x 5, not the server's 0)
    expect(next).toBe(3);
  });

  it("relabels an unsent local region whose label the server gave to another region, keeping its id", () => {
    const { regions, next } = mergeServerRegions([local("r5", "R5", 100)], [stored("R5", 0)], 6);
    expect(regions.map((r) => [r.id, r.label, r.rect.x])).toEqual([["r5", "R6", 100], ["s-r5", "R5", 0]]);
    expect(next).toBe(7);
  });

  it("picks a label above every local label, not only the server counter", () => {
    const { regions } = mergeServerRegions([local("r5", "R5", 100), local("r7", "R7", 200)], [stored("R5", 0)], 6);
    expect(regions.find((r) => r.id === "r5")!.label).toBe("R8");
    expect(regions.find((r) => r.id === "r7")!.label).toBe("R7");
  });

  it("returns the same list when nothing changed", () => {
    const rs = [local("s-r1", "R1", 0, true)];
    expect(mergeServerRegions(rs, [stored("R1", 0)], 2).regions).toBe(rs);
  });
});
