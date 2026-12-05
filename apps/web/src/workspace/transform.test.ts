import { describe, expect, it } from "vitest";
import {
  MAX_SCALE,
  MIN_SCALE,
  clampRectPosition,
  clampScale,
  fitView,
  imageRectToScreen,
  imageToScreen,
  panBy,
  pixelAt,
  rectFromImagePoints,
  screenRectToImage,
  screenToImage,
  snapRect,
  visiblePixelRange,
  zoomAt,
  zoomTo,
  type View,
} from "./transform";

const views: View[] = [
  { scale: 1, x: 0, y: 0 },
  { scale: 0.05, x: 300, y: -20 },
  { scale: 0.37, x: -12.5, y: 40.25 },
  { scale: 3, x: -1234.5, y: -987.25 },
  { scale: 4, x: 17, y: 3 },
  { scale: 32, x: -20000, y: -15000.75 },
];

const points = [
  { x: 0, y: 0 },
  { x: 12.5, y: 99.75 },
  { x: 1023, y: 1024 },
  { x: -50, y: 2000 },
];

describe("screen <-> image", () => {
  it("round-trips at several zoom/pan values", () => {
    for (const v of views) {
      for (const p of points) {
        const s = imageToScreen(v, p);
        const back = screenToImage(v, s);
        expect(back.x).toBeCloseTo(p.x, 9);
        expect(back.y).toBeCloseTo(p.y, 9);
        const s2 = imageToScreen(v, screenToImage(v, p));
        expect(s2.x).toBeCloseTo(p.x, 9);
        expect(s2.y).toBeCloseTo(p.y, 9);
      }
    }
  });

  it("maps known values", () => {
    const v: View = { scale: 3, x: 100, y: 50 };
    expect(screenToImage(v, { x: 400, y: 350 })).toEqual({ x: 100, y: 100 });
    expect(imageToScreen(v, { x: 10, y: 20 })).toEqual({ x: 130, y: 110 });
    expect(pixelAt(v, { x: 102.9, y: 52.9 })).toEqual({ x: 0, y: 0 });
    expect(pixelAt(v, { x: 99, y: 49 })).toEqual({ x: -1, y: -1 });
  });

  it("round-trips rects", () => {
    for (const v of views) {
      const r = { x: 10, y: 20, w: 30, h: 40 };
      const back = screenRectToImage(v, imageRectToScreen(v, r));
      expect(back.x).toBeCloseTo(r.x, 9);
      expect(back.y).toBeCloseTo(r.y, 9);
      expect(back.w).toBeCloseTo(r.w, 9);
      expect(back.h).toBeCloseTo(r.h, 9);
    }
  });
});

describe("zoom and pan", () => {
  it("clamps scale", () => {
    expect(clampScale(0.001)).toBe(MIN_SCALE);
    expect(clampScale(1000)).toBe(MAX_SCALE);
    expect(clampScale(2)).toBe(2);
  });

  it("keeps the image point under the anchor fixed", () => {
    for (const v of views) {
      const anchor = { x: 321.5, y: 210.25 };
      const before = screenToImage(v, anchor);
      for (const factor of [0.5, 1.1, 3, 10]) {
        const z = zoomAt(v, anchor, factor);
        const after = screenToImage(z, anchor);
        expect(after.x).toBeCloseTo(before.x, 6);
        expect(after.y).toBeCloseTo(before.y, 6);
        expect(z.scale).toBeGreaterThanOrEqual(MIN_SCALE);
        expect(z.scale).toBeLessThanOrEqual(MAX_SCALE);
      }
    }
  });

  it("clamps zoom and still keeps the anchor fixed", () => {
    const v: View = { scale: 20, x: 5, y: 5 };
    const z = zoomAt(v, { x: 100, y: 100 }, 10);
    expect(z.scale).toBe(MAX_SCALE);
    expect(screenToImage(z, { x: 100, y: 100 }).x).toBeCloseTo(screenToImage(v, { x: 100, y: 100 }).x, 9);
    expect(zoomTo(v, { x: 0, y: 0 }, 0).scale).toBe(MIN_SCALE);
  });

  it("pans", () => {
    expect(panBy({ scale: 2, x: 1, y: 2 }, 10, -5)).toEqual({ scale: 2, x: 11, y: -3 });
  });

  it("fits and centres", () => {
    const v = fitView(1000, 500, 1048, 1048, 24);
    expect(v.scale).toBeCloseTo(1, 9);
    expect(v.x).toBeCloseTo(24, 9);
    expect(v.y).toBeCloseTo(274, 9);
    const tiny = fitView(1, 1, 1000, 1000, 0);
    expect(tiny.scale).toBe(MAX_SCALE);
    const huge = fitView(100000, 100000, 100, 100, 0);
    expect(huge.scale).toBe(MIN_SCALE);
  });
});

describe("rect snapping and clamping", () => {
  it("rounds to pixel edges and normalises corner order", () => {
    expect(rectFromImagePoints({ x: 10.4, y: 20.6 }, { x: 5.5, y: 2.49 }, 100, 100)).toEqual({ x: 6, y: 2, w: 4, h: 19 });
  });

  it("clamps to image bounds", () => {
    expect(rectFromImagePoints({ x: -20, y: -3 }, { x: 150, y: 50 }, 100, 80)).toEqual({ x: 0, y: 0, w: 100, h: 50 });
    expect(rectFromImagePoints({ x: 90, y: 70 }, { x: 500, y: 500 }, 100, 80)).toEqual({ x: 90, y: 70, w: 10, h: 10 });
  });

  it("returns null for empty or fully outside rects", () => {
    expect(rectFromImagePoints({ x: 10.2, y: 10 }, { x: 10.4, y: 50 }, 100, 100)).toBeNull();
    expect(rectFromImagePoints({ x: -50, y: -50 }, { x: -10, y: -10 }, 100, 100)).toBeNull();
    expect(rectFromImagePoints({ x: 120, y: 10 }, { x: 150, y: 50 }, 100, 100)).toBeNull();
  });

  it("drag through a view gives the expected integer rect", () => {
    const v: View = { scale: 3, x: -100, y: -40 };
    const a = screenToImage(v, { x: 200, y: 110 });
    const b = screenToImage(v, { x: 350, y: 260 });
    expect(rectFromImagePoints(a, b, 1024, 1024)).toEqual({ x: 100, y: 50, w: 50, h: 50 });
  });

  it("snapRect rounds and clamps", () => {
    expect(snapRect({ x: 9.6, y: -2, w: 10.1, h: 500 }, 100, 100)).toEqual({ x: 10, y: 0, w: 10, h: 100 });
  });

  it("clampRectPosition keeps size and stays inside", () => {
    expect(clampRectPosition({ x: 95.4, y: -3, w: 10, h: 20 }, 100, 100)).toEqual({ x: 90, y: 0, w: 10, h: 20 });
    expect(clampRectPosition({ x: 12.6, y: 30.4, w: 10, h: 20 }, 100, 100)).toEqual({ x: 13, y: 30, w: 10, h: 20 });
    expect(clampRectPosition({ x: 5, y: 5, w: 500, h: 50 }, 100, 100)).toEqual({ x: 0, y: 5, w: 100, h: 50 });
  });

  it("visiblePixelRange covers the viewport and clamps to the image", () => {
    expect(visiblePixelRange({ scale: 4, x: -40.5, y: 0 }, 100, 100, 1000, 1000)).toEqual({ x0: 10, y0: 0, x1: 36, y1: 25 });
    expect(visiblePixelRange({ scale: 1, x: 50, y: 50 }, 1000, 1000, 64, 32)).toEqual({ x0: 0, y0: 0, x1: 64, y1: 32 });
  });
});
