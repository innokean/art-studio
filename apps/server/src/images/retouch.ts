import { blendPatch, featherFor, weightMap, type BlendOptions, type Shape } from "@editor/imaging/blend.ts";
import type { Raster, Rect } from "@editor/imaging/pixels.ts";

/**
 * Deterministic local retouching (no diffusion): filters, clone and warp applied inside region shapes.
 * Each operation edits a crop around the shapes and is blended with the shape weights, so pixels outside
 * shape + feather stay byte-identical.
 */

/** Crop around the shapes: their bounding box + feather + `pad`, inside the image. */
export function cropAround(shapes: Shape[], imgW: number, imgH: number, pad: number): Rect {
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  for (const s of shapes) {
    const f = featherFor(s) + 1 + pad;
    x0 = Math.min(x0, s.x - f);
    y0 = Math.min(y0, s.y - f);
    x1 = Math.max(x1, s.x + s.w + f);
    y1 = Math.max(y1, s.y + s.h + f);
  }
  const x = Math.max(0, Math.floor(x0)), y = Math.max(0, Math.floor(y0));
  return { x, y, w: Math.min(imgW, Math.ceil(x1)) - x, h: Math.min(imgH, Math.ceil(y1)) - y };
}

function crop(r: Raster, c: Rect): Raster {
  const data = Buffer.alloc(c.w * c.h * 4);
  for (let row = 0; row < c.h; row++) r.data.copy(data, row * c.w * 4, ((c.y + row) * r.width + c.x) * 4, ((c.y + row) * r.width + c.x + c.w) * 4);
  return { width: c.w, height: c.h, data };
}

/** Run `edit` on a crop around the shapes and blend the result back with the shape weights. */
function local(source: Raster, shapes: Shape[], pad: number, edit: (c: Raster, rect: Rect) => Raster, opts: BlendOptions): { out: Raster; crop: Rect } {
  const c = cropAround(shapes, source.width, source.height, pad);
  const src = crop(source, c);
  const { out: blended } = blendPatch(src, edit(src, c), weightMap(c, shapes), { toneMatch: false, membrane: false, keepUnchanged: false, ...opts });
  const out: Raster = { width: source.width, height: source.height, data: Buffer.from(source.data) };
  for (let row = 0; row < c.h; row++) blended.data.copy(out.data, ((c.y + row) * out.width + c.x) * 4, row * c.w * 4, (row + 1) * c.w * 4);
  return { out, crop: c };
}

const clamp8 = (v: number) => (v < 0 ? 0 : v > 255 ? 255 : Math.round(v));

function gaussianBlur(r: Raster, sigma: number): Float32Array {
  const { width: w, height: h } = r;
  const rad = Math.max(1, Math.ceil(2.5 * sigma));
  const k = Array.from({ length: 2 * rad + 1 }, (_, i) => Math.exp(-((i - rad) ** 2) / (2 * sigma * sigma)));
  const ks = k.reduce((a, b) => a + b, 0);
  const tmp = new Float32Array(w * h * 4), out = new Float32Array(w * h * 4);
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++)
      for (let c = 0; c < 4; c++) {
        let s = 0;
        for (let i = -rad; i <= rad; i++) s += k[i + rad]! * r.data[(y * w + Math.min(w - 1, Math.max(0, x + i))) * 4 + c]!;
        tmp[(y * w + x) * 4 + c] = s / ks;
      }
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++)
      for (let c = 0; c < 4; c++) {
        let s = 0;
        for (let i = -rad; i <= rad; i++) s += k[i + rad]! * tmp[(Math.min(h - 1, Math.max(0, y + i)) * w + x) * 4 + c]!;
        out[(y * w + x) * 4 + c] = s / ks;
      }
  return out;
}

/** Edge-preserving smoothing (bilateral): evens out skin, blotches and banding without blurring edges. */
function bilateral(r: Raster, sigmaS: number, sigmaR: number): Raster {
  const { width: w, height: h } = r;
  const rad = Math.ceil(2 * sigmaS);
  const out = Buffer.from(r.data);
  const ws = Array.from({ length: (2 * rad + 1) ** 2 }, (_, i) => Math.exp(-(((i % (2 * rad + 1)) - rad) ** 2 + (Math.floor(i / (2 * rad + 1)) - rad) ** 2) / (2 * sigmaS * sigmaS)));
  const inv = 1 / (2 * sigmaR * sigmaR);
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++) {
      const o = (y * w + x) * 4;
      let sr = 0, sg = 0, sb = 0, sw = 0;
      for (let dy = -rad; dy <= rad; dy++) {
        const yy = Math.min(h - 1, Math.max(0, y + dy));
        for (let dx = -rad; dx <= rad; dx++) {
          const p = (yy * w + Math.min(w - 1, Math.max(0, x + dx))) * 4;
          const d2 = (r.data[p]! - r.data[o]!) ** 2 + (r.data[p + 1]! - r.data[o + 1]!) ** 2 + (r.data[p + 2]! - r.data[o + 2]!) ** 2;
          const wt = ws[(dy + rad) * (2 * rad + 1) + dx + rad]! * Math.exp(-d2 * inv);
          sr += wt * r.data[p]!;
          sg += wt * r.data[p + 1]!;
          sb += wt * r.data[p + 2]!;
          sw += wt;
        }
      }
      out[o] = clamp8(sr / sw);
      out[o + 1] = clamp8(sg / sw);
      out[o + 2] = clamp8(sb / sw);
    }
  return { width: w, height: h, data: out };
}

function median(r: Raster, rad: number): Raster {
  const { width: w, height: h } = r;
  const out = Buffer.from(r.data);
  const buf: number[] = [];
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++)
      for (let c = 0; c < 3; c++) {
        buf.length = 0;
        for (let dy = -rad; dy <= rad; dy++) for (let dx = -rad; dx <= rad; dx++) buf.push(r.data[(Math.min(h - 1, Math.max(0, y + dy)) * w + Math.min(w - 1, Math.max(0, x + dx))) * 4 + c]!);
        buf.sort((a, b) => a - b);
        out[(y * w + x) * 4 + c] = buf[buf.length >> 1]!;
      }
  return { width: w, height: h, data: out };
}

export interface Adjustments {
  /** 0-1: edge-preserving smoothing strength. */
  smooth?: number;
  /** 0-1: noise removal (median) strength. */
  denoise?: number;
  /** 0-1: unsharp-mask amount. */
  sharpen?: number;
  /** -1..1: exposure, about ±1 stop at the ends. */
  brightness?: number;
  /** -1..1 */
  contrast?: number;
  /** -1..1: -1 = grey. */
  saturation?: number;
  /** -1..1: cooler (blue) to warmer (amber). */
  warmth?: number;
}

/** Filters and tonal changes inside the shapes, in the order denoise, smooth, sharpen, tone. */
export function adjust(source: Raster, shapes: Shape[], a: Adjustments): { out: Raster; crop: Rect } {
  const pad = 12;
  return local(
    source,
    shapes,
    pad,
    (c0) => {
      let c = c0;
      const mix = (from: Raster, to: Raster, t: number, detail?: Float32Array, dw = 0): Raster => {
        const d = Buffer.from(from.data);
        for (let i = 0; i < d.length; i++) if (i % 4 !== 3) d[i] = clamp8(from.data[i]! + t * (to.data[i]! - from.data[i]!) + (detail ? dw * detail[i]! : 0));
        return { ...from, data: d };
      };
      if (a.denoise) c = mix(c, median(c, a.denoise > 0.5 ? 2 : 1), Math.min(1, 2 * a.denoise));
      if (a.smooth) {
        // Frequency separation: mix toward a strong edge-preserving smooth (evens out blotches and mid-frequency
        // unevenness), then add back the finest grain (pores, film grain) so low amounts still look natural.
        const fine = gaussianBlur(c, 0.8);
        const grain = new Float32Array(c.data.length);
        for (let i = 0; i < grain.length; i++) grain[i] = c.data[i]! - fine[i]!;
        c = mix(c, bilateral(c, 3, 25), a.smooth, grain, 0.7 * (1 - a.smooth));
      }
      if (a.sharpen) {
        const b = gaussianBlur(c, 1.2);
        const d = Buffer.from(c.data);
        for (let i = 0; i < d.length; i++) if (i % 4 !== 3) d[i] = clamp8(c.data[i]! + 1.5 * a.sharpen * (c.data[i]! - b[i]!));
        c = { ...c, data: d };
      }
      const { brightness: br = 0, contrast: ct = 0, saturation: sat = 0, warmth: wm = 0 } = a;
      if (br || ct || sat || wm) {
        const gain = 2 ** br, k = 1 + ct * (ct > 0 ? 1 : 0.5), s = 1 + sat;
        const tint = [1 + 0.08 * wm, 1, 1 - 0.08 * wm];
        let mean = 0;
        for (let i = 0; i < c.data.length; i += 4) mean += 0.2126 * c.data[i]! + 0.7152 * c.data[i + 1]! + 0.0722 * c.data[i + 2]!;
        mean /= c.data.length / 4;
        const d = Buffer.from(c.data);
        for (let i = 0; i < d.length; i += 4) {
          const rgb = [0, 1, 2].map((ch) => c.data[i + ch]! * gain * tint[ch]!);
          const l = 0.2126 * rgb[0]! + 0.7152 * rgb[1]! + 0.0722 * rgb[2]!;
          for (let ch = 0; ch < 3; ch++) d[i + ch] = clamp8((l + (rgb[ch]! - l) * s - mean * gain) * k + mean * gain);
        }
        c = { ...c, data: d };
      }
      return c;
    },
    {},
  );
}

/**
 * Clone: fill the shapes with pixels from `offset` away (source = target - offset), membrane-blended so the patch
 * takes on the brightness and colour of its new border (the low-frequency part of Poisson cloning).
 * Without an offset, the best nearby source is searched: the offset whose surroundings match the target's
 * surroundings best (sum of squared differences on a ring around the shapes), not overlapping the shapes.
 */
export function clone(source: Raster, shapes: Shape[], offset?: { dx: number; dy: number }): { out: Raster; crop: Rect; offset: { dx: number; dy: number } } {
  const pad = 10;
  const c = cropAround(shapes, source.width, source.height, pad);
  const d = offset ?? findCloneSource(source, shapes, c);
  if (c.x - d.dx < 0 || c.y - d.dy < 0 || c.x + c.w - d.dx > source.width || c.y + c.h - d.dy > source.height) throw new Error("clone source lies outside the image");
  const r = local(source, shapes, pad, (_src, rect) => crop(source, { x: rect.x - d.dx, y: rect.y - d.dy, w: rect.w, h: rect.h }), { membrane: true });
  return { ...r, offset: d };
}

function findCloneSource(source: Raster, shapes: Shape[], c: Rect): { dx: number; dy: number } {
  const W = weightMap(c, shapes);
  // ring: crop pixels outside shape + feather (subsampled), for matching the surroundings
  const ring: number[] = [];
  for (let y = 0; y < c.h; y += 2) for (let x = (y >> 1) % 2; x < c.w; x += 2) if (W[y * c.w + x] === 0) ring.push(y * c.w + x);
  // near ring: at most 5 px outside shape + feather, for what the fill should look like (far edges excluded)
  const grow = (s: Shape): Shape => (s.kind === "rect" ? { ...s, x: s.x - 5, y: s.y - 5, w: s.w + 10, h: s.h + 10 } : { ...s, strokes: s.strokes.map((k) => ({ ...k, r: k.r + 5 })) });
  const W2 = weightMap(c, shapes.map(grow));
  const near = ring.filter((i) => W2[i]! > 0);
  const inner: number[] = [];
  for (let y = 0; y < c.h; y += 2) for (let x = (y >> 1) % 2; x < c.w; x += 2) if (W[y * c.w + x]! > 0) inner.push(y * c.w + x);
  const S = source.data, iw = source.width;
  const L = (o: number) => 0.2126 * S[o]! + 0.7152 * S[o + 1]! + 0.0722 * S[o + 2]!;
  const at = (i: number, dx: number, dy: number) => ((c.y + Math.floor(i / c.w) - dy) * iw + (c.x + (i % c.w) - dx)) * 4;
  const stats = (idx: number[], dx: number, dy: number) => {
    let m = 0, q = 0;
    for (const i of idx) {
      const l = L(at(i, dx, dy));
      m += l;
      q += l * l;
    }
    m /= idx.length;
    return [m, Math.sqrt(Math.max(0, q / idx.length - m * m))] as const;
  };
  const [ringMean, ringStd] = stats(near.length >= 20 ? near : ring, 0, 0);
  const score = (dx: number, dy: number) => {
    if (c.x - dx < 0 || c.y - dy < 0 || c.x + c.w - dx > source.width || c.y + c.h - dy > source.height) return Infinity;
    if (Math.abs(dx) < c.w && Math.abs(dy) < c.h) return Infinity; // source crop would overlap the target crop
    let s = 0;
    for (const i of ring) {
      const a = at(i, 0, 0), b = at(i, dx, dy);
      s += (S[a]! - S[b]!) ** 2 + (S[a + 1]! - S[b + 1]!) ** 2 + (S[a + 2]! - S[b + 2]!) ** 2;
    }
    s /= ring.length;
    // The copied content itself should look like the target's surroundings (no highlight, edge or object in it).
    const [m, sd] = stats(inner, dx, dy);
    let outliers = 0;
    for (const i of inner) if (Math.abs(L(at(i, dx, dy)) - ringMean) > 2.5 * ringStd + 12) outliers++;
    s += 3 * ((m - ringMean) ** 2 + (sd - ringStd) ** 2) + (3000 * outliers) / inner.length;
    // slight preference for nearby sources (lighting and perspective match better)
    return s * (1 + Math.hypot(dx, dy) / (8 * Math.max(c.w, c.h)));
  };
  const R = 3 * Math.max(c.w, c.h), step = Math.max(1, Math.round(Math.max(c.w, c.h) / 10));
  let best = { dx: 0, dy: 0, s: Infinity };
  for (let dy = -R; dy <= R; dy += step)
    for (let dx = -R; dx <= R; dx += step) {
      const s = score(dx, dy);
      if (s < best.s) best = { dx, dy, s };
    }
  if (best.s === Infinity) throw new Error("no clone source found near the region");
  const coarse = best;
  for (let dy = coarse.dy - step; dy <= coarse.dy + step; dy++)
    for (let dx = coarse.dx - step; dx <= coarse.dx + step; dx++) {
      const s = score(dx, dy);
      if (s < best.s) best = { dx, dy, s };
    }
  return { dx: best.dx, dy: best.dy };
}

type Pt = [number, number];

/**
 * Straighten: where does the structure that should run along the chord between the line's ends actually lie?
 * The luminance profile across the chord at each interior point is matched (normalised cross-correlation)
 * against the mean profile at the two ends, so the whole cross-section (all parallel stripes of a frame or a
 * seam) is tracked. It is sampled densely along the chord, so only the ends the caller gives matter.
 * Returns control points `from` (actual positions) and `to` (on the chord).
 */
export function straightenPoints(r: Raster, line: Pt[], radius = 14, half = 12): { from: Pt[]; to: Pt[] } {
  const [ax, ay] = line[0]!, [bx, by] = line[line.length - 1]!;
  const len = Math.hypot(bx - ax, by - ay) || 1;
  const ux = (bx - ax) / len, uy = (by - ay) / len, nx = -uy, ny = ux;
  const L = (x: number, y: number) => {
    const x0 = Math.max(0, Math.min(r.width - 2, Math.floor(x))), y0 = Math.max(0, Math.min(r.height - 2, Math.floor(y)));
    const tx = Math.max(0, Math.min(1, x - x0)), ty = Math.max(0, Math.min(1, y - y0));
    const l = (xx: number, yy: number) => {
      const o = (yy * r.width + xx) * 4;
      return 0.2126 * r.data[o]! + 0.7152 * r.data[o + 1]! + 0.0722 * r.data[o + 2]!;
    };
    return (l(x0, y0) * (1 - tx) + l(x0 + 1, y0) * tx) * (1 - ty) + (l(x0, y0 + 1) * (1 - tx) + l(x0 + 1, y0 + 1) * tx) * ty;
  };
  // profile across the chord at (x, y), averaged over 5 px along it
  const profile = (x: number, y: number, from: number, to: number) => {
    const p: number[] = [];
    for (let s = from; s <= to; s += 0.5) {
      let v = 0;
      for (let u = -2; u <= 2; u++) v += L(x + s * nx + u * ux, y + s * ny + u * uy);
      p.push(v / 5);
    }
    return p;
  };
  const ref = profile(ax, ay, -half, half).map((v, i) => (v + profile(bx, by, -half, half)[i]!) / 2);
  const ncc = (a: number[], b: number[]) => {
    const ma = a.reduce((s, v) => s + v, 0) / a.length, mb = b.reduce((s, v) => s + v, 0) / b.length;
    let num = 0, da = 0, db = 0;
    for (let i = 0; i < a.length; i++) (num += (a[i]! - ma) * (b[i]! - mb)), (da += (a[i]! - ma) ** 2), (db += (b[i]! - mb) ** 2);
    return num / Math.sqrt(da * db || 1);
  };
  const n = Math.max(2, Math.round(len / Math.max(6, len / 32)));
  const ds: number[] = [];
  for (let k = 0; k <= n; k++) {
    const cx = ax + (k / n) * (bx - ax), cy = ay + (k / n) * (by - ay); // chord position
    let d = 0;
    if (k > 0 && k < n) {
      const wide = profile(cx, cy, -half - radius, half + radius);
      let best = -2;
      for (let o = 0; o <= 4 * radius; o++) {
        const c = ncc(wide.slice(o, o + ref.length), ref);
        const off = (o - 2 * radius) / 2;
        if (c > best + 1e-9 || (Math.abs(c - best) <= 1e-9 && Math.abs(off) < Math.abs(d))) (best = c), (d = off);
      }
    }
    ds.push(d);
  }
  // median of 3 rejects single mismatches
  const med = ds.map((d, k) => (k === 0 || k === n ? d : [ds[k - 1]!, d, ds[k + 1]!].sort((a, b) => a - b)[1]!));
  const from: Pt[] = [], to: Pt[] = [];
  med.forEach((d, k) => {
    const cx = ax + (k / n) * (bx - ax), cy = ay + (k / n) * (by - ay);
    from.push([cx + d * nx, cy + d * ny]);
    to.push([cx, cy]);
  });
  return { from, to };
}

/** Target positions that put interior points of a should-be-straight line onto the chord between its ends. */
export function straightenTargets(line: Pt[]): Pt[] {
  const [ax, ay] = line[0]!, [bx, by] = line[line.length - 1]!;
  const vx = bx - ax, vy = by - ay, len2 = vx * vx + vy * vy || 1;
  return line.map(([x, y]) => {
    const t = ((x - ax) * vx + (y - ay) * vy) / len2;
    return [ax + t * vx, ay + t * vy];
  });
}

/**
 * Warp: move control points `from` to `to` (image pixels) with a thin-plate spline; the border of the crop is
 * pinned, so the deformation stays local and fades out in the feather.
 */
export function warp(source: Raster, shapes: Shape[], from: Pt[], to: Pt[]): { out: Raster; crop: Rect } {
  if (from.length !== to.length || from.length === 0) throw new Error("warp needs matching from/to points");
  const pad = 6;
  return local(
    source,
    shapes,
    pad,
    (src, c) => {
      // pins along the shapes' bounding box + feather, so nothing moves at the blend border
      const pins: Pt[] = [];
      const bx0 = Math.min(...shapes.map((s) => s.x - featherFor(s))), by0 = Math.min(...shapes.map((s) => s.y - featherFor(s)));
      const bx1 = Math.max(...shapes.map((s) => s.x + s.w + featherFor(s))), by1 = Math.max(...shapes.map((s) => s.y + s.h + featherFor(s)));
      for (let i = 0; i < 8; i++) {
        const t = i / 8; // each side from its start corner, so no pin repeats (duplicates make the spline singular)
        pins.push([bx0 + t * (bx1 - bx0), by0], [bx1, by0 + t * (by1 - by0)], [bx1 - t * (bx1 - bx0), by1], [bx0, by1 - t * (by1 - by0)]);
      }
      // inverse map: for each output pixel find where it came from (spline from `to` to `from`)
      const ctrl = [...to, ...pins], vals = [...from, ...pins];
      const fx = tps(ctrl, vals.map((p) => p[0])), fy = tps(ctrl, vals.map((p) => p[1]));
      const out = Buffer.from(src.data);
      for (let y = 0; y < c.h; y++)
        for (let x = 0; x < c.w; x++) {
          const X = c.x + x + 0.5, Y = c.y + y + 0.5;
          const sx = fx(X, Y) - 0.5 - c.x, sy = fy(X, Y) - 0.5 - c.y;
          sampleBilinear(src, sx, sy, out, (y * c.w + x) * 4);
        }
      return { width: c.w, height: c.h, data: out };
    },
    {},
  );
}

function sampleBilinear(r: Raster, x: number, y: number, out: Buffer, o: number) {
  const x0 = Math.max(0, Math.min(r.width - 1, Math.floor(x))), y0 = Math.max(0, Math.min(r.height - 1, Math.floor(y)));
  const x1 = Math.min(r.width - 1, x0 + 1), y1 = Math.min(r.height - 1, y0 + 1);
  const tx = Math.max(0, Math.min(1, x - x0)), ty = Math.max(0, Math.min(1, y - y0));
  for (let c = 0; c < 4; c++) {
    const a = r.data[(y0 * r.width + x0) * 4 + c]!, b = r.data[(y0 * r.width + x1) * 4 + c]!;
    const d = r.data[(y1 * r.width + x0) * 4 + c]!, e = r.data[(y1 * r.width + x1) * 4 + c]!;
    out[o + c] = clamp8((a * (1 - tx) + b * tx) * (1 - ty) + (d * (1 - tx) + e * tx) * ty);
  }
}

/** Thin-plate spline interpolating `v` at points `p`; returns f(x, y). */
function tps(p: Pt[], v: number[]): (x: number, y: number) => number {
  const n = p.length;
  const U = (r2: number) => (r2 === 0 ? 0 : r2 * Math.log(r2));
  const m = n + 3;
  const A = Array.from({ length: m }, () => new Float64Array(m + 1));
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) A[i]![j] = U((p[i]![0] - p[j]![0]) ** 2 + (p[i]![1] - p[j]![1]) ** 2);
    A[i]![n] = A[n]![i] = 1;
    A[i]![n + 1] = A[n + 1]![i] = p[i]![0];
    A[i]![n + 2] = A[n + 2]![i] = p[i]![1];
    A[i]![m] = v[i]!;
  }
  // Gaussian elimination with partial pivoting
  for (let col = 0; col < m; col++) {
    let piv = col;
    for (let r = col + 1; r < m; r++) if (Math.abs(A[r]![col]!) > Math.abs(A[piv]![col]!)) piv = r;
    [A[col], A[piv]] = [A[piv]!, A[col]!];
    const d = A[col]![col]! || 1e-12;
    for (let r = 0; r < m; r++) {
      if (r === col) continue;
      const f = A[r]![col]! / d;
      if (f) for (let k = col; k <= m; k++) A[r]![k]! -= f * A[col]![k]!;
    }
  }
  const sol = A.map((row, i) => row[m]! / (row[i]! || 1e-12));
  return (x, y) => {
    let s = sol[n]! + sol[n + 1]! * x + sol[n + 2]! * y;
    for (let i = 0; i < n; i++) s += sol[i]! * U((x - p[i]![0]) ** 2 + (y - p[i]![1]) ** 2);
    return s;
  };
}
