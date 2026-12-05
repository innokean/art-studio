import type { Raster, Rect } from "./pixels.ts";

/**
 * Blending a re-rendered patch back into the source (plan §9.1 "blend area").
 *
 * Diffusion edits come back slightly brighter/darker or colour-shifted as a whole (VAE round trip, re-lighting).
 * The model re-renders the margin around the user's shapes too and was told to keep it unchanged, so any
 * difference there is the model's own shift. We use it to:
 *  1. tone-match: fit a per-channel gain/offset that maps the model's margin onto the original margin;
 *  2. membrane-correct: interpolate the remaining low-frequency difference along the shape border smoothly
 *     across the patch (harmonic interpolation, the low-frequency part of Poisson blending);
 *  3. keep unchanged pixels: where the corrected patch hardly differs from the original, use the original.
 * Outside shape + feather the source stays byte-identical by construction (weight 0).
 */

export type Stroke = { points: [number, number][]; r: number };
export type Shape = ({ kind: "rect" } | { kind: "strokes"; strokes: Stroke[] }) & Rect;

export function featherFor(s: Shape): number {
  if (s.kind === "strokes") {
    const r = Math.max(...s.strokes.map((k) => k.r));
    return Math.min(16, Math.max(2, Math.round(r * 0.75)));
  }
  return Math.min(24, Math.max(4, Math.round(0.06 * Math.min(s.w, s.h))));
}

/**
 * Blend weight per pixel of `crop` (image coordinates in, crop-local map out): 1 inside a shape, linear falloff
 * over the shape's feather outside it, exactly 0 beyond.
 */
export function weightMap(crop: Rect, shapes: Shape[]): Float32Array {
  const W = new Float32Array(crop.w * crop.h);
  const put = (x: number, y: number, w: number) => {
    const i = (y - crop.y) * crop.w + (x - crop.x);
    if (w > W[i]!) W[i] = w;
  };
  for (const s of shapes) {
    const f = featherFor(s);
    if (s.kind === "rect") {
      const x0 = Math.max(crop.x, s.x - f), y0 = Math.max(crop.y, s.y - f);
      const x1 = Math.min(crop.x + crop.w, s.x + s.w + f), y1 = Math.min(crop.y + crop.h, s.y + s.h + f);
      for (let y = y0; y < y1; y++) {
        const dy = y < s.y ? s.y - y : y >= s.y + s.h ? y - (s.y + s.h - 1) : 0;
        for (let x = x0; x < x1; x++) {
          const dx = x < s.x ? s.x - x : x >= s.x + s.w ? x - (s.x + s.w - 1) : 0;
          const d = Math.max(dx, dy);
          put(x, y, d === 0 ? 1 : Math.max(0, 1 - d / (f + 1)));
        }
      }
    } else {
      for (const k of s.strokes) {
        const pts = k.points.length === 1 ? [k.points[0]!, k.points[0]!] : k.points;
        for (let i = 0; i + 1 < pts.length; i++) {
          const [ax, ay] = pts[i]!, [bx, by] = pts[i + 1]!;
          const reach = k.r + f + 1;
          const x0 = Math.max(crop.x, Math.floor(Math.min(ax, bx) - reach)), x1 = Math.min(crop.x + crop.w, Math.ceil(Math.max(ax, bx) + reach));
          const y0 = Math.max(crop.y, Math.floor(Math.min(ay, by) - reach)), y1 = Math.min(crop.y + crop.h, Math.ceil(Math.max(ay, by) + reach));
          const vx = bx - ax, vy = by - ay, len2 = vx * vx + vy * vy;
          for (let y = y0; y < y1; y++) {
            for (let x = x0; x < x1; x++) {
              const px = x + 0.5, py = y + 0.5;
              const t = len2 === 0 ? 0 : Math.max(0, Math.min(1, ((px - ax) * vx + (py - ay) * vy) / len2));
              const d = Math.hypot(px - (ax + t * vx), py - (ay + t * vy)) - k.r;
              if (d <= 0) put(x, y, 1);
              else if (d < f + 1) put(x, y, 1 - d / (f + 1));
            }
          }
        }
      }
    }
  }
  return W;
}

export interface BlendStats {
  /** Per-channel (R, G, B) gain and offset applied to the patch; [1,1,1]/[0,0,0] when not fitted. */
  gain: number[];
  offset: number[];
  /** Mean absolute membrane correction inside the shapes (0–255 units). */
  membrane: number;
  /** Fraction of shape pixels that kept the original because the corrected patch matched it. */
  keptOriginal: number;
  /** Mean luminance difference patch − original over the margin, before correction (0–255 units). */
  marginShift: number;
}

export interface BlendOptions {
  toneMatch?: boolean;
  membrane?: boolean;
  keepUnchanged?: boolean;
}

/**
 * Blend `edit` (crop-sized) into `source` (crop-sized) with weights `W`. All three rasters/maps share the crop's
 * size. Returns the blended crop; pixels with W = 0 are copied from `source` byte for byte.
 */
export function blendPatch(source: Raster, edit: Raster, W: Float32Array, opts: BlendOptions = {}): { out: Raster; stats: BlendStats } {
  const { width: w, height: h } = source;
  const n = w * h;
  if (edit.width !== w || edit.height !== h || W.length !== n) throw new Error("blendPatch: size mismatch");
  const toneMatch = opts.toneMatch ?? true, membrane = opts.membrane ?? true, keep = opts.keepUnchanged ?? true;
  const S = source.data, E = new Float32Array(n * 4);
  for (let i = 0; i < n * 4; i++) E[i] = edit.data[i]!;
  const stats: BlendStats = { gain: [1, 1, 1], offset: [0, 0, 0], membrane: 0, keptOriginal: 0, marginShift: 0 };

  // Margin: opaque crop pixels outside every shape + feather (transparent pixels carry arbitrary RGB).
  const margin: number[] = [];
  for (let i = 0; i < n; i++) {
    if (W[i] === 0 && S[i * 4 + 3] === 255 && edit.data[i * 4 + 3] === 255) margin.push(i);
  }
  if (margin.length) {
    let d = 0;
    for (const i of margin) d += lum(E, i * 4) - lum(S, i * 4);
    stats.marginShift = d / margin.length;
  }

  // 1. Per-channel gain/offset fitted on the margin (trimmed least squares via O(N) 512-bin histogram).
  if (toneMatch && margin.length >= 400) {
    const hist = new Uint32Array(512);
    for (let c = 0; c < 3; c++) {
      let [a, b] = fit(margin, (i) => E[i * 4 + c]!, (i) => S[i * 4 + c]!);
      hist.fill(0);
      for (const i of margin) {
        const err = Math.abs(a * E[i * 4 + c]! + b - S[i * 4 + c]!);
        hist[Math.min(511, Math.floor(err * 2))]!++;
      }
      const target = Math.floor(margin.length * 0.8);
      let acc = 0, cutBin = 511;
      for (let k = 0; k < 512; k++) {
        acc += hist[k]!;
        if (acc > target) {
          cutBin = k;
          break;
        }
      }
      const cut = (cutBin + 1) / 2;
      const kept = margin.filter((i) => Math.abs(a * E[i * 4 + c]! + b - S[i * 4 + c]!) <= cut);
      [a, b] = fit(kept, (i) => E[i * 4 + c]!, (i) => S[i * 4 + c]!);
      a = Math.min(1.33, Math.max(0.75, a));
      stats.gain[c] = round3(a);
      stats.offset[c] = round3(b);
      for (let i = 0; i < n; i++) E[i * 4 + c] = a * E[i * 4 + c]! + b;
    }
  }

  // 2. Membrane: harmonic interpolation of the remaining margin difference on a coarse grid, added inside.
  if (membrane && margin.length) {
    const g = Math.max(2, Math.ceil(Math.max(w, h) / 96));
    const gw = Math.ceil(w / g), gh = Math.ceil(h / g);
    for (let c = 0; c < 3; c++) {
      const val = new Float32Array(gw * gh), known = new Uint8Array(gw * gh);
      const sum = new Float32Array(gw * gh), cnt = new Float32Array(gw * gh), inside = new Uint8Array(gw * gh);
      for (let y = 0; y < h; y++)
        for (let x = 0; x < w; x++) {
          const i = y * w + x, cell = Math.floor(y / g) * gw + Math.floor(x / g);
          if (W[i]! > 0) inside[cell] = 1;
          else if (S[i * 4 + 3] === 255 && edit.data[i * 4 + 3] === 255) {
            sum[cell] += S[i * 4 + c]! - E[i * 4 + c]!;
            cnt[cell]++;
          }
        }
      let anyKnown = false;
      for (let k = 0; k < gw * gh; k++)
        if (!inside[k] && cnt[k]! > 0) {
          known[k] = 1;
          val[k] = sum[k]! / cnt[k]!;
          anyKnown = true;
        }
      if (!anyKnown) continue;
      for (let it = 0; it < 4 * (gw + gh); it++) {
        for (let gy = 0; gy < gh; gy++)
          for (let gx = 0; gx < gw; gx++) {
            const k = gy * gw + gx;
            if (known[k]) continue;
            let s = 0, m = 0;
            if (gx > 0) (s += val[k - 1]!), m++;
            if (gx < gw - 1) (s += val[k + 1]!), m++;
            if (gy > 0) (s += val[k - gw]!), m++;
            if (gy < gh - 1) (s += val[k + gw]!), m++;
            val[k] = s / m;
          }
      }
      let total = 0, count = 0;
      for (let y = 0; y < h; y++)
        for (let x = 0; x < w; x++) {
          const i = y * w + x;
          if (W[i] === 0) continue;
          // bilinear sample of the grid at the pixel centre
          const fx = Math.min(gw - 1, Math.max(0, (x + 0.5) / g - 0.5)), fy = Math.min(gh - 1, Math.max(0, (y + 0.5) / g - 0.5));
          const x0 = Math.floor(fx), y0 = Math.floor(fy), x1 = Math.min(gw - 1, x0 + 1), y1 = Math.min(gh - 1, y0 + 1);
          const tx = fx - x0, ty = fy - y0;
          const v = (val[y0 * gw + x0]! * (1 - tx) + val[y0 * gw + x1]! * tx) * (1 - ty) + (val[y1 * gw + x0]! * (1 - tx) + val[y1 * gw + x1]! * tx) * ty;
          E[i * 4 + c] += v;
          total += Math.abs(v);
          count++;
        }
      stats.membrane += count ? total / count / 3 : 0;
    }
    stats.membrane = round3(stats.membrane);
  }

  // 3. Keep the original where the corrected patch matches it (blurred premultiplied-RGBA max-channel difference).
  const Wf = new Float32Array(W);
  if (keep) {
    const diff = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      if (W[i]! <= 0) continue;
      const o = i * 4;
      const aS = S[o + 3]! / 255;
      const aE = Math.max(0, Math.min(255, E[o + 3]!)) / 255;
      diff[i] = Math.max(
        Math.abs(Math.max(0, Math.min(255, E[o]!)) * aE - S[o]! * aS),
        Math.abs(Math.max(0, Math.min(255, E[o + 1]!)) * aE - S[o + 1]! * aS),
        Math.abs(Math.max(0, Math.min(255, E[o + 2]!)) * aE - S[o + 2]! * aS),
        Math.abs(E[o + 3]! - S[o + 3]!),
      );
    }
    const blurred = boxBlur(boxBlur(diff, w, h, 2), w, h, 2);
    // Changed areas grow by a few pixels so object edges never fall back to the original mid-stroke.
    const changed = dilate(blurred.map((d) => smoothstep(5, 14, d)), w, h, 3);
    const soft = boxBlur(changed, w, h, 2);
    let inside = 0, keptSum = 0;
    for (let i = 0; i < n; i++) {
      if (W[i] === 0) continue;
      inside++;
      keptSum += 1 - soft[i]!;
      Wf[i] = W[i]! * soft[i]!;
    }
    stats.keptOriginal = inside ? round3(keptSum / inside) : 0;
  }

  // Blend in premultiplied alpha space so transparent pixels next to opaque edits never form dark halos.
  const out: Raster = { width: w, height: h, data: Buffer.from(S) };
  for (let i = 0; i < n; i++) {
    const wt = Wf[i]!;
    if (wt <= 0) continue;
    const o = i * 4;
    const aS = S[o + 3]! / 255;
    const aE = Math.max(0, Math.min(255, E[o + 3]!)) / 255;
    const aOut = aS * (1 - wt) + aE * wt;
    out.data[o + 3] = Math.max(0, Math.min(255, Math.round(aOut * 255)));
    if (aOut <= 1e-6) {
      out.data[o] = out.data[o + 1] = out.data[o + 2] = 0;
    } else {
      for (let c = 0; c < 3; c++) {
        const pS = S[o + c]! * aS;
        const pE = Math.max(0, Math.min(255, E[o + c]!)) * aE;
        const v = (pS * (1 - wt) + pE * wt) / aOut;
        out.data[o + c] = Math.max(0, Math.min(255, Math.round(v)));
      }
    }
  }
  stats.marginShift = round3(stats.marginShift);
  return { out, stats };
}

const lum = (d: ArrayLike<number>, o: number) => 0.2126 * d[o]! + 0.7152 * d[o + 1]! + 0.0722 * d[o + 2]!;
const round3 = (v: number) => Math.round(v * 1000) / 1000;
const smoothstep = (a: number, b: number, v: number) => {
  const t = Math.max(0, Math.min(1, (v - a) / (b - a)));
  return t * t * (3 - 2 * t);
};

/** Least squares y ≈ a·x + b over the given pixel indices. */
function fit(idx: number[], x: (i: number) => number, y: (i: number) => number): [number, number] {
  let sx = 0, sy = 0, sxx = 0, sxy = 0;
  for (const i of idx) {
    const a = x(i), b = y(i);
    sx += a;
    sy += b;
    sxx += a * a;
    sxy += a * b;
  }
  const m = idx.length, den = m * sxx - sx * sx;
  if (m === 0) return [1, 0];
  if (Math.abs(den) < 1e-6) return [1, (sy - sx) / m];
  const a = (m * sxy - sx * sy) / den;
  return [a, (sy - a * sx) / m];
}

function boxBlur(src: Float32Array, w: number, h: number, r: number): Float32Array {
  const tmp = new Float32Array(src.length), out = new Float32Array(src.length);
  for (let y = 0; y < h; y++) {
    let acc = 0;
    for (let x = -r; x <= r; x++) acc += src[y * w + Math.min(w - 1, Math.max(0, x))]!;
    for (let x = 0; x < w; x++) {
      tmp[y * w + x] = acc / (2 * r + 1);
      acc += src[y * w + Math.min(w - 1, x + r + 1)]! - src[y * w + Math.max(0, x - r)]!;
    }
  }
  for (let x = 0; x < w; x++) {
    let acc = 0;
    for (let y = -r; y <= r; y++) acc += tmp[Math.min(h - 1, Math.max(0, y)) * w + x]!;
    for (let y = 0; y < h; y++) {
      out[y * w + x] = acc / (2 * r + 1);
      acc += tmp[Math.min(h - 1, y + r + 1) * w + x]! - tmp[Math.max(0, y - r) * w + x]!;
    }
  }
  return out;
}

function dilate(src: Float32Array, w: number, h: number, r: number): Float32Array {
  const tmp = new Float32Array(src.length), out = new Float32Array(src.length);
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++) {
      let m = 0;
      for (let k = Math.max(0, x - r); k <= Math.min(w - 1, x + r); k++) m = Math.max(m, src[y * w + k]!);
      tmp[y * w + x] = m;
    }
  for (let x = 0; x < w; x++)
    for (let y = 0; y < h; y++) {
      let m = 0;
      for (let k = Math.max(0, y - r); k <= Math.min(h - 1, y + r); k++) m = Math.max(m, tmp[k * w + x]!);
      out[y * w + x] = m;
    }
  return out;
}
