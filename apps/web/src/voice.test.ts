import { Buffer } from "node:buffer";
import { describe, expect, it } from "vitest";
import { resample, wav16 } from "./voice";

function wavSeconds(b: Buffer): number | null {
  if (b.length < 44 || b.toString("latin1", 0, 4) !== "RIFF" || b.toString("latin1", 8, 12) !== "WAVE") return null;
  let off = 12;
  let byteRate = 0;
  while (off + 8 <= b.length) {
    const id = b.toString("latin1", off, off + 4);
    const size = b.readUInt32LE(off + 4);
    if (id === "fmt " && off + 16 <= b.length) byteRate = b.readUInt32LE(off + 16);
    if (id === "data") return byteRate ? Math.min(size, b.length - off - 8) / byteRate : null;
    off += 8 + size + (size % 2);
  }
  return null;
}

describe("push-to-talk recording", () => {
  it("downsamples 48 kHz speech to a 16 kHz WAV the backend accepts", async () => {
    // 1.5 s of a 440 Hz tone at 48 kHz, amplitude 0.5, plus a clipped sample.
    const x = Float32Array.from({ length: 72_000 }, (_, i) => 0.5 * Math.sin((2 * Math.PI * 440 * i) / 48_000));
    x[0] = 3;
    const pcm = resample(x, 48_000, 16_000);
    expect(pcm.length).toBe(24_000);
    const peak = pcm.slice(1).reduce((m, v) => Math.max(m, Math.abs(v)), 0);
    expect(peak).toBeGreaterThan(0.45); // a 3-sample box average barely attenuates 440 Hz
    expect(peak).toBeLessThan(0.5);
    const wav = Buffer.from(await wav16(pcm, 16_000).arrayBuffer());
    expect(wav.length).toBe(44 + 48_000);
    expect(wavSeconds(wav)).toBeCloseTo(1.5, 6);
    expect(wav.readInt16LE(44)).toBe(0x7fff); // the first average (3 + two small samples) / 3 clips to full scale
  });
});
