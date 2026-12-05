/**
 * Browser audio for voice chat: push-to-talk capture to a 16 kHz mono WAV (kept in memory only), and a
 * player for the studio's streamed PCM16 speech (GET /api/voice/stream).
 */

/** Microphone capture needs a secure context (HTTPS or localhost); a reason when it is unavailable. */
export function micUnavailable(): string | null {
  if (!window.isSecureContext) return "The microphone needs HTTPS or localhost; this page is plain HTTP.";
  if (!navigator.mediaDevices?.getUserMedia || typeof AudioWorkletNode === "undefined") return "This browser cannot record audio.";
  return null;
}

const CAPTURE_WORKLET = `registerProcessor("capture", class extends AudioWorkletProcessor {
  process(inputs) { const c = inputs[0] && inputs[0][0]; if (c) this.port.postMessage(c.slice(0)); return true; }
});`;

const RATE = 16000;

/** One push-to-talk recording. The microphone is released when it stops. */
export class Recording {
  private chunks: Float32Array[] = [];
  private readonly stream: MediaStream;
  private readonly ctx: AudioContext;
  private constructor(stream: MediaStream, ctx: AudioContext) {
    this.stream = stream;
    this.ctx = ctx;
  }

  static async start(): Promise<Recording> {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true } });
    const ctx = new AudioContext();
    try {
      const url = URL.createObjectURL(new Blob([CAPTURE_WORKLET], { type: "application/javascript" }));
      await ctx.audioWorklet.addModule(url);
      URL.revokeObjectURL(url);
      const rec = new Recording(stream, ctx);
      const node = new AudioWorkletNode(ctx, "capture");
      node.port.onmessage = (e: MessageEvent<Float32Array>) => rec.chunks.push(e.data);
      ctx.createMediaStreamSource(stream).connect(node);
      return rec;
    } catch (e) {
      stream.getTracks().forEach((t) => t.stop());
      void ctx.close();
      throw e;
    }
  }

  /** Stop and return the recording as WAV with its duration in seconds. */
  async stop(): Promise<{ wav: Blob; seconds: number }> {
    this.stream.getTracks().forEach((t) => t.stop());
    const rate = this.ctx.sampleRate;
    await this.ctx.close();
    const n = this.chunks.reduce((s, c) => s + c.length, 0);
    const all = new Float32Array(n);
    let o = 0;
    for (const c of this.chunks) {
      all.set(c, o);
      o += c.length;
    }
    this.chunks = [];
    const pcm = resample(all, rate, RATE);
    return { wav: wav16(pcm, RATE), seconds: pcm.length / RATE };
  }
}

/** Linear resampling with a box average when downsampling (enough for speech recognition). */
export function resample(x: Float32Array, from: number, to: number): Float32Array {
  if (from === to) return x;
  const ratio = from / to;
  const out = new Float32Array(Math.floor(x.length / ratio));
  for (let i = 0; i < out.length; i++) {
    const a = i * ratio;
    const b = Math.min(x.length, a + ratio);
    let s = 0;
    let k = 0;
    for (let j = Math.floor(a); j < b; j++, k++) s += x[j]!;
    out[i] = k ? s / k : 0;
  }
  return out;
}

/** 16-bit PCM mono WAV. */
export function wav16(pcm: Float32Array, rate: number): Blob {
  const buf = new ArrayBuffer(44 + pcm.length * 2);
  const v = new DataView(buf);
  const str = (o: number, s: string) => [...s].forEach((ch, i) => v.setUint8(o + i, ch.charCodeAt(0)));
  str(0, "RIFF");
  v.setUint32(4, 36 + pcm.length * 2, true);
  str(8, "WAVEfmt ");
  v.setUint32(16, 16, true);
  v.setUint16(20, 1, true);
  v.setUint16(22, 1, true);
  v.setUint32(24, rate, true);
  v.setUint32(28, rate * 2, true);
  v.setUint16(32, 2, true);
  v.setUint16(34, 16, true);
  str(36, "data");
  v.setUint32(40, pcm.length * 2, true);
  for (let i = 0; i < pcm.length; i++) v.setInt16(44 + i * 2, Math.max(-1, Math.min(1, pcm[i]!)) * 0x7fff, true);
  return new Blob([buf], { type: "audio/wav" });
}

/** Lead time before the first chunk of a sentence plays, to absorb network jitter. */
const LEAD = 0.15;

/** Plays streamed PCM16 mono chunks back to back; flush() stops at once (barge-in). */
export class SpeechPlayer {
  readonly sampleRate: number;
  private readonly ctx: AudioContext;
  private next = 0;
  private sources = new Set<AudioBufferSourceNode>();

  constructor(sampleRate: number) {
    this.sampleRate = sampleRate;
    this.ctx = new AudioContext({ sampleRate });
  }

  /** Browsers start audio only after a user gesture; call from one (or retry on the next). */
  resume() {
    if (this.ctx.state === "suspended") void this.ctx.resume();
  }

  get playing(): boolean {
    return this.sources.size > 0;
  }

  push(base64: string) {
    const bytes = Uint8Array.from(atob(base64), (c) => c.charCodeAt(0));
    const n = bytes.length >> 1;
    if (!n) return;
    const view = new DataView(bytes.buffer);
    const buf = this.ctx.createBuffer(1, n, this.sampleRate);
    const ch = buf.getChannelData(0);
    for (let i = 0; i < n; i++) ch[i] = view.getInt16(i * 2, true) / 0x8000;
    const src = this.ctx.createBufferSource();
    src.buffer = buf;
    src.connect(this.ctx.destination);
    // Behind (first chunk, or the stream stalled): restart with a small lead instead of playing late chunks rushed.
    const now = this.ctx.currentTime;
    if (this.next < now) this.next = now + LEAD;
    src.start(this.next);
    this.next += buf.duration;
    this.sources.add(src);
    src.onended = () => this.sources.delete(src);
  }

  flush() {
    for (const s of this.sources) s.stop();
    this.sources.clear();
    this.next = 0;
  }

  close() {
    this.flush();
    void this.ctx.close();
  }
}
