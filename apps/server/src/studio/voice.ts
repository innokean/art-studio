import type { VoiceEvent, VoiceSettings } from "@editor/schema";
import { BackendError, type BackendClient } from "../backend.ts";

/**
 * Voice for the studio (spec: 2026-11-27 TTS/STT plan §2.5). Transcription turns an utterance into
 * text for the ordinary chat path. Speech follows the assistant's answer while it is generated: the
 * text is cut into speakable sentences, each is synthesized in order as streamed PCM16, and the audio
 * is fanned out to the browsers listening on /api/voice/stream. Recordings and synthesized audio live
 * only in memory for as long as they are processed; nothing is stored or logged.
 */

const ABBREVIATIONS = new Set(["e.g", "i.e", "etc", "vs", "mr", "mrs", "ms", "dr", "st", "no", "fig", "approx", "cf"]);

/** Markdown and other things that should not be read aloud, removed from one unit of text. */
export function speakable(s: string): string {
  return s
    .replace(/!\[[^\]]*\]\([^)]*\)/g, "") // images
    .replace(/\[([^\]]+)\]\([^)]*\)/g, "$1") // links keep their text
    .replace(/https?:\/\/\S+/g, "a link")
    .replace(/`([^`]*)`/g, "$1")
    .replace(/^\s*((#{1,6}|>|[-*+]|\d+[.)])\s+)+/, "")
    .replace(/(\*\*|__|\*|_|~~)(?=\S)([^*_~]+?)\1/g, "$2")
    .replace(/[*#|]/g, " ")
    .replace(/\s+/g, " ")
    .trim();
}

/**
 * Cuts streamed text into sentences worth one speech request each: at sentence ends (not after
 * abbreviations or inside decimals), at line ends (headings, list items) and around code blocks,
 * which are skipped. The first piece of a message goes out at once (it decides when audio starts);
 * later fragments shorter than `minChars` are merged with the next; none is longer than `maxChars`
 * (long sentences are cut at a comma or space).
 */
export class SpeechChunker {
  private buf = "";
  private inCode = false;
  private carry = "";
  private first = true;
  private readonly minChars: number;
  private readonly maxChars: number;

  constructor(minChars = 40, maxChars = 400) {
    this.minChars = minChars;
    this.maxChars = maxChars;
  }

  push(text: string): string[] {
    this.buf += text;
    return this.cut(false);
  }

  /** The end of the message: everything left. */
  flush(): string[] {
    const out = this.cut(true);
    if (this.carry) out.push(...this.split(this.carry));
    this.carry = "";
    this.buf = "";
    this.inCode = false;
    this.first = true;
    return out;
  }

  private cut(final: boolean): string[] {
    const out: string[] = [];
    for (;;) {
      if (this.inCode) {
        const close = this.buf.indexOf("```");
        if (close < 0) {
          // Keep only a possible partial fence at the end.
          this.buf = final ? "" : this.buf.slice(-2);
          return out;
        }
        this.buf = this.buf.slice(close + 3);
        this.inCode = false;
        continue;
      }
      const end = this.boundary(final);
      if (end === null) return out;
      const unit = this.buf.slice(0, end.at);
      this.buf = this.buf.slice(end.skip);
      if (end.fence) this.inCode = true;
      const clean = speakable(unit);
      if (clean) this.carry = this.carry ? `${this.carry} ${clean}` : clean;
      if (this.carry && (this.first || this.carry.length >= this.minChars || end.fence)) {
        out.push(...this.split(this.carry));
        this.carry = "";
        this.first = false;
      }
    }
  }

  /** The next unit end in the buffer: [0, at) is the unit, the buffer continues at `skip`. */
  private boundary(final: boolean): { at: number; skip: number; fence?: boolean } | null {
    const b = this.buf;
    const fence = b.indexOf("```");
    const nl = b.indexOf("\n");
    let sentence = -1;
    for (let i = 0; i < b.length; i++) {
      const c = b[i]!;
      if (c !== "." && c !== "!" && c !== "?" && c !== "…") continue;
      const next = b[i + 1];
      if (next === undefined) break; // the next character decides (a decimal, "...", a quote)
      if (!/\s/.test(next)) continue;
      if (c === ".") {
        const word = /([A-Za-z.]+)$/.exec(b.slice(Math.max(0, i - 8), i))?.[1]?.toLowerCase();
        if (word && (ABBREVIATIONS.has(word) || /^[a-z]$/.test(word))) continue;
      }
      sentence = i + 1;
      break;
    }
    const candidates = [fence >= 0 ? { at: fence, skip: fence + 3, fence: true } : null, nl >= 0 ? { at: nl, skip: nl + 1 } : null, sentence >= 0 ? { at: sentence, skip: sentence } : null].filter(
      (x): x is { at: number; skip: number; fence?: boolean } => x !== null,
    );
    if (candidates.length) return candidates.reduce((a, c) => (c.at < a.at ? c : a));
    if (final && b) return { at: b.length, skip: b.length };
    // A sentence with no end yet: cut it only once it is too long to wait for.
    if (b.length > this.maxChars * 2) {
      const cut = b.lastIndexOf(" ", this.maxChars);
      return { at: cut > 0 ? cut : this.maxChars, skip: cut > 0 ? cut + 1 : this.maxChars };
    }
    return null;
  }

  private split(s: string): string[] {
    const out: string[] = [];
    let rest = s;
    while (rest.length > this.maxChars) {
      const window = rest.slice(0, this.maxChars);
      const at = Math.max(window.lastIndexOf(", "), window.lastIndexOf("; "));
      const cut = at > this.maxChars / 3 ? at + 1 : window.lastIndexOf(" ") > 0 ? window.lastIndexOf(" ") : this.maxChars;
      out.push(rest.slice(0, cut).trim());
      rest = rest.slice(cut).trim();
    }
    if (rest) out.push(rest);
    return out;
  }
}

/** What the speaker needs to know about the agent's live state. */
export interface LiveState {
  /** A run is in progress. */
  busy: boolean;
  /** Text of the assistant message being generated, null between messages. */
  text: string | null;
  /** The newest committed assistant message. */
  last: { id: string; text: string } | null;
}

export interface VoiceModels {
  stt: string | null;
  tts: string | null;
  voices: string[];
  defaultVoice: string | null;
  sampleRate: number;
  maxChars: number;
}

type Listener = (e: VoiceEvent) => void;

export class Voice {
  readonly models: VoiceModels;
  private readonly backend: BackendClient;
  private readonly settings: () => VoiceSettings;
  private readonly listeners = new Set<Listener>();
  private chunker: SpeechChunker;
  private queue: string[] = [];
  private speaking = false;
  private abort: AbortController | null = null;
  /** Text of the current message already handed to the chunker. */
  private consumed = "";
  private seen: string | null = null;
  /** Text of the last committed message. */
  private committed = "";
  private busy = false;
  /** Interrupted: the rest of this run is not spoken. */
  private muted = false;
  private seq = 0;

  constructor(backend: BackendClient, models: VoiceModels, settings: () => VoiceSettings) {
    this.backend = backend;
    this.models = models;
    this.settings = settings;
    this.chunker = new SpeechChunker(10, models.maxChars);
  }

  /** Transcribe an utterance (WAV or MP3 bytes, held in memory only). */
  async transcribe(audio: Buffer): Promise<string> {
    if (!this.models.stt) throw new BackendError(503, "the backend offers no transcription model");
    return (await this.backend.transcribe(audio, this.models.stt)).trim();
  }

  /** Subscribe to speech events (one per browser stream); returns the unsubscribe. */
  subscribe(l: Listener): () => void {
    this.listeners.add(l);
    return () => this.listeners.delete(l);
  }

  private emit(e: VoiceEvent) {
    for (const l of this.listeners) l(e);
  }

  /**
   * Feed the agent's live state (every change). New answer text is cut into sentences and spoken
   * when speech is on; messages that existed before the first call are never spoken.
   */
  update(live: LiveState) {
    if (live.busy && !this.busy) this.muted = false; // a new run after an interruption is spoken again
    this.busy = live.busy;
    if (this.seen === null) {
      // The first state: what is already there (history, a message in progress) is not spoken.
      this.seen = live.last?.id ?? "";
      this.consumed = live.text ?? "";
      return;
    }
    // A committed message: speak what the stream had not shown yet, then end it.
    if (live.last && live.last.id !== this.seen) {
      this.seen = live.last.id;
      if (live.last.text.startsWith(this.consumed)) this.say(this.chunker.push(live.last.text.slice(this.consumed.length)));
      this.say(this.chunker.flush());
      this.consumed = "";
      this.committed = live.last.text;
    }
    // The generation may still show the message it just committed; that is not a new message.
    if (live.text !== null && this.consumed === "" && live.text === this.committed) this.consumed = live.text;
    if (live.text !== null) {
      if (!live.text.startsWith(this.consumed)) {
        this.say(this.chunker.flush());
        this.consumed = "";
      }
      this.say(this.chunker.push(live.text.slice(this.consumed.length)));
      this.consumed = live.text;
    }
    if (!live.busy && !this.speaking && !this.queue.length) this.emit({ type: "idle" });
  }

  private say(sentences: string[]) {
    const s = this.settings();
    if (!s.speak || this.muted || !this.models.tts) return;
    this.queue.push(...sentences);
    void this.drain();
  }

  /** Stop speaking now (barge-in): queued sentences are dropped and the rest of this run stays silent. */
  interrupt() {
    this.muted = true;
    this.queue = [];
    this.abort?.abort();
    this.emit({ type: "stop" });
  }

  private async drain() {
    if (this.speaking) return;
    this.speaking = true;
    try {
      while (this.queue.length) {
        const sentence = this.queue.shift()!;
        const ac = new AbortController();
        this.abort = ac;
        try {
          const body = await this.backend.speak(sentence, { model: this.models.tts!, voice: this.settings().voice ?? this.models.defaultVoice }, ac.signal);
          let odd: Uint8Array | null = null; // keep 16-bit samples whole across chunks
          for await (const chunk of body as unknown as AsyncIterable<Uint8Array>) {
            let bytes: Uint8Array = odd ? concat(odd, chunk) : chunk;
            odd = bytes.length % 2 ? bytes.subarray(bytes.length - 1) : null;
            if (odd) bytes = bytes.subarray(0, bytes.length - 1);
            if (bytes.length) this.emit({ type: "audio", seq: this.seq++, pcm: Buffer.from(bytes).toString("base64") });
          }
        } catch (e) {
          if (!ac.signal.aborted) this.emit({ type: "error", message: `speech failed: ${(e as Error).message}` });
        }
      }
    } finally {
      this.speaking = false;
      this.abort = null;
      if (!this.busy) this.emit({ type: "idle" });
    }
  }

  close() {
    this.queue = [];
    this.abort?.abort();
    this.listeners.clear();
  }
}

function concat(a: Uint8Array, b: Uint8Array): Uint8Array {
  const out = new Uint8Array(a.length + b.length);
  out.set(a);
  out.set(b, a.length);
  return out;
}
