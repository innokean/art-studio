import assert from "node:assert/strict";
import { test } from "node:test";
import type { VoiceEvent, VoiceSettings } from "@editor/schema";
import type { BackendClient } from "../backend.ts";
import { SpeechChunker, speakable, Voice, type LiveState } from "./voice.ts";

/** Speech for the studio: what is read aloud, in which pieces, and when it stops. */

const all = (c: SpeechChunker, parts: string[]) => [...parts.flatMap((p) => c.push(p)), ...c.flush()];

test("sentences are cut at their ends, not after abbreviations, initials or inside decimals", () => {
  const c = new SpeechChunker(0, 400);
  assert.deepEqual(all(c, ["I raised the exposure by 0.5 stops, e.g. on the sky. ", "Dr. Lee approved it! Next, the J. R. R. ", "Tolkien quote?"]), [
    "I raised the exposure by 0.5 stops, e.g. on the sky.",
    "Dr. Lee approved it!",
    "Next, the J. R. R. Tolkien quote?",
  ]);
});

test("streamed tokens give the same sentences as whole text, and nothing is spoken before its end is known", () => {
  const text = "The sky is now orange. I kept the trees unchanged. Want more contrast?";
  const whole = all(new SpeechChunker(0, 400), [text]);
  const c = new SpeechChunker(0, 400);
  const early: string[] = [];
  for (const ch of text) early.push(...c.push(ch));
  assert.deepEqual([...early, ...c.flush()], whole);
  const d = new SpeechChunker(0, 400);
  assert.deepEqual(d.push("Rendering at 1.5"), [], "a decimal point is not an end");
  assert.deepEqual(d.push("x now. Done"), ["Rendering at 1.5x now."]);
});

test("markdown, links and code blocks are not read aloud; lines end units", () => {
  const c = new SpeechChunker(0, 400);
  const out = all(c, ["## Changes\n- **Brighter** sky, see [the docs](https://x.y/z)\n", "```python\nprint('no')\n```\nAlso `v7` is ready: https://example.com/a"]);
  assert.deepEqual(out, ["Changes", "Brighter sky, see the docs", "Also v7 is ready: a link"]);
  assert.equal(speakable("> 1. _quoted_ item"), "quoted item");
});

test("short fragments are merged and long sentences split at commas within maxChars", () => {
  const c = new SpeechChunker(40, 60);
  const out = all(c, ["Yes. Done. ", "This sentence is rather long, it has several clauses, and it keeps going well past the limit. "]);
  assert.deepEqual(out[0], "Yes.", "the first piece goes out at once");
  assert.deepEqual(out[1], "Done. This sentence is rather long, it has several clauses,", "cut at the last comma that fits");
  assert.ok(out.every((s) => s.length <= 60), JSON.stringify(out));
  assert.equal(out.join(" ").replace(/\s+/g, " "), "Yes. Done. This sentence is rather long, it has several clauses, and it keeps going well past the limit.");
});

/** A backend whose speech is one PCM chunk per sentence, recording what it was asked to say. */
function fakeBackend(delayMs = 0) {
  const said: string[] = [];
  const backend = {
    async speak(input: string, _o: unknown, signal: AbortSignal) {
      said.push(input);
      return new ReadableStream<Uint8Array>({
        async start(ctl) {
          await new Promise((r) => setTimeout(r, delayMs));
          if (signal.aborted) return ctl.error(new Error("aborted"));
          ctl.enqueue(new Uint8Array([1, 2, 3])); // odd length: the last byte waits for the next chunk
          ctl.enqueue(new Uint8Array([4]));
          ctl.close();
        },
      });
    },
  } as unknown as BackendClient;
  return { backend, said };
}

function voice(delayMs = 0, settings: Partial<VoiceSettings> = {}) {
  const { backend, said } = fakeBackend(delayMs);
  const s: VoiceSettings = { speak: true, voice: null, autoSend: true, ...settings };
  const v = new Voice(backend, { stt: "lfm3", tts: "lfm3", voices: ["female"], defaultVoice: "female", sampleRate: 24000, maxChars: 400 }, () => s);
  const events: VoiceEvent[] = [];
  v.subscribe((e) => events.push(e));
  return { v, said, events, s };
}

const tick = (ms = 20) => new Promise((r) => setTimeout(r, ms));
const live = (o: Partial<LiveState>): LiveState => ({ busy: true, text: null, last: null, ...o });

test("the answer is spoken sentence by sentence as it streams; history and thinking are not", async () => {
  const { v, said, events } = voice();
  v.update(live({ busy: false, last: { id: "1", text: "An old answer. Never spoken." } }));
  v.update(live({ text: "The sky is now a warm orange" }));
  assert.deepEqual(said, []);
  v.update(live({ text: "The sky is now a warm orange. I kept the trees as they were" }));
  await tick();
  assert.deepEqual(said, ["The sky is now a warm orange."]);
  v.update(live({ busy: false, text: null, last: { id: "2", text: "The sky is now a warm orange. I kept the trees as they were." } }));
  await tick();
  assert.deepEqual(said, ["The sky is now a warm orange.", "I kept the trees as they were."]);
  const audio = events.filter((e) => e.type === "audio").map((e) => [...Buffer.from((e as { pcm: string }).pcm, "base64")]);
  assert.deepEqual(audio, [[1, 2], [3, 4], [1, 2], [3, 4]], "16-bit samples are never split across events");
  assert.equal(events.at(-1)!.type, "idle");
});

test("a message committed while the generation still shows it is not spoken twice", async () => {
  const { v, said } = voice();
  v.update(live({}));
  v.update(live({ text: "First part. Second part." }));
  v.update(live({ text: "First part. Second part.", last: { id: "9", text: "First part. Second part." } }));
  v.update(live({ busy: false, text: null, last: { id: "9", text: "First part. Second part." } }));
  await tick();
  assert.deepEqual(said, ["First part.", "Second part."]);
});

test("interrupting stops speech and silences the rest of the run; the next run is spoken", async () => {
  const { v, said, events } = voice(50);
  v.update(live({}));
  v.update(live({ text: "One sentence here. Two sentences here. Three sentences here. " }));
  await tick(10);
  v.interrupt();
  v.update(live({ text: "One sentence here. Two sentences here. Three sentences here. Four sentences here. " }));
  await tick(100);
  assert.deepEqual(said, ["One sentence here."], "nothing after the interruption");
  assert.ok(events.some((e) => e.type === "stop"));
  assert.ok(!events.some((e) => e.type === "audio"), "the aborted sentence produced no audio");
  v.update(live({ busy: false, last: { id: "3", text: "One sentence here. Two sentences here. Three sentences here. Four sentences here." } }));
  v.update(live({ text: "A new turn. " }));
  v.update(live({ busy: false, last: { id: "4", text: "A new turn." } }));
  await tick(100);
  assert.deepEqual(said, ["One sentence here.", "A new turn."]);
});

test("with speech off nothing is synthesized", async () => {
  const { v, said } = voice(0, { speak: false });
  v.update(live({}));
  v.update(live({ busy: false, last: { id: "1", text: "Quiet please." } }));
  await tick();
  assert.deepEqual(said, []);
});
