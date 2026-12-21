/** Client for the studio server (apps/server/src/main.ts). Vite proxies /api to it in dev. */

import type { ChatPostResult, ChatView, ModelParams, RegionInput, StateSnapshot, ThinkingLevel, UpscaleBack, Version, VoiceSettings } from "@editor/schema";

// The wire types are shared with the server (packages/schema).
export type { BlendStats, ChatItem, ChatView, ImageOp, ModelParams, StateSnapshot, ThinkingLevel, UpscaleBack, Version, VoiceEvent, VoiceSettings, VoiceState } from "@editor/schema";

async function getIfChanged<T>(path: string, etag?: string): Promise<{ data: T | null; etag?: string }> {
  const headers: Record<string, string> = {};
  if (etag) headers["If-None-Match"] = etag;
  const r = await fetch(path, { cache: "no-store", headers });
  if (r.status === 304) return { data: null, etag: r.headers.get("etag") ?? etag };
  if (!r.ok) throw new Error(`${path}: HTTP ${r.status}`);
  return { data: (await r.json()) as T, etag: r.headers.get("etag") ?? undefined };
}

export const fetchState = (etag?: string) => getIfChanged<StateSnapshot>("/api/state", etag);
export const fetchChat = (etag?: string) => getIfChanged<ChatView>("/api/chat", etag);
export const assetUrl = (sha: string) => `/api/assets/${sha}.png`;
export const thumbUrl = (sha: string, size = 256) => `/api/thumbs/${sha}.jpg?s=${size}`;

export async function upload(file: File): Promise<Version> {
  const contentType = file.type && file.type.startsWith("image/") ? file.type : "application/octet-stream";
  const r = await fetch("/api/upload", {
    method: "POST",
    body: file,
    headers: { "Content-Type": contentType, "x-filename": encodeURIComponent(file.name || "pasted image") },
  });
  if (!r.ok) throw new Error(`upload failed: HTTP ${r.status}`);
  return (await r.json()) as Version;
}

export async function hideVersions(ids: string[], hidden: boolean) {
  const r = await fetch("/api/hide", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ ids, hidden }) });
  if (!r.ok) throw new Error(`hide failed: HTTP ${r.status}`);
}

/** Score a candidate image 1–5; an autonomous run picks the score up as its next turn's feedback. */
export async function scoreImage(image: string, score: number) {
  const r = await fetch("/api/score", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ image, score }) });
  if (!r.ok) throw new Error(`score failed: HTTP ${r.status}`);
}

export async function sendChat(body: { requestId: string; text: string; image: string | null; regions: RegionInput[]; references: string[]; model: string }): Promise<ChatPostResult> {
  const r = await fetch("/api/chat", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  if (!r.ok) throw new Error(`send failed: HTTP ${r.status} ${await r.text()}`);
  return (await r.json()) as ChatPostResult;
}

export async function stop() {
  await fetch("/api/stop", { method: "POST", headers: { "Content-Type": "application/json" }, body: "{}" });
}

export async function resetChat(): Promise<{ chatStart?: string }> {
  const r = await fetch("/api/reset", { method: "POST", headers: { "Content-Type": "application/json" }, body: "{}" });
  if (!r.ok) throw new Error(`reset failed: HTTP ${r.status} ${await r.text()}`);
  return (await r.json()) as { chatStart?: string };
}

export async function saveSettings(body: { thinking?: ThinkingLevel; modelParams?: Record<string, ModelParams | null>; upscale?: UpscaleBack; voice?: Partial<VoiceSettings> }) {
  const r = await fetch("/api/settings", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  if (!r.ok) throw new Error(`settings: HTTP ${r.status} ${await r.text()}`);
}

/** Transcribe a push-to-talk recording; the studio and backend keep it in memory only. */
export async function transcribe(wav: Blob): Promise<string> {
  const r = await fetch("/api/voice/utterance", { method: "POST", headers: { "Content-Type": "audio/wav" }, body: wav });
  if (!r.ok) throw new Error(`transcription failed: HTTP ${r.status} ${await r.text()}`);
  return ((await r.json()) as { text: string }).text;
}

/** Stop the assistant's speech (barge-in); its turn continues silently. */
export async function interruptSpeech() {
  await fetch("/api/voice/interrupt", { method: "POST", headers: { "Content-Type": "application/json" }, body: "{}" });
}
