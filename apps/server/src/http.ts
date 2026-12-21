/**
 * The studio's HTTP adapter: the routes the web UI serves from a Studio.
 * main.ts runs it for the interactive studio; the CLI's --serve runs it on a run's data dir, so
 * the owner uses the full studio UI during an autonomous run.
 */
import { createHash } from "node:crypto";
import { createReadStream, existsSync, statSync } from "node:fs";
import { createServer, type IncomingMessage, type ServerResponse } from "node:http";
import { createServer as createHttpsServer } from "node:https";
import { hostname, networkInterfaces } from "node:os";
import { extname, resolve } from "node:path";
import sharp from "sharp";
import { repoRoot } from "./config.ts";
import { BackendError } from "./backend.ts";
import { InvalidInput, type Studio } from "./studio/app.ts";
import type { Tls } from "./tls.ts";
import type { ChatPostResult, RegionInput } from "@editor/schema";

const webDist = resolve(repoRoot, "apps/web/dist");
const MIME: Record<string, string> = {
  ".html": "text/html",
  ".js": "text/javascript",
  ".css": "text/css",
  ".png": "image/png",
  ".svg": "image/svg+xml",
  ".json": "application/json",
};

const THUMB_BUCKETS = [128, 256, 512, 1024] as const;
const MAX_THUMB_CACHE = 256;

export function allowedHosts(extra: string[] = []): Set<string> {
  const names = new Set(["localhost", "127.0.0.1", "::1", hostname(), ...extra].map((h) => h.toLowerCase()));
  for (const addrs of Object.values(networkInterfaces())) {
    for (const a of addrs ?? []) names.add(a.address.toLowerCase());
  }
  return names;
}

function hostOnly(host: string): string {
  if (host.startsWith("[")) {
    const end = host.indexOf("]");
    return (end > 1 ? host.slice(1, end) : host).toLowerCase();
  }
  const i = host.lastIndexOf(":");
  return (i >= 0 && host.indexOf(":") === i ? host.slice(0, i) : host).toLowerCase();
}

function portOfUrl(u: URL): number {
  return u.port ? Number(u.port) : u.protocol === "https:" ? 443 : 80;
}

/**
 * Browser-facing guard: prevents DNS rebinding and cross-origin CSRF (e.g. `no-cors` POSTs from
 * arbitrary websites) from reaching the Studio API and its shell-capable agent.
 */
export function guard(
  req: Pick<IncomingMessage, "method" | "headers" | "url">,
  hosts: Set<string>,
  devPort?: number,
): [number, string] | null {
  const host = req.headers.host;
  if (!host || !hosts.has(hostOnly(host))) return [421, `host "${host ?? ""}" is not this server`];

  const origin = req.headers.origin;
  if (origin !== undefined) {
    let u: URL;
    try {
      u = new URL(origin);
    } catch {
      return [403, `origin "${origin}" is not allowed`];
    }
    const validScheme = u.protocol === "http:" || u.protocol === "https:";
    const originHost = hostOnly(u.host);
    const sameHostPort = u.host.toLowerCase() === host.toLowerCase();
    const isDevOrigin = devPort !== undefined && hosts.has(originHost) && portOfUrl(u) === devPort;
    if (!validScheme || !hosts.has(originHost) || (!sameHostPort && !isDevOrigin)) {
      return [403, `origin "${origin}" is not allowed`];
    }
  }

  if (req.method === "OPTIONS") return [405, "no cross-origin access"];

  const path = (req.url ?? "/").split("?")[0] ?? "/";
  if (req.method !== "GET" && req.method !== "HEAD") {
    const ct = (req.headers["content-type"] ?? "").split(";")[0]!.trim().toLowerCase();
    if (path === "/api/upload") {
      if (ct !== "application/octet-stream" && !ct.startsWith("image/")) {
        return [415, "upload body must be application/octet-stream or image/*"];
      }
    } else if (path === "/api/voice/utterance") {
      if (ct !== "application/octet-stream" && !ct.startsWith("audio/")) {
        return [415, "utterance body must be application/octet-stream or audio/*"];
      }
    } else if (ct !== "application/json") {
      return [415, "the body must be application/json"];
    }
  }
  return null;
}

export function snapThumbSize(raw: string | null): number {
  if (raw === null || raw === "") return 256;
  const n = Number(raw);
  if (!Number.isFinite(n) || n <= 0) return 256;
  for (const b of THUMB_BUCKETS) if (n <= b) return b;
  return 1024;
}

function json(res: ServerResponse, status: number, body: unknown, extraHeaders?: Record<string, string>) {
  res.writeHead(status, { "Content-Type": "application/json", "Cache-Control": "no-store", ...(extraHeaders ?? {}) });
  res.end(JSON.stringify(body));
}

function jsonWithEtag(req: IncomingMessage, res: ServerResponse, payload: unknown) {
  const serialized = JSON.stringify(payload);
  const etag = `W/"${createHash("sha256").update(serialized).digest("hex").slice(0, 16)}"`;
  if (req.headers["if-none-match"] === etag) {
    res.writeHead(304, { ETag: etag, "Cache-Control": "no-store" });
    res.end();
    return;
  }
  res.writeHead(200, { "Content-Type": "application/json", "Cache-Control": "no-store", ETag: etag });
  res.end(serialized);
}

class PayloadTooLarge extends Error {}

async function body(req: IncomingMessage, limit = 200 * 1024 * 1024): Promise<Buffer> {
  const chunks: Buffer[] = [];
  let size = 0;
  for await (const c of req) {
    size += (c as Buffer).length;
    if (size > limit) throw new PayloadTooLarge("request too large");
    chunks.push(c as Buffer);
  }
  return Buffer.concat(chunks);
}

async function readJson<T>(req: IncomingMessage, limit = 4 * 1024 * 1024): Promise<T> {
  const raw = (await body(req, limit)).toString("utf8");
  try {
    return JSON.parse(raw) as T;
  } catch {
    throw new InvalidInput("invalid JSON body");
  }
}

function streamFile(res: ServerResponse, file: string, contentType: string, cacheControl?: string) {
  const st = statSync(file);
  res.writeHead(200, {
    "Content-Type": contentType,
    "Content-Length": String(st.size),
    ...(cacheControl ? { "Cache-Control": cacheControl } : {}),
  });
  const s = createReadStream(file);
  s.on("error", () => {
    if (!res.headersSent) res.writeHead(500);
    res.end();
  });
  res.on("close", () => s.destroy());
  s.pipe(res);
}

export function startHttp(s: Studio, opts: { port: number; host: string; devPort?: number; extraHosts?: string[]; tls?: Tls }) {
  const { store, agent } = s;
  const hosts = allowedHosts(opts.extraHosts);
  const thumbCache = new Map<string, Buffer>();

  function getThumb(key: string): Buffer | undefined {
    const v = thumbCache.get(key);
    if (!v) return undefined;
    thumbCache.delete(key);
    thumbCache.set(key, v);
    return v;
  }

  function setThumb(key: string, jpg: Buffer) {
    if (thumbCache.has(key)) thumbCache.delete(key);
    else if (thumbCache.size >= MAX_THUMB_CACHE) {
      const oldest = thumbCache.keys().next().value;
      if (oldest !== undefined) thumbCache.delete(oldest);
    }
    thumbCache.set(key, jpg);
  }

  async function handle(req: IncomingMessage, res: ServerResponse) {
    const denied = guard(req, hosts, opts.devPort);
    if (denied) return json(res, denied[0], { error: denied[1] });

    const url = new URL(req.url ?? "/", "http://localhost");
    const path = url.pathname;

    if (req.method === "GET" && path === "/api/state") return jsonWithEtag(req, res, s.state());
    if (req.method === "GET" && path === "/api/chat") return jsonWithEtag(req, res, await agent.view());

    if (req.method === "POST" && path === "/api/chat") {
      const b = await readJson<{ requestId: string; text: string; image: string | null; regions?: RegionInput[]; references?: string[]; model?: string }>(req);
      if (!b.requestId || typeof b.text !== "string") return json(res, 400, { error: "requestId and text are required" });
      const model = s.resolveModel(b.model);
      const { regions } = await agent.submit(b.requestId, b.text, b.image ?? null, b.regions ?? [], model, b.references ?? []);
      return json(res, 202, { ok: true, regions: regions.map((r) => r.label) } satisfies ChatPostResult);
    }
    if (req.method === "POST" && path === "/api/reset") {
      await agent.reset();
      return json(res, 200, { ok: true, chatStart: store.state.chatStart });
    }
    if (req.method === "POST" && path === "/api/hide") {
      const b = await readJson<{ ids: string[]; hidden: boolean }>(req);
      s.hide(b.ids ?? [], b.hidden);
      return json(res, 200, { ok: true });
    }
    if (req.method === "POST" && path === "/api/score") {
      const b = await readJson<{ image: string; score: number }>(req);
      return json(res, 201, await s.score(String(b.image), Number(b.score)));
    }
    if (req.method === "POST" && path === "/api/settings") {
      const b = await readJson<Parameters<Studio["updateSettings"]>[0]>(req);
      return json(res, 200, await s.updateSettings(b));
    }
    if (req.method === "POST" && path === "/api/stop") {
      await agent.stop();
      return json(res, 200, { ok: true });
    }
    if (req.method === "GET" && path === "/api/voice/stream") {
      // Speech for this browser: server-sent events of base64 PCM16 (see VoiceEvent).
      res.writeHead(200, { "Content-Type": "text/event-stream", "Cache-Control": "no-store", Connection: "keep-alive", "X-Accel-Buffering": "no" });
      res.write("retry: 2000\n\n");
      const unsubscribe = s.voice.subscribe((e) => {
        // A client this far behind cannot play in time; it reconnects and continues with the next speech.
        if (res.writableLength > 4 * 1024 * 1024) return void res.end();
        res.write(`data: ${JSON.stringify(e)}\n\n`);
      });
      const ping = setInterval(() => res.write(": ping\n\n"), 15_000);
      res.on("close", () => {
        clearInterval(ping);
        unsubscribe();
      });
      return;
    }
    if (req.method === "POST" && path === "/api/voice/utterance") {
      // The recording stays in memory: forwarded for transcription, then dropped.
      return json(res, 200, { text: await s.voice.transcribe(await body(req, 32 * 1024 * 1024)) });
    }
    if (req.method === "POST" && path === "/api/voice/interrupt") {
      s.voice.interrupt();
      return json(res, 200, { ok: true });
    }
    if (req.method === "POST" && path === "/api/upload") {
      const raw = await body(req);
      const name = decodeURIComponent(String(req.headers["x-filename"] ?? "upload"));
      return json(res, 201, await s.importImage(raw, name));
    }
    let m = /^\/api\/assets\/([0-9a-f]{64})\.png$/.exec(path);
    if (req.method === "GET" && m) {
      const file = store.assetPath(m[1]!);
      if (!existsSync(file)) return json(res, 404, { error: "not found" });
      return streamFile(res, file, "image/png", "public, max-age=31536000, immutable");
    }
    m = /^\/api\/thumbs\/([0-9a-f]{64})\.jpg$/.exec(path);
    if (req.method === "GET" && m) {
      const size = snapThumbSize(url.searchParams.get("s"));
      const key = `${m[1]}:${size}`;
      let jpg = getThumb(key);
      if (!jpg) {
        const file = store.assetPath(m[1]!);
        if (!existsSync(file)) return json(res, 404, { error: "not found" });
        jpg = await sharp(file).resize(size, size, { fit: "inside" }).flatten({ background: "#808080" }).jpeg({ quality: 85 }).toBuffer();
        setThumb(key, jpg);
      }
      res.writeHead(200, { "Content-Type": "image/jpeg", "Cache-Control": "public, max-age=31536000, immutable" });
      return res.end(jpg);
    }
    if (path.startsWith("/api/")) return json(res, 404, { error: "not found" });

    // Static web UI (production build).
    if (!existsSync(webDist)) {
      res.writeHead(200, { "Content-Type": "text/plain" });
      return res.end("Web UI not built. Run `npm start` (build + serve) or `npm run dev` (Vite on :5173).\n");
    }
    let file = resolve(webDist, "." + path);
    if (!file.startsWith(webDist) || !existsSync(file) || statSync(file).isDirectory()) file = resolve(webDist, "index.html");
    streamFile(res, file, MIME[extname(file)] ?? "application/octet-stream");
  }

  const handler = (req: IncomingMessage, res: ServerResponse) => {
    handle(req, res).catch((e) => {
      if (e instanceof PayloadTooLarge && !res.headersSent) return json(res, 413, { error: e.message });
      if (e instanceof InvalidInput && !res.headersSent) return json(res, 400, { error: String(e.message) });
      if (e instanceof BackendError && !res.headersSent) {
        const status = e.status === 0 ? 502 : e.status >= 400 ? e.status : 502;
        return json(res, status, { error: e.message });
      }
      console.error(e);
      if (!res.headersSent) json(res, 500, { error: String((e as Error).message ?? e) });
      else res.end();
    });
  };
  const tls = opts.tls;
  const server = tls ? createHttpsServer({ key: tls.key, cert: tls.cert }, handler) : createServer(handler);
  server.listen(opts.port, opts.host, () => {
    const scheme = tls ? "https" : "http";
    const where = opts.host === "0.0.0.0" ? `${scheme}://${hostname()}:${opts.port} (all interfaces)` : `${scheme}://${opts.host}:${opts.port}`;
    console.log(`studio: ${where}, data in ${s.store.dir}`);
    if (tls) console.log(`studio: self-signed certificate ${tls.certFile}, SHA-256 ${tls.fingerprint}`);
  });
  return server;
}
