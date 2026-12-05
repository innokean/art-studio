/**
 * The studio's HTTP adapter (plan 2026-11-03 §8): the routes the web UI serves from a Studio.
 * main.ts runs it for the interactive studio; the CLI's --serve runs it on a run's data dir, so
 * the owner uses the full studio UI during an autonomous run.
 */
import { createServer, type IncomingMessage, type ServerResponse } from "node:http";
import { createServer as createHttpsServer } from "node:https";
import { existsSync, readFileSync, statSync } from "node:fs";
import { extname, resolve } from "node:path";
import { hostname } from "node:os";
import sharp from "sharp";
import { repoRoot } from "./config.ts";
import { BackendError } from "./backend.ts";
import { InvalidInput, type Studio } from "./studio/app.ts";
import type { Tls } from "./tls.ts";
import type { ChatPostResult, RegionInput } from "@editor/schema";

const webDist = resolve(repoRoot, "apps/web/dist");
const MIME: Record<string, string> = { ".html": "text/html", ".js": "text/javascript", ".css": "text/css", ".png": "image/png", ".svg": "image/svg+xml", ".json": "application/json" };

function json(res: ServerResponse, status: number, body: unknown) {
  res.writeHead(status, { "Content-Type": "application/json", "Cache-Control": "no-store" });
  res.end(JSON.stringify(body));
}

async function body(req: IncomingMessage, limit = 200 * 1024 * 1024): Promise<Buffer> {
  const chunks: Buffer[] = [];
  let size = 0;
  for await (const c of req) {
    size += (c as Buffer).length;
    if (size > limit) throw new Error("request too large");
    chunks.push(c as Buffer);
  }
  return Buffer.concat(chunks);
}

const thumbCache = new Map<string, Buffer>();

export function startHttp(s: Studio, opts: { port: number; host: string; tls?: Tls }) {
  const { store, agent } = s;

  async function handle(req: IncomingMessage, res: ServerResponse) {
    const url = new URL(req.url ?? "/", "http://localhost");
    const path = url.pathname;

    if (req.method === "GET" && path === "/api/state") return json(res, 200, s.state());
    if (req.method === "GET" && path === "/api/chat") return json(res, 200, await agent.view());

    if (req.method === "POST" && path === "/api/chat") {
      const b = JSON.parse((await body(req)).toString()) as { requestId: string; text: string; image: string | null; regions?: RegionInput[]; references?: string[]; model?: string };
      if (!b.requestId || typeof b.text !== "string") return json(res, 400, { error: "requestId and text are required" });
      const model = s.resolveModel(b.model);
      const { regions } = await agent.submit(b.requestId, b.text, b.image ?? null, b.regions ?? [], model, b.references ?? []);
      return json(res, 202, { ok: true, regions: regions.map((r) => r.label) } satisfies ChatPostResult);
    }
    if (req.method === "POST" && path === "/api/reset") {
      await agent.reset();
      return json(res, 200, { ok: true });
    }
    if (req.method === "POST" && path === "/api/hide") {
      const b = JSON.parse((await body(req)).toString()) as { ids: string[]; hidden: boolean };
      s.hide(b.ids ?? [], b.hidden);
      return json(res, 200, { ok: true });
    }
    if (req.method === "POST" && path === "/api/score") {
      const b = JSON.parse((await body(req)).toString()) as { image: string; score: number };
      return json(res, 201, await s.score(String(b.image), Number(b.score)));
    }
    if (req.method === "POST" && path === "/api/settings") {
      const b = JSON.parse((await body(req)).toString()) as Parameters<Studio["updateSettings"]>[0];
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
      res.writeHead(200, { "Content-Type": "image/png", "Cache-Control": "public, max-age=31536000, immutable" });
      return res.end(readFileSync(file));
    }
    m = /^\/api\/thumbs\/([0-9a-f]{64})\.jpg$/.exec(path);
    if (req.method === "GET" && m) {
      const size = Math.min(1024, Number(url.searchParams.get("s") ?? 256));
      const key = `${m[1]}:${size}`;
      let jpg = thumbCache.get(key);
      if (!jpg) {
        const file = store.assetPath(m[1]!);
        if (!existsSync(file)) return json(res, 404, { error: "not found" });
        jpg = await sharp(file).resize(size, size, { fit: "inside" }).flatten({ background: "#808080" }).jpeg({ quality: 85 }).toBuffer();
        thumbCache.set(key, jpg);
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
    res.writeHead(200, { "Content-Type": MIME[extname(file)] ?? "application/octet-stream" });
    res.end(readFileSync(file));
  }

  const handler = (req: IncomingMessage, res: ServerResponse) => {
    handle(req, res).catch((e) => {
      if (e instanceof InvalidInput) return json(res, 400, { error: String(e.message) });
      if (e instanceof BackendError && e.status >= 400 && !res.headersSent) return json(res, e.status === 0 ? 502 : e.status, { error: e.message });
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
