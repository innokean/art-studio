/**
 * Studio service: HTTP API for the web UI, the durable agent and the image store; a client of
 * model-service, which owns the GPUs.
 * Run: node apps/server/src/main.ts   (config/studio.json; HOST/PORT/STUDIO_DATA_DIR override; serves apps/web/dist when built)
 */
import sharp from "sharp";
import { cpuThreads } from "../../../packages/config/src/index.ts";
import { loadStudioConfig } from "./config.ts";
import { startHttp } from "./http.ts";
import { openStudio, type Studio } from "./studio/app.ts";
import { selfSignedTls } from "./tls.ts";

sharp.concurrency(cpuThreads()); // the engines keep the other cores
const studio = loadStudioConfig();
let s: Studio;
try {
  s = await openStudio({ dataDir: studio.dataDir });
} catch (e) {
  console.error(`studio: ${(e as Error).message}`);
  process.exit(1);
}
const server = startHttp(s, {
  port: studio.port,
  host: studio.host,
  devPort: studio.devPort,
  extraHosts: studio.extraHosts,
  ...(studio.https ? { tls: selfSignedTls(studio.dataDir, studio.host) } : {}),
});

let stopping = false;
async function shutdown() {
  if (stopping) {
    console.error("studio: forcing exit");
    process.exit(130);
  }
  stopping = true;
  console.log("studio: shutting down");
  const timer = setTimeout(() => {
    console.error("studio: shutdown timed out after 10s, forcing exit");
    process.exit(1);
  }, 10_000);
  timer.unref();
  server.close();
  await s.close().catch(() => {});
  process.exit(0);
}
process.on("SIGINT", () => void shutdown());
process.on("SIGTERM", () => void shutdown());
