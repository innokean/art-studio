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
startHttp(s, { port: studio.port, host: studio.host, ...(studio.https ? { tls: selfSignedTls(studio.dataDir, studio.host) } : {}) });

let stopping = false;
async function shutdown() {
  if (stopping) return;
  stopping = true;
  console.log("studio: shutting down");
  await s.close().catch(() => {});
  process.exit(0);
}
process.on("SIGINT", () => void shutdown());
process.on("SIGTERM", () => void shutdown());
