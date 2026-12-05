import { defineConfig } from "vitest/config";
import react from "@vitejs/plugin-react";
import { loadStudioConfig } from "../server/src/config.ts";
import { selfSignedTls } from "../server/src/tls.ts";

// Same service settings as the studio server (config/studio.json); HOST/PORT env override like the server.
const studio = loadStudioConfig();
const host = studio.host;
const apiPort = studio.port;

export default defineConfig({
  plugins: [react()],
  // With studio HTTPS the dev server uses the studio's certificate too (the mic needs it on other machines).
  server: studio.https
    ? { host, port: studio.devPort ?? 5173, strictPort: false, https: selfSignedTls(studio.dataDir, host), proxy: { "/api": { target: `https://127.0.0.1:${apiPort}`, secure: false } } }
    : { host, port: studio.devPort ?? 5173, strictPort: false, proxy: { "/api": `http://127.0.0.1:${apiPort}` } },
  test: {
    include: ["src/**/*.test.ts"],
    environment: "node",
  },
});
