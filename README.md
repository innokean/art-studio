# Art Studio

A local, chat-driven image creator and editor that connects to an external [`model-service`](https://github.com/innokean/model-service) instance. Studio owns the browser UI, conversation/agent loop, masked-edit compositing, prompt templates, and CPU image tools; `model-service` owns the GPUs, CPU inference pools, engine lifecycle, and model weights.

## Prerequisites

- Linux with **Node 24+** and `npm`.
- A running **`model-service`** instance (default `http://127.0.0.1:8095`). Studio never starts, stops, or manages `model-service`.
- Optional: **`uv`** to initialize `tools/python/.venv` (for the agent's Python image-processing tools) and `tools/hf/.venv` (for downloading optional Studio-local `hf://` assets such as LaMa heal weights or prompt files). Alternatively, install `hf` globally on `PATH` or set `HF_BIN`.

## Quick start (fresh checkout)

`npm run bootstrap` is intended to be run **once** on a fresh checkout:

```bash
npm install
cp .env.example .env          # optional: override STUDIO_BACKEND_URL, STUDIO_DATA_DIR, etc.
npm run bootstrap             # initializes optional tools/python/.venv (if uv exists),
                              # builds apps/web, checks assets & model-service connectivity
npm start                     # builds apps/web and starts Studio (http://127.0.0.1:8090)
```

Studio requires [`model-service`](https://github.com/innokean/model-service) to be running before `npm start` or `npm run dev`. Ctrl+C stops Studio and releases its single-client exclusivity lock on `model-service`, leaving `model-service` running.

## Ongoing configuration & updates (`npm run setup`)

After initial bootstrap, make configuration and environment changes through `npm run setup`:

```bash
npm run setup -- init              # copy config/studio.json -> ignored config/studio.local.json
npm run setup -- check             # read-only preflight: config, web build, Python venv, assets, model-service
npm run setup -- python            # create/sync tools/python/.venv via uv (--locked)
npm run setup -- hf                # create/sync tools/hf/.venv via uv (hf CLI for optional Studio assets)
npm run setup -- assets check      # check optional Studio-only assets (prompts, lama)
npm run setup -- assets install    # download missing configured Studio-only HF assets
npm run setup -- systemd --show    # preview optional ~/.config/systemd/user/studio.service
npm run setup -- systemd --diff    # diff installed studio.service against current config/.env
npm run setup -- systemd --update  # safely update studio.service (when stopped) + daemon-reload
```

If you install the optional `studio.service` user unit, manage it explicitly with:

```bash
systemctl --user enable studio
systemctl --user start studio
systemctl --user stop studio
systemctl --user status studio
```

## Commands

```bash
npm start               # build web UI + start Studio against model-service (:8090)
npm run dev             # Studio + Vite hot reload against model-service (:5173)
npm run server          # Studio server alone (requires built apps/web/dist)
npm run studio-run -- "<instruction>"   # autonomous portfolio run
npm run studio-smoke    # fixed end-to-end smoke scenarios
npm test                # CPU / fake-model-service unit + web tests
npm run typecheck       # TypeScript checks + Vite web build
```

## Security & remote access

There is **no authentication** on Studio's HTTP server. Keep the default `127.0.0.1` loopback binding — the assistant has shell access as the Studio account. For remote use, forward the port over SSH:

```bash
ssh -L 8090:127.0.0.1:8090 user@host
```

To enable browser microphone/voice access from another machine, set `"https": true` in `config/studio.local.json` (or `STUDIO_HTTPS=1`). Studio generates a self-signed certificate under `data/studio/tls/` and logs its SHA-256 fingerprint on startup. See [docs/audio.md](docs/audio.md) for voice details.

## Layout

- `apps/server/`: Studio HTTP server, durable agent, `BackendClient` for `model-service` v2, local `ImagePipeline` (edit planning, prompt enhancement, masked compositing, post-processing), voice, and CLIs (`studio-run`, `studio-smoke`).
- `apps/web/`: React + Konva browser workspace.
- `packages/imaging/`: pixel operations, edit region planning, and worker-pool masked compositing.
- `packages/schema/`: shared server/web wire types.
- `packages/config/`: Studio configuration and local asset path resolution.
- `config/studio.json`: public default Studio settings (override via `STUDIO_CONFIG=config/studio.local.json`).
- `tools/python/`: locked `uv` project for the agent's Python shell environment.
