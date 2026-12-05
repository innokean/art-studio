# Art Studio

- Local chat-driven image creator and editor that connects to an external `model-service` instance (default `http://127.0.0.1:8095`). Runs under Node 24 directly on TypeScript with explicit `.ts` imports.
- `npm test` runs server, package, script, and web unit tests against fake backends; `npm run typecheck` checks TypeScript across all packages and builds `apps/web`.
- `model-service` is the sole GPU/engine owner. Studio never starts, stops, or manages `model-service` or engine weights. Every request from Studio (`BackendClient` and `llm-provider.ts`) sends one consistent `X-Client-Id` (`studio-<hash>`) and releases exclusivity via `POST /api/client/release` on graceful shutdown.
- Studio owns image-editing domain logic (`apps/server/src/studio/image-pipeline.ts` and `packages/imaging`): `planEdit`, `contextInput`, prompt-enhancer formatting/parsing (calling `model-service`'s `/v1/chat/completions` with `X-Prewarm-Target` when on a separate device), `applyPost`, and worker-pool masked compositing (`pixelPool().run("composite", ...)`). Outside the edited region plus feather stays byte-identical to the source.
- Image renders submit single-step `kind: "sd"` tasks to `model-service` (`POST /api/tasks`) with replay-safe idempotency keys (`op.idempotencyKey` and `op.jobId`). Plain `generate` ops with no `post` steps skip redundant PNG decode/re-encode.
- `npm run bootstrap` is run-once on a fresh checkout; all subsequent config, `uv` Python venv, optional Studio asset (`prompts`, `lama`), and optional `studio.service` updates go through `npm run setup -- <subcommand>`.
- Wire types live in `packages/schema`; shared pixel/compositing code lives in `packages/imaging`; Studio config/path helpers live in `packages/config`.
- Keep private configuration (`config/studio.local.json`), `.env`, runtime `data/`, local usernames, hostnames, tokens, and explicitly dated files (`20[0-9][0-9]-*`) out of tracked files.
