# Voice chat in Art Studio

Art Studio supports push-to-talk speech recognition (STT) and streamed spoken replies (TTS) by calling `model-service`'s OpenAI-compatible audio routes (`/v1/audio/transcriptions` and `/v1/audio/speech`).

## Backend audio configuration

Audio models, device placement (CPU vs secondary GPU), and `/v1/audio/*` endpoints are configured in **`model-service`** (`config/host.json` and `recipes/audio/`). Studio discovers available STT/TTS models, voices, and sample rates automatically from `GET /api/registry` on startup — no audio model config is needed in `art-studio`.

## Privacy

Recordings are never written to disk by Studio. When you release push-to-talk, Studio forwards the in-memory WAV recording to `model-service` (`/v1/audio/transcriptions`) and discards the bytes as soon as transcription returns. Spoken replies stream as PCM16 over `GET /api/voice/stream` (SSE) and are played directly in the browser without saving files.

## Remote backend authentication

When `model-service` runs on another host with `MODEL_SERVICE_TOKEN_FILE`, point Studio to the same bearer token file using `STUDIO_BACKEND_TOKEN_FILE` (or `"backendTokenFile"` in `config/studio.local.json`).

## Using voice chat in the browser

- Hold **Space** (or the mic button) to talk; the canvas pans with **Shift+drag**.
- With **auto-send** enabled, the transcript submits immediately (or lands in the message box if the assistant is busy). With **auto-send** off, it always populates the message box for review.
- With **speak** enabled, assistant replies are read aloud sentence by sentence as they stream; holding Space again interrupts speech while letting the current turn finish.
- Browsers allow microphone access only in a secure context: open Studio on `http://localhost` (e.g. via `ssh -L 8090:127.0.0.1:8090 <host>`) or enable Studio HTTPS (`"https": true` in `config/studio.local.json` or `STUDIO_HTTPS=1`). On plain HTTP over a LAN address, spoken replies still play while the mic button explains the secure-context requirement.
