# Speech: transcription and text to speech

The backend serves speech recognition (STT) and speech synthesis (TTS) through llama.cpp, next to chat and image work. The studio uses them for voice chat; other tools can call the same OpenAI-compatible routes.

## Models and placement

The default model is **LFM3-Audio-2B** (`LiquidAI/LFM3-Audio-2B-GGUF`, Q4_K_M with its Q8_0 mmproj, about 1.4 GB on disk). One model does both STT and streaming TTS, with two voices, `female` and `male`. Install it like any other selection:

```bash
npm run models -- install aux:lfm3-audio
```

**Licence:** LFM Open License v1.0, not MIT or Apache. Commercial use is licensed only while the user's annual revenue stays below USD 10 million, and redistribution must include the licence and notices. Check that it fits your use before installing it.

Audio models run in the backend's **aux router**, a multi-model `llama-server` that also serves the prompt enhancers. A model marked `"residency": "pinned"` stays loaded with its own scheduler lane, so a transcription never waits behind an enhancement; `"swap"` models (the enhancers) share one lane and are loaded one at a time.

- `config/engines.json` (public default) puts the router on the **CPU device** (`"aux": { "device": "cpu" }`), so it works on a single-GPU host. On a 20-core host LFM3 transcribes 10 s of speech in about 1.3 s and speaks at about 0.7× real time, with first audio after 0.27 s. Give the router its own cores with `"cpu": { "cpus": "12-19" }` when an LLM uses CPU experts; the backend warns at start when the ranges may overlap.
- With a second GPU, set `"aux": { "device": "gpu1" }` and `"home": "aux"` on that GPU. On an RTX A4000 LFM3 takes 2.2 GB of VRAM, transcribes in about 0.2 s and starts speaking within 30 ms.

The `audio` section maps public ids to router models:

```json
"audio": {
  "stt": { "lfm3": { "model": "lfm3-audio", "maxSeconds": 300 } },
  "tts": { "lfm3": { "model": "lfm3-audio", "voices": ["female", "male"], "defaultVoice": "female", "maxChars": 400, "sampleRate": 24000, "streaming": true, "request": { "lang": "en" } } }
}
```

Other llama.cpp audio models (for example Qwen3-ASR for STT or Chatterbox for TTS) are added the same way: an `aux.models` entry, then an `audio.stt` or `audio.tts` entry that names it.

## Privacy

Recordings are never stored. The studio forwards an utterance to the backend in the request body, the backend passes it to `llama-server`, and the bytes are dropped when the request ends. Neither audio nor transcript text is logged, and spoken replies are streamed, not saved.

## HTTP API

Both routes run as chat-class work on the model's lane. Errors use the OpenAI error shape.

### `POST /v1/audio/transcriptions`

Multipart like OpenAI (`file`, `model`, optional `language`, `prompt`, `response_format` of `json`, `text` or `verbose_json`), or the raw file as `application/octet-stream` with `?model=`. Only WAV (PCM) and MP3 are accepted (415 otherwise); WAVs longer than `maxSeconds` get 413.

```bash
curl -F file=@question.wav -F model=lfm3 http://127.0.0.1:8095/v1/audio/transcriptions
# {"text":"What kinds of image edits can you do?"}
```

### `POST /v1/audio/speech`

JSON: `model`, `input` (up to `maxChars`), optional `voice`, `response_format` (`wav` or `pcm16`), and `stream: true` for chunked PCM16 mono at the model's `sampleRate`.

```bash
curl -H 'Content-Type: application/json' \
  -d '{"model":"lfm3","input":"The new candidate is ready.","voice":"male","response_format":"wav"}' \
  -o reply.wav http://127.0.0.1:8095/v1/audio/speech

curl -N -H 'Content-Type: application/json' \
  -d '{"model":"lfm3","input":"Streaming speech.","response_format":"pcm16","stream":true}' \
  http://127.0.0.1:8095/v1/audio/speech | aplay -r 24000 -f S16_LE -c 1
```

`GET /v1/models` lists the audio ids; `GET /api/registry` has an `audio` section with voices, limits and availability.

## Access from other hosts

Set `BACKEND_TOKEN_FILE` to a file containing a secret token, readable by the backend account. Clients that are not on loopback must then send `Authorization: Bearer <token>`. The studio reads the same token from `STUDIO_BACKEND_TOKEN_FILE` (or `backendTokenFile` in `config/studio.json`). Without a token, a backend listening beyond loopback logs a warning, because anyone on the network can use it.

## Voice chat in the studio

Hold **Space** (or the mic button) to talk; the canvas pans with Shift+drag. The transcript is sent at once, or put in the message box when **auto-send** is off. **speak** reads replies aloud, sentence by sentence while the assistant writes; talking again stops the speech but lets the turn finish.

Browsers allow the microphone only in a secure context: open the studio at `http://localhost` (for example through `ssh -L 8090:127.0.0.1:8090 host`) or over HTTPS (`"https": true` in `config/studio.json` makes a self-signed certificate; see the README). On a plain-HTTP LAN address the mic button explains this; spoken replies still play. Voice input currently works in Chrome and Edge but not in Firefox.
