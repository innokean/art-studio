import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { assetUrl, fetchChat, fetchState, hideVersions, interruptSpeech, resetChat, saveSettings, scoreImage, sendChat, stop, transcribe, upload, type ChatView, type ModelParams, type StateSnapshot, type ThinkingLevel, type UpscaleBack, type VoiceEvent, type VoiceSettings } from "./api";
import { ChatPanel } from "./chat/ChatPanel";
import { CandidateStrip } from "./workspace/CandidateStrip";
import { imageFiles, imageFromUrl, mergeServerRegions, newRegion, setRegionCounter, type Region, type Stroke, type WorkspaceImage } from "./workspace/model";
import type { Rect } from "./workspace/transform";
import { isTyping, Workspace } from "./workspace/Workspace";
import { micUnavailable, Recording, SpeechPlayer } from "./voice";

const EMPTY_CHAT: ChatView = { items: [], busy: false, tools: [] };
const MAX_LOADED_IMAGES = 4;

export function App() {
  const [state, setState] = useState<StateSnapshot | null>(null);
  const [chat, setChat] = useState<ChatView>(EMPTY_CHAT);
  const [loaded, setLoaded] = useState<Record<string, WorkspaceImage>>({});
  const [currentImageId, setCurrentImageId] = useState<string | null>(null);
  const [regions, setRegions] = useState<Region[]>([]);
  const [selectedRegionId, setSelectedRegionId] = useState<string | null>(null);
  const [composerText, setComposerText] = useState("");
  const [chips, setChips] = useState<string[]>([]);
  const [refs, setRefs] = useState<string[]>([]);
  const [split, setSplit] = useState(() => Number(localStorage.getItem("editor.split")) || 60);
  const panesRef = useRef<HTMLElement>(null);
  const [model, setModel] = useState("qwen-image-21");
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  const known = useRef<Set<string> | null>(null);
  const seenChatStart = useRef<string | undefined>(undefined);
  const resetInFlight = useRef(false);
  const pollNow = useRef<(opts?: { preserveError?: boolean }) => void>(() => {});
  const pollSeq = useRef(0);
  const appliedSeq = useRef(0);
  const stateEtag = useRef<string | undefined>(undefined);
  const chatEtag = useRef<string | undefined>(undefined);
  const lastBusy = useRef(false);
  const sendingRef = useRef(false);
  const inFlightImages = useRef(new Set<string>());
  const imageOrder = useRef<string[]>([]);

  /** Merge a server snapshot: regions and the label counter on every poll (the model can create regions via
   * mark_region), model/current image on first load; later jump to new candidates. A changed chatStart
   * (New chat from another tab, or a reset whose response was lost) clears the workspace attachments too. */
  const applyState = useCallback((s: StateSnapshot) => {
    const resetObserved = known.current !== null && seenChatStart.current !== s.chatStart;
    seenChatStart.current = s.chatStart;
    setState(s);
    if (resetObserved) {
      setRegions(() => {
        const merged = mergeServerRegions([], s.regions, s.nextRegion);
        setRegionCounter(merged.next);
        return merged.regions;
      });
      setCurrentImageId(null);
      setSelectedRegionId(null);
      setChips([]);
      setRefs([]);
    } else {
      setRegions((rs) => {
        const merged = mergeServerRegions(rs, s.regions, s.nextRegion);
        setRegionCounter(merged.next); // idempotent (takes the max), so safe in an updater React may call twice
        return merged.regions;
      });
    }
    if (known.current === null) {
      known.current = new Set(s.versions.map((v) => v.id));
      setModel(s.activeModel);
      const latest = s.versions.at(-1);
      // A chat started without any new images reloads to a blank canvas, not the previous chat's latest image.
      setCurrentImageId(latest && (!s.chatStart || latest.createdAt >= s.chatStart) ? latest.id : null);
      return;
    }
    const fresh = s.versions.filter((v) => !known.current!.has(v.id));
    for (const v of fresh) known.current.add(v.id);
    // An invalidated poll can make pre-reset versions look fresh on the next response; only a candidate from
    // this chat may automatically replace the blank canvas.
    const firstCandidate = fresh.find((v) => v.opId && (!s.chatStart || v.createdAt >= s.chatStart));
    if (firstCandidate) setCurrentImageId(firstCandidate.id);
  }, []);

  // Poll the server with ETag + sequence guard: skips unchanged payloads and ignores stale out-of-order responses.
  useEffect(() => {
    let stopped = false;
    let timer: ReturnType<typeof setTimeout> | undefined;
    const tick = async (opts?: { preserveError?: boolean }) => {
      clearTimeout(timer);
      const seq = ++pollSeq.current;
      try {
        const [sRes, cRes] = await Promise.all([fetchState(stateEtag.current), fetchChat(chatEtag.current)]);
        if (stopped || resetInFlight.current || seq < appliedSeq.current) return;
        appliedSeq.current = seq;
        stateEtag.current = sRes.etag;
        chatEtag.current = cRes.etag;
        if (sRes.data !== null) applyState(sRes.data);
        if (cRes.data !== null) {
          setChat(cRes.data);
          lastBusy.current = cRes.data.busy;
        }
        if (!opts?.preserveError) setError(null);
      } catch {
        if (!stopped && !resetInFlight.current && seq >= appliedSeq.current) {
          setError("Studio server not reachable (npm start / npm run server).");
        }
      }
      if (!stopped && seq === pollSeq.current) {
        timer = setTimeout(() => void tick(), lastBusy.current ? 700 : 2500);
      }
    };
    pollNow.current = (opts) => void tick(opts);
    void tick();
    return () => {
      stopped = true;
      clearTimeout(timer);
    };
  }, [applyState]);

  // Load the current image at full resolution (thumbnails come from the server), deduplicating in-flight loads
  // and keeping a small LRU of decoded full-resolution images.
  const currentVersion = useMemo(
    () => state?.versions.find((x) => x.id === currentImageId) ?? null,
    [state?.versions, currentImageId],
  );
  useEffect(() => {
    if (!currentVersion) return;
    const { id, sha, name } = currentVersion;
    if (loaded[id]) {
      imageOrder.current = [...imageOrder.current.filter((x) => x !== id), id];
      return;
    }
    if (inFlightImages.current.has(id)) return;
    inFlightImages.current.add(id);
    imageFromUrl(id, assetUrl(sha), `${id} · ${name}`)
      .then((img) => {
        imageOrder.current = [...imageOrder.current.filter((x) => x !== img.id), img.id];
        setLoaded((prev) => {
          const next = { ...prev, [img.id]: img };
          while (imageOrder.current.length > MAX_LOADED_IMAGES) {
            const evict = imageOrder.current.find((x) => x !== img.id && x !== currentImageId);
            if (!evict) break;
            imageOrder.current = imageOrder.current.filter((x) => x !== evict);
            delete next[evict];
          }
          return next;
        });
      })
      .catch(() => setNotice(`Could not load ${id}.`))
      .finally(() => {
        inFlightImages.current.delete(id);
      });
  }, [currentVersion, currentImageId, loaded]);

  const uploadAll = useCallback(async (files: File[]) => {
    const ids: string[] = [];
    for (const f of files) {
      try {
        const v = await upload(f);
        known.current?.add(v.id);
        ids.push(v.id);
      } catch (e) {
        setNotice(String((e as Error).message));
      }
    }
    pollNow.current();
    return ids;
  }, []);

  const loadFiles = useCallback(
    async (files: File[]) => {
      const ids = await uploadAll(files);
      if (ids.length) setCurrentImageId(ids.at(-1)!);
    },
    [uploadAll],
  );

  /** Files dropped on the chat become references for the next message (the view stays on the current image). */
  const addReferenceFiles = useCallback(
    async (files: File[]) => {
      const ids = await uploadAll(files);
      setRefs((r) => [...r, ...ids.filter((id) => !r.includes(id))].slice(0, 3));
    },
    [uploadAll],
  );

  // Draggable separator between the workspace and the chat.
  function startSplitDrag(e: React.PointerEvent) {
    e.preventDefault();
    const box = panesRef.current!.getBoundingClientRect();
    const move = (ev: PointerEvent) => setSplit(Math.min(85, Math.max(25, ((ev.clientX - box.left) / box.width) * 100)));
    const up = () => {
      window.removeEventListener("pointermove", move);
      window.removeEventListener("pointerup", up);
      setSplit((v) => {
        localStorage.setItem("editor.split", String(Math.round(v)));
        return v;
      });
    };
    window.addEventListener("pointermove", move);
    window.addEventListener("pointerup", up);
  }

  // Paste an image from the clipboard.
  useEffect(() => {
    function onPaste(e: ClipboardEvent) {
      const files = imageFiles(Array.from(e.clipboardData?.items ?? []).flatMap((it) => (it.kind === "file" ? [it.getAsFile()!] : [])));
      if (files.length === 0) return;
      e.preventDefault();
      void loadFiles(files);
    }
    window.addEventListener("paste", onPaste);
    return () => window.removeEventListener("paste", onPaste);
  }, [loadFiles]);

  useEffect(() => {
    if (!notice) return;
    const t = setTimeout(() => setNotice(null), 4000);
    return () => clearTimeout(t);
  }, [notice]);

  // Voice: the assistant's speech streams from the studio while "speak" is on; push-to-talk (hold Space or the
  // mic button) records an utterance, which is transcribed and sent or put in the message box.
  const voice = state?.voice;
  const player = useRef<SpeechPlayer | null>(null);
  const recording = useRef<Promise<Recording> | null>(null);
  const [mic, setMic] = useState<"idle" | "recording" | "transcribing">("idle");
  const onTranscript = useRef<(text: string) => void>(() => {});

  useEffect(() => {
    if (!voice?.speak || !voice.tts) return;
    if (player.current?.sampleRate !== voice.sampleRate) {
      player.current?.close();
      player.current = new SpeechPlayer(voice.sampleRate);
    }
    const p = player.current;
    const es = new EventSource("/api/voice/stream");
    es.onmessage = (m: MessageEvent<string>) => {
      const e = JSON.parse(m.data) as VoiceEvent;
      if (e.type === "audio") p.push(e.pcm);
      else if (e.type === "stop") p.flush();
      else if (e.type === "error") setNotice(`Speech: ${e.message}`);
    };
    // Browsers start audio output only after a user gesture.
    const wake = () => p.resume();
    wake();
    window.addEventListener("pointerdown", wake);
    window.addEventListener("keydown", wake);
    return () => {
      es.close();
      p.flush();
      window.removeEventListener("pointerdown", wake);
      window.removeEventListener("keydown", wake);
    };
  }, [voice?.speak, voice?.tts, voice?.sampleRate]);

  const speaking = !!voice?.speak;
  const startTalk = useCallback(() => {
    if (recording.current) return;
    const reason = micUnavailable();
    if (reason) return setNotice(reason);
    // Barge-in: talking stops the assistant's speech; its turn goes on silently.
    if (speaking) {
      player.current?.flush();
      void interruptSpeech();
    }
    setMic("recording");
    const r = Recording.start();
    recording.current = r;
    r.catch((e: Error) => {
      recording.current = null;
      setMic("idle");
      setError(`Microphone: ${e.message}`);
    });
  }, [speaking]);

  const endTalk = useCallback(async () => {
    const r = recording.current;
    if (!r) return;
    recording.current = null;
    let rec: Recording;
    try {
      rec = await r;
    } catch {
      return; // reported by startTalk
    }
    const { wav, seconds } = await rec.stop();
    if (seconds < 0.3) {
      setMic("idle");
      return setNotice("Hold Space (or the mic button) while you talk.");
    }
    setMic("transcribing");
    try {
      onTranscript.current(await transcribe(wav));
    } catch (e) {
      setError(String((e as Error).message));
    } finally {
      setMic("idle");
    }
  }, []);

  // Hold Space to talk, unless typing (canvas pan is Shift+drag).
  const canListen = !!voice?.stt;
  useEffect(() => {
    if (!canListen) return;
    function down(e: KeyboardEvent) {
      if (e.key !== " " || e.ctrlKey || e.metaKey || e.altKey || isTyping(e.target)) return;
      e.preventDefault();
      if (!e.repeat) startTalk();
    }
    function up(e: KeyboardEvent) {
      if (e.key !== " " || !recording.current) return;
      e.preventDefault(); // also keeps a focused button from being clicked by the released Space
      void endTalk();
    }
    const blur = () => void endTalk();
    window.addEventListener("keydown", down);
    window.addEventListener("keyup", up);
    window.addEventListener("blur", blur);
    return () => {
      window.removeEventListener("keydown", down);
      window.removeEventListener("keyup", up);
      window.removeEventListener("blur", blur);
    };
  }, [canListen, startTalk, endTalk]);

  const selectRegion = useCallback(
    (id: string | null) => {
      setSelectedRegionId(id);
      if (!id) return;
      const r = regions.find((x) => x.id === id);
      if (r) setCurrentImageId(r.imageId);
    },
    [regions],
  );

  const createRegion = useCallback((imageId: string, rect: Rect, strokes?: Stroke[]) => {
    const r = newRegion(imageId, rect, strokes);
    setRegions((rs) => [...rs, r]);
    setChips((cs) => [...cs, r.id]);
    setSelectedRegionId(r.id);
  }, []);

  const updateRegion = useCallback((id: string, patch: Partial<Pick<Region, "rect" | "note" | "strokes">>) => {
    setRegions((rs) => rs.map((r) => (r.id === id ? { ...r, ...patch } : r)));
    // An edited region goes with the next message, so the server (and the assistant) get the change: a region the
    // assistant proposed with mark_region, or one sent earlier, is updated in place under its label.
    setChips((cs) => (cs.includes(id) ? cs : [...cs, id]));
  }, []);

  const deleteRegion = useCallback((id: string) => {
    setRegions((rs) => rs.filter((r) => r.id !== id));
    setChips((cs) => cs.filter((c) => c !== id));
    setSelectedRegionId((s) => (s === id ? null : s));
  }, []);

  const selectImage = useCallback(
    (id: string) => {
      setCurrentImageId(id);
      setSelectedRegionId((s) => (s && regions.find((r) => r.id === s)?.imageId === id ? s : null));
    },
    [regions],
  );

  async function send(override?: string) {
    if (sendingRef.current || resetInFlight.current) return;
    const rawText = override ?? composerText;
    const text = rawText.trim();
    if (!text) return;
    sendingRef.current = true;
    const sentChipIds = new Set(chips);
    const sentRefs = new Set(refs);
    const attached = chips.flatMap((id) => regions.filter((r) => r.id === id));
    const refsToSend = [...refs];
    try {
      const sent = await sendChat({
        // Idempotency key: a retried POST must not submit the message twice. Not crypto.randomUUID(), which
        // browsers only provide in secure contexts (HTTPS/localhost), and the studio is opened over plain HTTP on the LAN.
        requestId: `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 10)}`,
        text,
        image: currentImageId,
        model,
        regions: attached.map((r) => ({ label: r.label, version: r.imageId, ...r.rect, note: r.note, ...(r.strokes ? { strokes: r.strokes } : {}), ...(r.synced ? {} : { fresh: true }) })),
        references: refsToSend,
      });
      const stored = new Map(attached.map((a, i) => [a.id, sent.regions[i] ?? a.label]));
      const labels = new Set([...stored.values()].map((l) => l.toLowerCase()));
      setRegions((rs) =>
        rs.flatMap((r) => {
          const label = stored.get(r.id);
          if (label) return [{ ...r, label, synced: true }];
          return r.synced && labels.has(r.label.toLowerCase()) ? [] : [r];
        }),
      );
      if (override === undefined) {
        setComposerText((cur) => (cur === rawText ? "" : cur));
      } else {
        setComposerText((cur) => (cur === composerText ? "" : cur));
      }
      setChips((cs) => cs.filter((id) => !sentChipIds.has(id)));
      setRefs((rs) => rs.filter((id) => !sentRefs.has(id)));
      pollNow.current();
    } catch (e) {
      setError(String((e as Error).message));
    } finally {
      sendingRef.current = false;
    }
  }

  onTranscript.current = (heard) => {
    if (!heard) return setNotice("Nothing was recognized.");
    const text = composerText.trim() ? `${composerText.trim()} ${heard}` : heard;
    if (voice?.autoSend && !chat.busy) return void send(text);
    setComposerText(text);
    if (voice?.autoSend) setNotice("The assistant is busy: the transcript is in the message box.");
  };

  async function applySettings(body: { thinking?: ThinkingLevel; modelParams?: Record<string, ModelParams | null>; upscale?: UpscaleBack; voice?: Partial<VoiceSettings> }) {
    try {
      await saveSettings(body);
      setNotice("Settings applied.");
      pollNow.current();
    } catch (e) {
      setError(String((e as Error).message));
    }
  }

  async function reset() {
    if (resetInFlight.current || sendingRef.current) return;
    resetInFlight.current = true;
    // Clear immediately so actions taken while the request is in flight are not wiped by its response.
    appliedSeq.current = ++pollSeq.current; // ignore polls that started before the reset
    const previous = { currentImageId, selectedRegionId, chips, refs, regions };
    setCurrentImageId(null);
    setSelectedRegionId(null);
    setChips([]);
    setRefs([]);
    setRegions([]);
    let failed = false;
    try {
      const result = await resetChat();
      if (result.chatStart) seenChatStart.current = result.chatStart;
      appliedSeq.current = ++pollSeq.current; // ignore polls that ran while the reset was in flight
    } catch (e) {
      failed = true;
      appliedSeq.current = ++pollSeq.current;
      setCurrentImageId(previous.currentImageId);
      setSelectedRegionId(previous.selectedRegionId);
      setChips(previous.chips);
      setRefs(previous.refs);
      setRegions(previous.regions);
      setError(String((e as Error).message));
    } finally {
      resetInFlight.current = false;
      pollNow.current({ preserveError: failed });
    }
  }

  const loadedImages = useMemo(() => Object.values(loaded), [loaded]);
  const handleLoadFiles = useCallback((files: File[]) => void loadFiles(files), [loadFiles]);

  return (
    <div className="app">
      <header className="topbar">
        <strong>Editor</strong>
        <span className="topbar-sub">local studio · phase 1</span>
        {notice && <span className="notice">{notice}</span>}
        <span className="gpu-chip" data-testid="gpu" title="GPU 0 supervisor state">
          GPU: {state?.gpu ?? "?"}
        </span>
      </header>
      <main className="panes" ref={panesRef}>
        <div className="pane pane-workspace" style={{ flexBasis: `${split}%` }}>
          <Workspace
            images={loadedImages}
            currentImageId={currentImageId}
            regions={regions}
            selectedRegionId={selectedRegionId}
            onSelectRegion={selectRegion}
            onCreateRegion={createRegion}
            onUpdateRegion={updateRegion}
            onDeleteRegion={deleteRegion}
            onLoadFiles={handleLoadFiles}
            strip={
              <CandidateStrip
                versions={state?.versions ?? []}
                ops={state?.ops ?? []}
                currentImageId={currentImageId}
                regions={regions}
                chatStart={state?.chatStart}
                scores={new Map((state?.preferenceEvents ?? []).map((e) => [e.image, e.score]))}
                onSelectImage={selectImage}
                onHide={(id, hidden) => {
                  hideVersions([id], hidden)
                    .then(() => pollNow.current())
                    .catch((e) => setError(String((e as Error).message)));
                }}
                onScore={(id, score) => {
                  scoreImage(id, score)
                    .then(() => pollNow.current())
                    .catch((e) => setError(String((e as Error).message)));
                }}
              />
            }
          />
        </div>
        <div className="splitter" onPointerDown={startSplitDrag} title="Drag to resize" data-testid="splitter" />
        <div className="pane pane-chat">
          <ChatPanel
            chat={chat}
            versions={state?.versions ?? []}
            ops={state?.ops ?? []}
            regions={regions}
            text={composerText}
            chips={chips}
            refs={refs}
            thinking={state?.thinking ?? "low"}
            upscale={state?.upscale ?? "lanczos"}
            modelParams={state?.modelParams[model] ?? {}}
            recipeDefaults={state?.recipeDefaults[model] ?? {}}
            samplers={state?.samplers ?? []}
            onThinkingChange={(t) => void applySettings({ thinking: t })}
            onUpscaleChange={(u) => void applySettings({ upscale: u })}
            voice={voice ?? null}
            mic={mic}
            micUnavailable={canListen ? micUnavailable() : null}
            onVoiceChange={(v) => {
              appliedSeq.current = ++pollSeq.current; // ignore in-flight polls started before this toggle
              setState((s) => s && { ...s, voice: { ...s.voice, ...v } }); // show the change now; the next poll confirms it
              void applySettings({ voice: v });
            }}
            onTalkStart={startTalk}
            onTalkEnd={() => void endTalk()}
            onSaveModelParams={(p) => void applySettings({ modelParams: { [model]: p } })}
            onAttachCurrentAsRef={() => currentImageId && setRefs((r) => (r.includes(currentImageId) ? r : [...r, currentImageId].slice(0, 3)))}
            onRemoveRef={(id) => setRefs((r) => r.filter((x) => x !== id))}
            onDropReferenceFiles={(files) => void addReferenceFiles(files)}
            onReset={() => void reset()}
            selectedRegionId={selectedRegionId}
            currentImageId={currentImageId}
            model={model}
            models={state ? [...new Set([...state.models.generate, ...state.models.edit])] : [model]}
            gpu={state?.gpu ?? "?"}
            error={error}
            onModelChange={setModel}
            onTextChange={setComposerText}
            onRemoveChip={(id) => setChips((cs) => cs.filter((c) => c !== id))}
            onChipClick={(id) => selectRegion(id)}
            onSelectImage={selectImage}
            onSend={() => void send()}
            onStop={() => void stop().then(() => pollNow.current())}
          />
        </div>
      </main>
    </div>
  );
}
