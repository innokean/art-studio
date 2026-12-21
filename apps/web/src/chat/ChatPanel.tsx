import { memo, useEffect, useRef, useState, type DragEvent, type KeyboardEvent } from "react";
import { assetUrl, thumbUrl, type ChatItem, type ChatView, type ImageOp, type ModelParams, type ThinkingLevel, type UpscaleBack, type Version, type VoiceSettings, type VoiceState } from "../api";
import { imageFiles, type Region } from "../workspace/model";

interface ChatPanelProps {
  chat: ChatView;
  versions: Version[];
  ops: ImageOp[];
  regions: Region[];
  text: string;
  chips: string[];
  refs: string[];
  selectedRegionId: string | null;
  currentImageId: string | null;
  model: string;
  models: string[];
  thinking: ThinkingLevel;
  upscale: UpscaleBack;
  modelParams: ModelParams;
  recipeDefaults: ModelParams;
  samplers: readonly string[];
  gpu: string;
  error: string | null;
  onModelChange: (m: string) => void;
  onThinkingChange: (t: ThinkingLevel) => void;
  onUpscaleChange: (u: UpscaleBack) => void;
  /** Voice models and settings; null before the first state. */
  voice: VoiceState | null;
  mic: "idle" | "recording" | "transcribing";
  /** Why the microphone cannot be used here (null: it can, or no transcription model). */
  micUnavailable: string | null;
  onVoiceChange: (v: Partial<VoiceSettings>) => void;
  onTalkStart: () => void;
  onTalkEnd: () => void;
  onSaveModelParams: (p: ModelParams | null) => void;
  onTextChange: (text: string) => void;
  onRemoveChip: (regionId: string) => void;
  onChipClick: (regionId: string) => void;
  onAttachCurrentAsRef: () => void;
  onRemoveRef: (versionId: string) => void;
  onDropReferenceFiles: (files: File[]) => void;
  onSelectImage: (versionId: string) => void;
  onSend: () => void;
  onStop: () => void;
  onReset: () => void;
}

const TOOL_LABEL: Record<string, string> = { generate: "Generate", edit: "Edit", heal: "Heal", adjust: "Adjust", clone: "Clone", warp: "Warp", import_image: "Import", export_image: "Export", bash: "Bash", read: "Read", write: "Write", edit_file: "Edit file", inspect: "Inspect", review: "Review" };

function Thumb({ v, onSelectImage }: { v: Version; onSelectImage: (id: string) => void }) {
  return (
    <a
      className="tool-thumb"
      href={assetUrl(v.sha)}
      download={`${v.id}.png`}
      onClick={(e) => {
        e.preventDefault();
        onSelectImage(v.id);
      }}
      title={`Show ${v.id} (right-click → Save link as… for the full image)`}
    >
      <img src={thumbUrl(v.sha)} alt={v.id} />
      <span>{v.id}</span>
    </a>
  );
}

/** What was actually sent to sd-server for this op. */
function OpDetails({ op }: { op: ImageOp }) {
  const p = op.params ?? {};
  const g = (p.guidance as { txt_cfg?: number } | undefined)?.txt_cfg;
  const rows: [string, string][] = [
    ["status", `${op.status}${op.error ? ` — ${op.error}` : ""}`],
    ["model", op.model],
    ...((op.kind !== "generate" && op.kind !== "edit")
      ? []
      : ([
          ["seed", String(op.seed)],
          ["steps / cfg / sampler", `${String(p.sample_steps ?? "?")} / ${g ?? "?"} / ${String(p.sample_method ?? "?")}`],
        ] as [string, string][])),
    ...(op.kind === "retouch"
      ? ([["settings", Object.entries(p).map(([k, v]) => `${k} ${JSON.stringify(v)}`).join(", ") || "—"]] as [string, string][])
      : ([["model resolution", op.plan ? `${op.plan.width}×${op.plan.height}` : "?"]] as [string, string][])),
  ];
  if (op.plan?.context) rows.push(["context crop", `x=${op.plan.context.x} y=${op.plan.context.y} w=${op.plan.context.w} h=${op.plan.context.h}`]);
  if (op.regions.length) rows.push(["regions", op.regions.map((r) => `${r.label} ${r.strokes?.length ? "painted, bounds " : ""}${r.x},${r.y} ${r.w}×${r.h}`).join("; ")]);
  if (op.references?.length) rows.push(["references", op.references.join(", ")]);
  if (op.strength !== undefined) rows.push(["refine strength", String(op.strength)]);
  const e = op.enhanced;
  if (e) rows.push(["prompt enhancer", e.error ? `${e.model} failed — ${e.error}; prompt used as written` : `${e.model} · ${(e.ms / 1000).toFixed(1)} s${e.ratio ? ` · chose ${e.ratio}` : ""}`]);
  if (op.renderMs) rows.push([(op.kind !== "generate" && op.kind !== "edit") ? "time" : "render time", `${(op.renderMs / 1000).toFixed(1)} s`]);
  for (const b of op.blend ?? [])
    rows.push([
      `blend ${b.version}`,
      `model shifted the surroundings by ${b.marginShift.toFixed(1)} levels; corrected gain ${b.gain.map((g) => g.toFixed(2)).join("/")}, offset ${b.offset.map((o) => (o >= 0 ? "+" : "") + o.toFixed(1)).join("/")}, residual ${b.membrane.toFixed(1)}; ${Math.round(b.keptOriginal * 100)}% of the box kept original`,
    ]);
  return (
    <details className="tool-raw">
      <summary>Sent to model</summary>
      <table className="op-table">
        <tbody>
          {rows.map(([k, v]) => (
            <tr key={k}>
              <th>{k}</th>
              <td>{v}</td>
            </tr>
          ))}
        </tbody>
      </table>
      {op.plan?.prompt && <pre className="op-prompt">{op.plan.prompt}</pre>}
      {e && !e.error && (
        <details className="op-enhancer">
          <summary>Enhancer input{e.thinking ? " and reasoning" : ""}</summary>
          <pre className="op-prompt">{e.input}</pre>
          {e.thinking && <pre className="op-prompt op-thinking">{e.thinking}</pre>}
        </details>
      )}
    </details>
  );
}

const ToolCard = memo(function ToolCard({ item, versions, ops, onSelectImage }: { item: ChatItem; versions: Version[]; ops: ImageOp[]; onSelectImage: (id: string) => void }) {
  const t = item.tool!;
  const args = t.args ?? {};
  const candidates = t.details?.candidates ?? [];
  const op = t.details?.opId ? ops.find((o) => o.id === t.details!.opId) : undefined;
  const refs = Array.isArray(args.references) && args.references.length ? ` · refs ${(args.references as string[]).join(", ")}` : "";
  const summary =
    t.name === "edit"
      ? `${String(args.image ?? "")}${Array.isArray(args.regions) && args.regions.length ? ` · ${(args.regions as string[]).join(", ")}` : " · whole image"}${refs} · ${String(args.model ?? op?.model ?? "active model")} — ${String(args.instruction ?? "")}`
      : t.name === "bash"
        ? String(args.command ?? "")
      : ["read", "write", "edit_file", "export_image", "import_image"].includes(t.name)
        ? [args.image, args.path, args.over ? `over ${String(args.over)}` : ""].filter(Boolean).join(" · ")
      : ["heal", "adjust", "clone", "warp"].includes(t.name)
        ? `${String(args.image ?? "")} · ${((args.regions as string[] | undefined) ?? []).join(", ")} · ${op?.prompt ?? t.name}`
      : t.name === "generate"
        ? `${String(args.model ?? op?.model ?? "active model")} × ${String(args.n ?? 4)}${refs} — ${String(args.prompt ?? "")}`
        : t.name === "review"
          ? ((args.images as string[] | undefined)?.join(", ") ?? "")
          : t.name === "inspect"
            ? `${String(args.image ?? "")}${args.region ? ` · ${String(args.region)}` : ""}`
            : JSON.stringify(args);
  return (
    <article className={`msg msg-tool${t.isError ? " msg-error" : ""}`} data-testid="chat-tool">
      <div className="msg-head">
        <span>{TOOL_LABEL[t.name] ?? t.name}</span>
      </div>
      <p className="tool-summary" title={summary}>
        {summary}
      </p>
      {candidates.length > 0 && (
        <div className="tool-thumbs">
          {candidates.map((id) => {
            const v = versions.find((x) => x.id === id);
            return v ? <Thumb key={id} v={v} onSelectImage={onSelectImage} /> : null;
          })}
        </div>
      )}
      {t.isError && <p className="msg-text">{item.text}</p>}
      {op && <OpDetails op={op} />}
      {["bash", "read", "write", "edit_file"].includes(t.name) && !t.isError && item.text && (
        <details className="tool-raw">
          <summary>{t.name === "write" ? "Content" : "Output"}</summary>
          <pre className="op-prompt">{t.name === "write" ? String(args.content ?? "") : item.text}</pre>
        </details>
      )}
      {t.name === "review" && !t.isError && (
        <details className="tool-raw">
          <summary>Full review</summary>
          <p className="msg-text">{item.text}</p>
        </details>
      )}
    </article>
  );
});

function Thinking({ text, open }: { text: string; open?: boolean }) {
  return (
    <details className="thinking" open={open}>
      <summary>Thinking</summary>
      <pre>{text}</pre>
    </details>
  );
}

function ModelSettings(props: { model: string; params: ModelParams; defaults: ModelParams; samplers: readonly string[]; onSave: (p: ModelParams | null) => void }) {
  const [draft, setDraft] = useState<Record<string, string>>({});
  // The state snapshot is re-parsed on every poll, so `props.params` is a new object each time even when
  // nothing changed; keying the effect on the values (not the identity) keeps the draft while typing.
  const savedKey = JSON.stringify(props.params);
  useEffect(() => {
    const p = JSON.parse(savedKey) as ModelParams;
    setDraft({
      sample_steps: p.sample_steps?.toString() ?? "",
      txt_cfg: p.txt_cfg?.toString() ?? "",
      sample_method: p.sample_method ?? "",
      seed: p.seed?.toString() ?? "",
      enhance: p.enhance === undefined ? "" : p.enhance ? "on" : "off",
    });
  }, [props.model, savedKey]);
  const d = props.defaults;
  const num = (v: string) => (v.trim() === "" ? undefined : Number(v));
  return (
    <div className="model-settings" data-testid="model-settings">
      <div className="model-settings-title">
        {props.model} parameters <span className="hint">empty = recipe default · applied to the next render, no restart</span>
      </div>
      <label>
        steps
        <input type="number" min={1} max={150} placeholder={String(d.sample_steps ?? "")} value={draft.sample_steps ?? ""} onChange={(e) => setDraft({ ...draft, sample_steps: e.target.value })} />
      </label>
      <label>
        cfg
        <input type="number" step={0.1} min={0} max={30} placeholder={String(d.txt_cfg ?? "")} value={draft.txt_cfg ?? ""} onChange={(e) => setDraft({ ...draft, txt_cfg: e.target.value })} />
      </label>
      <label>
        sampler
        <select value={draft.sample_method ?? ""} onChange={(e) => setDraft({ ...draft, sample_method: e.target.value })}>
          <option value="">default ({d.sample_method ?? "?"})</option>
          {props.samplers.map((s) => (
            <option key={s} value={s}>
              {s}
            </option>
          ))}
        </select>
      </label>
      <label>
        seed
        <input type="number" placeholder="random" value={draft.seed ?? ""} onChange={(e) => setDraft({ ...draft, seed: e.target.value })} />
      </label>
      {d.enhance !== undefined && (
        <label title="Rewrite prompts with the model's own prompt enhancer (runs on the second GPU) before rendering. The assistant may still turn it on or off when you ask.">
          prompt enhancer
          <select value={draft.enhance ?? ""} onChange={(e) => setDraft({ ...draft, enhance: e.target.value })}>
            <option value="">default ({d.enhance ? "on" : "off"})</option>
            <option value="on">on</option>
            <option value="off">off</option>
          </select>
        </label>
      )}
      <div className="model-settings-actions">
        <button
          type="button"
          onClick={() =>
            props.onSave({ sample_steps: num(draft.sample_steps ?? ""), txt_cfg: num(draft.txt_cfg ?? ""), sample_method: draft.sample_method || undefined, seed: num(draft.seed ?? ""), enhance: draft.enhance ? draft.enhance === "on" : undefined })
          }
        >
          Apply
        </button>
        <button type="button" onClick={() => props.onSave(null)}>
          Defaults
        </button>
      </div>
    </div>
  );
}

export function ChatPanel(props: ChatPanelProps) {
  const { chat, regions, text, chips, selectedRegionId } = props;
  const listRef = useRef<HTMLDivElement>(null);
  const [showSettings, setShowSettings] = useState(false);
  const [dropActive, setDropActive] = useState(false);

  useEffect(() => {
    const el = listRef.current;
    if (el) el.scrollTop = el.scrollHeight;
  }, [chat.items.length, chat.partial, chat.partialThinking, chat.busy]);

  const label = (id: string) => regions.find((r) => r.id === id)?.label ?? "?";
  const canSend = text.trim().length > 0;
  const voice = props.voice;
  const running = chat.tools.find((t) => t.status !== "done");
  const overridden = Object.values(props.modelParams).some((v) => v !== undefined);

  function onKeyDown(e: KeyboardEvent<HTMLTextAreaElement>) {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      if (canSend) props.onSend();
    }
  }

  function onDrop(e: DragEvent) {
    e.preventDefault();
    setDropActive(false);
    const files = imageFiles(e.dataTransfer.files);
    if (files.length) props.onDropReferenceFiles(files);
  }

  return (
    <section
      className={`chat${dropActive ? " chat-drop" : ""}`}
      aria-label="Chat"
      onDragOver={(e) => {
        if (Array.from(e.dataTransfer.types).includes("Files")) {
          e.preventDefault();
          setDropActive(true);
        }
      }}
      onDragLeave={(e) => {
        if (!e.currentTarget.contains(e.relatedTarget as Node | null)) setDropActive(false);
      }}
      onDrop={onDrop}
    >
      <div className="chat-bar">
        <button type="button" onClick={props.onReset} disabled={chat.busy} title="Start a new chat: clear the canvas and attachments; images stay in the gallery" data-testid="new-chat">
          New chat
        </button>
        <label className="chat-bar-field" title="How much the assistant thinks before acting (slower, more careful)">
          thinking
          <select value={props.thinking} onChange={(e) => props.onThinkingChange(e.target.value as ThinkingLevel)} data-testid="thinking">
            {(["off", "low", "medium", "high"] as const).map((l) => (
              <option key={l} value={l}>
                {l}
              </option>
            ))}
          </select>
        </label>
        <label
          className="chat-bar-field"
          title="How an edit render is enlarged back to the image size when the render was at the model's pixel budget: Lanczos or bilinear interpolation."
        >
          upscale back
          <select value={props.upscale} onChange={(e) => props.onUpscaleChange(e.target.value as UpscaleBack)} data-testid="upscale">
            <option value="lanczos">lanczos</option>
            <option value="bilinear">bilinear</option>
          </select>
        </label>
        {voice?.tts && (
          <label className="chat-bar-field" title="Read the assistant's replies aloud (talking stops the speech)">
            <input type="checkbox" checked={voice.speak} onChange={(e) => props.onVoiceChange({ speak: e.target.checked })} data-testid="voice-speak" />
            speak
          </label>
        )}
        {voice?.tts && voice.speak && voice.voices.length > 1 && (
          <select value={voice.voice ?? ""} onChange={(e) => props.onVoiceChange({ voice: e.target.value || null })} title="Voice" data-testid="voice-voice">
            <option value="">default voice</option>
            {voice.voices.map((v) => (
              <option key={v} value={v}>
                {v}
              </option>
            ))}
          </select>
        )}
        {voice?.stt && (
          <label className="chat-bar-field" title="Send what you said at once; off: put it in the message box to edit first">
            <input type="checkbox" checked={voice.autoSend} onChange={(e) => props.onVoiceChange({ autoSend: e.target.checked })} data-testid="voice-autosend" />
            auto-send
          </label>
        )}
        <button type="button" className={showSettings ? "active" : ""} onClick={() => setShowSettings((s) => !s)} title="Model parameters" data-testid="settings-toggle">
          ⚙ {props.model}
          {overridden ? " *" : ""}
        </button>
      </div>
      {showSettings && <ModelSettings model={props.model} params={props.modelParams} defaults={props.recipeDefaults} samplers={props.samplers} onSave={props.onSaveModelParams} />}
      <div className="chat-list" ref={listRef} data-testid="chat-list">
        {chat.items.length === 0 && (
          <div className="chat-empty">
            Ask for a new image, or open one, draw boxes with <kbd>R</kbd> around what should change, and describe the change. Drop images here to use them as references.
          </div>
        )}
        {chat.items.map((m) =>
          m.role === "tool" ? (
            <ToolCard key={m.id} item={m} versions={props.versions} ops={props.ops} onSelectImage={props.onSelectImage} />
          ) : m.role === "reset" ? (
            <div key={m.id} className="chat-reset" data-testid="chat-reset">
              {m.text}
            </div>
          ) : m.role === "error" ? (
            <div key={m.id} className="chat-run-failure" data-testid="chat-run-failure">
              {m.text}
            </div>
          ) : (
            <article key={m.id} className={`msg msg-${m.role}`} data-testid="chat-message">
              <div className="msg-head">
                <span>{m.role === "user" ? "You" : "Assistant"}</span>
                {m.role === "user" && m.data && (
                  <span className="msg-meta">
                    {m.data.image ?? "no image"}
                    {m.data.regions.length > 0 && ` · ${m.data.regions.join(", ")}`}
                    {m.data.references?.length ? ` · refs ${m.data.references.join(", ")}` : ""} · {m.data.model}
                  </span>
                )}
                {m.aborted && <span className="msg-meta">interrupted</span>}
              </div>
              {m.thinking && <Thinking text={m.thinking} />}
              {m.text && <p className="msg-text">{m.text}</p>}
            </article>
          ),
        )}
        {chat.busy && (
          <article className="msg msg-assistant msg-live" data-testid="chat-live">
            <div className="msg-head">
              <span>Assistant</span>
              <span className="msg-meta">
                {running ? `${running.name}: ${running.details?.state ?? "running"}` : "thinking"} · GPU: {props.gpu}
              </span>
            </div>
            {chat.partialThinking && <Thinking text={chat.partialThinking} open />}
            {chat.partial ? <p className="msg-text">{chat.partial}</p> : <p className="msg-text working">working…</p>}
          </article>
        )}
      </div>
      <div className="composer">
        {props.error && <div className="composer-error">{props.error}</div>}
        <div className="chips composer-chips" data-testid="composer-chips">
          <span className="hint">On {props.currentImageId ?? "no image"} ·</span>
          {chips.map((id) => (
            <span key={id} className={`chip${id === selectedRegionId ? " chip-selected" : ""}`}>
              <button type="button" className="chip-label" onClick={() => props.onChipClick(id)}>
                {label(id)}
              </button>
              <button type="button" className="chip-x" aria-label={`Remove ${label(id)}`} onClick={() => props.onRemoveChip(id)}>
                ×
              </button>
            </span>
          ))}
          {props.refs.map((id) => {
            const v = props.versions.find((x) => x.id === id);
            return (
              <span key={id} className="chip chip-ref" title={`Reference ${id}`} data-testid="ref-chip">
                {v && <img src={thumbUrl(v.sha, 64)} alt="" />}
                <button type="button" className="chip-label" onClick={() => props.onSelectImage(id)}>
                  ref {id}
                </button>
                <button type="button" className="chip-x" aria-label={`Remove reference ${id}`} onClick={() => props.onRemoveRef(id)}>
                  ×
                </button>
              </span>
            );
          })}
          <button type="button" className="chip-add" onClick={props.onAttachCurrentAsRef} disabled={!props.currentImageId} title="Attach the image you are viewing as a reference (or drop image files onto the chat)" data-testid="add-ref">
            + ref
          </button>
          {chips.length === 0 && props.refs.length === 0 && <span className="hint">draw boxes (R) to attach them</span>}
        </div>
        <div className="composer-row">
          <textarea
            value={text}
            placeholder="Describe the image or the change… (Enter to send, Shift+Enter for a new line)"
            onChange={(e) => props.onTextChange(e.target.value)}
            onKeyDown={onKeyDown}
            rows={3}
            data-testid="composer-text"
          />
          <div className="composer-side">
            <select value={props.model} onChange={(e) => props.onModelChange(e.target.value)} data-testid="model" title="Active model">
              {props.models.map((m) => (
                <option key={m} value={m}>
                  {m}
                </option>
              ))}
            </select>
            {voice?.stt && (
              <button
                type="button"
                className={`mic mic-${props.mic}`}
                disabled={!!props.micUnavailable || props.mic === "transcribing"}
                title={props.micUnavailable ?? "Hold to talk (or hold Space)"}
                onPointerDown={(e) => {
                  e.currentTarget.setPointerCapture(e.pointerId);
                  props.onTalkStart();
                }}
                onPointerUp={props.onTalkEnd}
                onPointerCancel={props.onTalkEnd}
                data-testid="mic"
              >
                {props.mic === "recording" ? "● Listening…" : props.mic === "transcribing" ? "Transcribing…" : "🎤 Hold to talk"}
              </button>
            )}
            {chat.busy ? (
              <button type="button" className="send stop" onClick={props.onStop} data-testid="stop">
                Stop
              </button>
            ) : (
              <button type="button" className="send" disabled={!canSend} onClick={props.onSend} data-testid="send">
                Send
              </button>
            )}
          </div>
        </div>
      </div>
    </section>
  );
}
