import { useEffect, useRef, useState } from "react";
import { assetUrl, thumbUrl, type ImageOp, type Version } from "../api";
import type { Region } from "./model";

interface CandidateStripProps {
  versions: Version[];
  ops: ImageOp[];
  currentImageId: string | null;
  regions: Region[];
  /** Start of the current chat; images from before it are shown only with "All". */
  chatStart?: string;
  /** Human scores (preference events), image id → latest score. */
  scores?: Map<string, number>;
  onSelectImage: (id: string) => void;
  onHide: (id: string, hidden: boolean) => void;
  onScore?: (id: string, score: number) => void;
}

const short: Record<string, string> = {
  "qwen-image-21": "qwen",
  "qwen-image-21-turbo": "turbo",
  "flux3-klein": "flux3",
  ideogram4: "ideo4",
  "z-image-turbo": "z-turbo",
  "z-image": "z-img",
  "fibo2-dev": "fibo2",
  "fibo2-edit-turbo": "fibo2-et",
  "moss-image-sft": "moss",
};

/**
 * The session's images, oldest first; candidates of one operation share a group outline. By default only images
 * of the current chat (plus the one being viewed), without the ones the user hid.
 */
export function CandidateStrip({ versions, ops, currentImageId, regions, chatStart, scores, onSelectImage, onHide, onScore }: CandidateStripProps) {
  const ref = useRef<HTMLDivElement>(null);
  const [scope, setScope] = useState<"chat" | "all">(() => (localStorage.getItem("editor.stripScope") === "all" ? "all" : "chat"));
  const [showHidden, setShowHidden] = useState(false);
  const [scoring, setScoring] = useState<string | null>(null); // version id with the score popover open
  useEffect(() => localStorage.setItem("editor.stripScope", scope), [scope]);

  const inScope = versions.filter((v) => scope === "all" || !chatStart || v.createdAt >= chatStart || v.id === currentImageId);
  const hiddenCount = inScope.filter((v) => v.hidden).length;
  const shown = inScope.filter((v) => showHidden || !v.hidden);

  useEffect(() => {
    ref.current?.querySelector(".thumb-current")?.scrollIntoView({ block: "nearest", inline: "nearest" });
  }, [currentImageId, shown.length]);

  return (
    <div className="strip" data-testid="candidate-strip">
      {versions.length > 0 && (
        <div className="strip-controls">
          <div className="seg" role="group" aria-label="Images shown">
            <button type="button" className={scope === "chat" ? "active" : ""} onClick={() => setScope("chat")} title="Images made or opened since the last New chat">
              This chat
            </button>
            <button type="button" className={scope === "all" ? "active" : ""} onClick={() => setScope("all")} title="Every image of the session">
              All
            </button>
          </div>
          {hiddenCount > 0 && (
            <button type="button" className={`strip-hidden${showHidden ? " active" : ""}`} onClick={() => setShowHidden((s) => !s)} data-testid="show-hidden">
              Hidden ({hiddenCount})
            </button>
          )}
        </div>
      )}
      <div className="strip-scroll" ref={ref}>
        {versions.length === 0 && <div className="strip-hint">Open, drop or paste an image, or ask for a new one in the chat.</div>}
        {versions.length > 0 && shown.length === 0 && <div className="strip-hint">No images in this chat yet. Press All to see earlier ones.</div>}
        {shown.map((v, i) => {
          const count = regions.filter((r) => r.imageId === v.id).length;
          const op = v.opId ? ops.find((o) => o.id === v.opId) : undefined;
          const newGroup = i === 0 || shown[i - 1]!.opId !== v.opId || !v.opId;
          return (
            // A link to the full-resolution file, so the browser's "Save link as…" saves the real image; a click selects.
            <a
              key={v.id}
              href={assetUrl(v.sha)}
              download={`${v.id}.png`}
              className={`thumb${v.id === currentImageId ? " thumb-current" : ""}${newGroup ? " thumb-group" : ""}${v.hidden ? " thumb-hidden" : ""}`}
              onClick={(e) => {
                e.preventDefault();
                onSelectImage(v.id);
              }}
              title={`${v.id} — ${v.name} — ${v.width}×${v.height}${v.parent ? ` — from ${v.parent}` : ""}${op ? ` — ${op.kind} with ${op.model}` : ""}`}
              data-version={v.id}
            >
              <img src={thumbUrl(v.sha)} alt={v.id} draggable={false} />
              <span className="thumb-index">{v.id}</span>
              {op && <span className="thumb-model">{short[op.model] ?? op.model}</span>}
              {count > 0 && <span className="thumb-badge" title={`${count} region(s)`}>{count}▭</span>}
              {scores?.has(v.id) && (
                <span className="thumb-score" title={`Your score: ${scores.get(v.id)}/5`}>
                  ★{scores.get(v.id)}
                </span>
              )}
              {onScore && (
                <span
                  role="button"
                  className="thumb-rate"
                  data-testid="thumb-rate"
                  title="Score this image 1–5 (an autonomous run uses your score as feedback)"
                  onClick={(e) => {
                    e.preventDefault();
                    e.stopPropagation();
                    setScoring((s) => (s === v.id ? null : v.id));
                  }}
                >
                  ✎
                </span>
              )}
              {scoring === v.id && (
                <span className="thumb-score-picker" role="group" aria-label={`Score ${v.id}`}>
                  {[1, 2, 3, 4, 5].map((n) => (
                    <span
                      key={n}
                      role="button"
                      data-testid={`thumb-score-${n}`}
                      onClick={(e) => {
                        e.preventDefault();
                        e.stopPropagation();
                        onScore?.(v.id, n);
                        setScoring(null);
                      }}
                    >
                      {n}
                    </span>
                  ))}
                </span>
              )}
              <span
                role="button"
                className="thumb-hide"
                data-testid="thumb-hide"
                title={v.hidden ? "Show in the strip again" : "Hide from the strip (nothing is deleted)"}
                onClick={(e) => {
                  e.preventDefault();
                  e.stopPropagation();
                  onHide(v.id, !v.hidden);
                }}
              >
                {v.hidden ? "↺" : "×"}
              </span>
            </a>
          );
        })}
      </div>
    </div>
  );
}
