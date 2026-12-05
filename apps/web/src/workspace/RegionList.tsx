import type { Region } from "./model";

interface RegionListProps {
  regions: Region[];
  selectedId: string | null;
  onSelect: (id: string) => void;
  onNoteChange: (id: string, note: string) => void;
  onDelete: (id: string) => void;
}

export function noteInputId(regionId: string): string {
  return `region-note-${regionId}`;
}

/** Side list of the current image's regions with editable notes. */
export function RegionList({ regions, selectedId, onSelect, onNoteChange, onDelete }: RegionListProps) {
  if (regions.length === 0) return null;
  return (
    <div className="region-list" data-testid="region-list">
      {regions.map((r) => (
        <div key={r.id} className={`region-item${r.id === selectedId ? " region-item-selected" : ""}`}>
          <button type="button" className="region-label" onClick={() => onSelect(r.id)} title="Select region">
            {r.label}
          </button>
          <input
            id={noteInputId(r.id)}
            className="region-note"
            value={r.note}
            placeholder="note…"
            onFocus={() => onSelect(r.id)}
            onChange={(e) => onNoteChange(r.id, e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" || e.key === "Escape") e.currentTarget.blur();
            }}
          />
          <button type="button" className="region-delete" onClick={() => onDelete(r.id)} aria-label={`Delete ${r.label}`}>
            ×
          </button>
        </div>
      ))}
    </div>
  );
}
