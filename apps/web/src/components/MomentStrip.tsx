"use client";

import { Check, Plus } from "lucide-react";
import { evidenceKey } from "@/lib/evidence";
import { formatMs } from "@/lib/hash";
import { useSession } from "@/lib/session-context";
import type { MediaEvidence, VideoMoment } from "@/lib/types";

export function MomentStrip({ moments, items, onOpen }: {
  moments: VideoMoment[];
  items: MediaEvidence[];
  onOpen: (item: MediaEvidence) => void;
}) {
  const { selectedMedia, toggleSelectedMedia } = useSession();
  if (!moments.length) return null;
  const selected = new Set(selectedMedia.map(evidenceKey));
  return (
    <div className="flex flex-wrap items-center gap-2 text-xs">
      <span className="font-label text-on-surface-variant">Khoảnh khắc khớp:</span>
      {moments.map((m) => {
        const asset = items.find((it) => it.asset_id === m.asset_id);
        const item: MediaEvidence = { ...m, kind: "video", filename: asset?.filename ?? "Video", thumbnail_url: null };
        const key = evidenceKey(item);
        const active = selected.has(key);
        const label = `${formatMs(m.start_ms)} – ${formatMs(m.end_ms)}`;
        return (
          <div key={key} className="inline-flex rounded border border-outline-variant bg-surface-container hover:border-selection-accent">
            <button type="button" className="px-2.5 py-1 font-mono text-[11px]" title={item.filename} onClick={() => onOpen(item)}>
              {label}
            </button>
            <button type="button" aria-label={`${active ? "Bỏ chọn" : "Chọn"} đoạn ${label}`} aria-pressed={active}
              className="px-1.5 border-l border-outline-variant aria-pressed:bg-selection-accent aria-pressed:text-on-selection-accent"
              onClick={() => toggleSelectedMedia(item)}>
              {active ? <Check size={14} /> : <Plus size={14} />}
            </button>
          </div>
        );
      })}
    </div>
  );
}
