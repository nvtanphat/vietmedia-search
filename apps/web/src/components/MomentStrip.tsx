"use client";

import { formatMs } from "@/lib/hash";

export interface VideoMomentChip {
  asset_id: string;
  segment_id: string;
  anchor_segment_id?: string | null;
  start_ms: number;
  end_ms: number;
  score: number;
  modality: string;
}

export function MomentStrip({
  moments,
  titleForAsset,
  onSelect,
}: {
  moments: VideoMomentChip[];
  titleForAsset: (assetId: string) => string;
  onSelect: (m: VideoMomentChip) => void;
}) {
  if (!moments.length) return null;
  return (
    <div className="flex flex-wrap items-center gap-2 text-xs">
      <span className="font-label text-on-surface-variant">Khoảnh khắc khớp:</span>
      {moments.map((m) => (
        <button
          key={`${m.asset_id}-${m.start_ms}-${m.end_ms}`}
          type="button"
          onClick={() => onSelect(m)}
          className="px-2.5 py-1 rounded border border-outline-variant bg-surface-container font-mono text-[11px] hover:border-selection-accent"
          title={titleForAsset(m.asset_id)}
        >
          {formatMs(m.start_ms)} – {formatMs(m.end_ms)}
        </button>
      ))}
    </div>
  );
}
