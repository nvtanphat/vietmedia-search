"use client";

import { ArrowUpRight, Film, Image as ImageIcon, Volume2 } from "lucide-react";
import { formatMs } from "@/lib/hash";
import type { CitationItem } from "@/lib/types";

function citationMetaLabel(citation: CitationItem): string {
  if (citation.start_ms !== null && citation.start_ms !== undefined) {
    const prefix = citation.kind === "audio" ? "Audio" : "Video";
    const end = citation.end_ms != null ? ` – ${formatMs(citation.end_ms)}` : "";
    return `${prefix} ${formatMs(citation.start_ms)}${end}`;
  }
  return Array.isArray(citation.bbox) && citation.bbox.length === 4 ? `Vùng · ${citation.evidence_id}` : citation.evidence_id;
}

function CitationThumb({ thumbnailUrl, citation }: { thumbnailUrl?: string | null; citation: CitationItem }) {
  return (
    <div className="w-11 h-9 rounded-sm bg-surface-container-low overflow-hidden shrink-0 flex items-center justify-center text-on-surface-variant border border-outline-variant">
      {thumbnailUrl ? (
        // eslint-disable-next-line @next/next/no-img-element
        <img src={thumbnailUrl} alt={citation.filename} className="w-full h-full object-cover" />
      ) : citation.kind === "video" ? <Film className="w-3.5 h-3.5" /> : citation.kind === "audio" ? <Volume2 className="w-3.5 h-3.5" /> : <ImageIcon className="w-3.5 h-3.5" />}
    </div>
  );
}

export function CitationChip({
  citation,
  index,
  active = false,
  thumbnailUrl,
  onSelect,
}: {
  citation: CitationItem;
  index?: number;
  active?: boolean;
  thumbnailUrl?: string | null;
  onSelect?: (c: CitationItem) => void;
}) {
  const cardCls = active ? "border-selection-accent bg-surface-container-lowest" : "border-outline-variant bg-surface-container-lowest hover:border-primary";
  const badgeCls = active ? "bg-selection-accent text-on-selection-accent" : "bg-surface-container-low text-on-surface";

  return (
    <button type="button" onClick={() => onSelect?.(citation)} className={`w-full flex items-center gap-2.5 p-2 rounded border text-left transition-colors duration-state-change ${cardCls}`}>
      <CitationThumb thumbnailUrl={thumbnailUrl} citation={citation} />
      <div className="min-w-0 flex-1">
        <div className="flex items-center gap-1.5 min-w-0">
          <span className={`inline-flex items-center justify-center min-w-[18px] h-[18px] px-1 rounded-sm font-mono text-[11px] font-medium shrink-0 ${badgeCls}`}>
            {index !== undefined ? index + 1 : citation.evidence_id}
          </span>
          <span className="font-label text-[12.5px] font-medium text-on-surface truncate">{citation.filename}</span>
        </div>
        <div className="font-mono text-[11px] text-on-surface-variant truncate mt-0.5">{citationMetaLabel(citation)}</div>
      </div>
      <ArrowUpRight className="w-4 h-4 text-on-surface-variant shrink-0" strokeWidth={1.75} />
    </button>
  );
}
