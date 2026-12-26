"use client";

import { Film, Image as ImageIcon, Volume2 } from "lucide-react";
import type { CitationItem } from "@/lib/types";
import { formatMs } from "@/lib/hash";

function CitationThumb({ thumbnailUrl, citation }: { thumbnailUrl?: string | null; citation: CitationItem }) {
  return (
    <div className="w-12 h-8 rounded-lg bg-canvas-200 overflow-hidden shrink-0 flex items-center justify-center text-ink-500">
      {thumbnailUrl ? (
        // eslint-disable-next-line @next/next/no-img-element
        <img src={thumbnailUrl} alt={citation.filename} className="w-full h-full object-cover" />
      ) : citation.kind === "video" ? <Film className="w-4 h-4" /> : citation.kind === "audio" ? <Volume2 className="w-4 h-4" /> : <ImageIcon className="w-4 h-4" />}
    </div>
  );
}

export function CitationChip({
  citation,
  thumbnailUrl,
  onSelect,
}: {
  citation: CitationItem;
  thumbnailUrl?: string | null;
  onSelect?: (c: CitationItem) => void;
}) {
  const hasRange = citation.start_ms !== null && citation.start_ms !== undefined;
  const hasBbox = Array.isArray(citation.bbox) && citation.bbox.length === 4;
  return (
    <button type="button" onClick={() => onSelect?.(citation)} className="w-full flex items-center gap-2.5 p-2 rounded-xl border border-canvas-300 bg-white hover:border-brand-600 hover:bg-brand-50/40 text-left transition">
      <CitationThumb thumbnailUrl={thumbnailUrl} citation={citation} />
      <div className="min-w-0 flex-1">
        <div className="text-xs font-medium text-ink-950 truncate">
          <span className="font-semibold text-brand-700 mr-1">[{citation.evidence_id}]</span>
          {citation.filename}
        </div>
        {(hasRange || hasBbox) && (
          <div className="text-[11px] text-ink-500">
            {hasRange ? `${citation.kind === "audio" ? "Audio" : "Video"} ${formatMs(citation.start_ms!)}${citation.end_ms != null ? ` – ${formatMs(citation.end_ms)}` : ""}` : "Vùng bằng chứng"}
          </div>
        )}
      </div>
    </button>
  );
}
