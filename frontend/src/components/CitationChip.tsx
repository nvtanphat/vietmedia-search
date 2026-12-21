"use client";

import type { CitationItem } from "@/lib/types";
import { formatMs } from "@/lib/hash";

export function CitationChip({ citation, onSelect }: { citation: CitationItem; onSelect?: (c: CitationItem) => void }) {
  return (
    <button
      type="button"
      onClick={() => onSelect?.(citation)}
      className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md border border-ink-700 bg-ink-800 hover:border-signal-400 text-xs text-ink-100 transition"
    >
      <span className="font-mono text-signal-400">[{citation.evidence_id}]</span>
      <span className="max-w-[180px] truncate">{citation.filename}</span>
      {citation.start_ms !== null && citation.end_ms !== null && (
        <span className="text-ink-300">
          {formatMs(citation.start_ms)}–{formatMs(citation.end_ms)}
        </span>
      )}
    </button>
  );
}
