"use client";

import { Film, Image as ImageIcon } from "lucide-react";
import { formatMs } from "@/lib/hash";

interface MediaCardProps {
  title: string;
  kind: "image" | "video";
  thumbnailUrl?: string | null;
  status?: string;
  durationMs?: number | null;
  startMs?: number | null;
  endMs?: number | null;
  rankingScore?: number;
  selected?: boolean;
  onClick?: () => void;
}

export function MediaCard({
  title,
  kind,
  thumbnailUrl,
  status,
  durationMs,
  startMs,
  endMs,
  rankingScore,
  selected,
  onClick,
}: MediaCardProps) {
  return (
    <button
      type="button"
      onClick={onClick}
      className={`text-left group rounded-xl overflow-hidden border transition bg-ink-900 ${
        selected ? "border-signal-400 ring-1 ring-signal-400" : "border-ink-800 hover:border-ink-700"
      }`}
    >
      <div className="relative aspect-video bg-ink-950 overflow-hidden">
        {thumbnailUrl ? (
          // eslint-disable-next-line @next/next/no-img-element
          <img
            src={thumbnailUrl}
            alt={title}
            className="w-full h-full object-cover group-hover:scale-[1.02] transition"
          />
        ) : (
          <div className="w-full h-full flex items-center justify-center text-ink-500">
            {kind === "video" ? <Film className="w-8 h-8" /> : <ImageIcon className="w-8 h-8" />}
          </div>
        )}
        <span className="absolute top-2 left-2 px-2 py-0.5 rounded bg-black/75 text-[11px] font-medium uppercase tracking-wide text-ink-100">
          {kind}
        </span>
        {typeof rankingScore === "number" && (
          <span className="absolute top-2 right-2 px-2 py-0.5 rounded bg-signal-500/90 text-[11px] font-semibold text-ink-950">
            score {rankingScore.toFixed(3)}
          </span>
        )}
        {(startMs !== null && startMs !== undefined && endMs !== null && endMs !== undefined) ? (
          <span className="absolute bottom-2 right-2 px-2 py-0.5 rounded bg-black/80 text-[11px] text-ink-100">
            {formatMs(startMs)} – {formatMs(endMs)}
          </span>
        ) : durationMs ? (
          <span className="absolute bottom-2 right-2 px-2 py-0.5 rounded bg-black/80 text-[11px] text-ink-100">
            {formatMs(durationMs)}
          </span>
        ) : null}
      </div>
      <div className="p-3 flex items-center justify-between gap-2">
        <span className="text-sm font-medium truncate text-ink-100">{title}</span>
        {status && (
          <span
            className={`shrink-0 text-[10px] px-2 py-0.5 rounded-full font-medium ${
              status === "READY"
                ? "bg-emerald-500/15 text-emerald-300"
                : status.startsWith("FAILED")
                  ? "bg-rose-500/15 text-rose-300"
                  : "bg-amber-500/15 text-amber-300"
            }`}
          >
            {status}
          </span>
        )}
      </div>
    </button>
  );
}
