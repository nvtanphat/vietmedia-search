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

function formatDurationBadge(
  startMs?: number | null,
  endMs?: number | null,
  durationMs?: number | null,
): string | null {
  if (startMs !== null && startMs !== undefined && endMs !== null && endMs !== undefined) {
    return `${formatMs(startMs)} – ${formatMs(endMs)}`;
  }
  return durationMs ? formatMs(durationMs) : null;
}

function statusBadgeClass(status: string): string {
  if (status === "READY") return "bg-emerald-500/15 text-emerald-300";
  if (status.startsWith("FAILED")) return "bg-rose-500/15 text-rose-300";
  return "bg-amber-500/15 text-amber-300";
}

function CardThumbnail({ title, kind, thumbnailUrl, rankingScore, badge }: {
  title: string;
  kind: "image" | "video";
  thumbnailUrl?: string | null;
  rankingScore?: number;
  badge: string | null;
}) {
  return (
    <div className="relative aspect-video bg-ink-950 overflow-hidden">
      {thumbnailUrl ? (
        // eslint-disable-next-line @next/next/no-img-element
        <img src={thumbnailUrl} alt={title} className="w-full h-full object-cover group-hover:scale-[1.02] transition" />
      ) : (
        <div className="w-full h-full flex items-center justify-center text-ink-500">
          {kind === "video" ? <Film className="w-8 h-8" /> : <ImageIcon className="w-8 h-8" />}
        </div>
      )}
      <span className="absolute top-2 left-2 px-2 py-0.5 rounded bg-black/75 text-[11px] font-medium uppercase tracking-wide text-ink-100">{kind}</span>
      {typeof rankingScore === "number" && (
        <span className="absolute top-2 right-2 px-2 py-0.5 rounded bg-signal-500/90 text-[11px] font-semibold text-ink-950">
          score {rankingScore.toFixed(3)}
        </span>
      )}
      {badge && <span className="absolute bottom-2 right-2 px-2 py-0.5 rounded bg-black/80 text-[11px] text-ink-100">{badge}</span>}
    </div>
  );
}

export function MediaCard(p: MediaCardProps) {
  const badge = formatDurationBadge(p.startMs, p.endMs, p.durationMs);
  const borderCls = p.selected ? "border-signal-400 ring-1 ring-signal-400" : "border-ink-800 hover:border-ink-700";
  return (
    <button type="button" onClick={p.onClick} className={`text-left group rounded-xl overflow-hidden border transition bg-ink-900 ${borderCls}`}>
      <CardThumbnail title={p.title} kind={p.kind} thumbnailUrl={p.thumbnailUrl} rankingScore={p.rankingScore} badge={badge} />
      <div className="p-3 flex items-center justify-between gap-2">
        <span className="text-sm font-medium truncate text-ink-100">{p.title}</span>
        {p.status && (
          <span className={`shrink-0 text-[10px] px-2 py-0.5 rounded-full font-medium ${statusBadgeClass(p.status)}`}>
            {p.status}
          </span>
        )}
      </div>
    </button>
  );
}
