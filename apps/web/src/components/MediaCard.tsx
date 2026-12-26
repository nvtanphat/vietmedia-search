"use client";

import { Check, Film, Image as ImageIcon, Play, Trash2, Volume2 } from "lucide-react";
import { formatMs } from "@/lib/hash";
import type { MediaKind } from "@/lib/types";

interface MediaCardProps {
  title: string;
  kind: MediaKind;
  thumbnailUrl?: string | null;
  status?: string;
  durationMs?: number | null;
  startMs?: number | null;
  endMs?: number | null;
  snippet?: string | null;
  matchedModality?: string | null;
  selected?: boolean;
  onClick?: () => void;
  onToggleSelect?: () => void;
  onDelete?: () => void;
}

function formatDurationBadge(startMs?: number | null, endMs?: number | null, durationMs?: number | null): string | null {
  if (startMs !== null && startMs !== undefined && endMs !== null && endMs !== undefined) {
    return `${formatMs(startMs)} – ${formatMs(endMs)}`;
  }
  return durationMs ? formatMs(durationMs) : null;
}

function statusBadgeClass(status: string): string {
  if (status === "READY") return "bg-brand-100 text-brand-700";
  if (status.startsWith("FAILED")) return "bg-rose-100 text-rose-700";
  return "bg-amber-100 text-amber-800";
}

function SelectCheck({ selected, onToggle }: { selected?: boolean; onToggle?: () => void }) {
  if (!onToggle && !selected) return null;
  const btnCls = selected
    ? "bg-brand-600 border-brand-600 text-white opacity-100"
    : "bg-white/90 border-canvas-300 text-ink-700 opacity-0 group-hover:opacity-100";
  return (
    <button
      type="button"
      aria-label={selected ? "Bỏ chọn media" : "Chọn media để hỏi AI"}
      onClick={(e) => { e.stopPropagation(); onToggle?.(); }}
      className={`absolute top-2.5 right-2.5 w-6 h-6 rounded-full border flex items-center justify-center shadow-sm transition ${btnCls}`}
    >
      <Check className="w-3.5 h-3.5 stroke-[2.5]" />
    </button>
  );
}

function DeleteAction({ onDelete }: { onDelete?: () => void }) {
  if (!onDelete) return null;
  return (
    <button
      type="button"
      aria-label="Xóa media"
      onClick={(e) => { e.stopPropagation(); onDelete(); }}
      className="absolute top-2.5 left-2.5 w-6 h-6 rounded-full border border-rose-200 bg-white/95 text-rose-600 opacity-0 group-hover:opacity-100 flex items-center justify-center shadow-sm hover:bg-rose-50 transition"
    >
      <Trash2 className="w-3.5 h-3.5" />
    </button>
  );
}

function KindPlaceholder({ kind }: { kind: MediaKind }) {
  if (kind === "video") return <Film className="w-8 h-8" />;
  if (kind === "audio") return <Volume2 className="w-8 h-8" />;
  return <ImageIcon className="w-8 h-8" />;
}

function CardThumbnail(p: { title: string; kind: MediaKind; thumbnailUrl?: string | null; badge: string | null; selected?: boolean; onToggleSelect?: () => void; onDelete?: () => void }) {
  return (
    <div className="relative aspect-[4/3] bg-canvas-200 overflow-hidden">
      {p.thumbnailUrl ? (
        // eslint-disable-next-line @next/next/no-img-element
        <img src={p.thumbnailUrl} alt={p.title} className="w-full h-full object-cover group-hover:scale-[1.02] transition duration-300" />
      ) : (
        <div className="w-full h-full flex items-center justify-center text-ink-300">
          <KindPlaceholder kind={p.kind} />
        </div>
      )}
      <DeleteAction onDelete={p.onDelete} />
      <SelectCheck selected={p.selected} onToggle={p.onToggleSelect} />
      {p.badge && (
        <span className="absolute bottom-2 right-2 inline-flex items-center gap-1 px-2 py-0.5 rounded bg-black/75 text-[11px] font-medium text-white">
          <Play className="w-2.5 h-2.5 fill-current" />
          {p.badge}
        </span>
      )}
    </div>
  );
}

export function MediaCard(p: MediaCardProps) {
  const badge = formatDurationBadge(p.startMs, p.endMs, p.durationMs);
  const borderCls = p.selected ? "border-ink-900 ring-1 ring-ink-900" : "border-canvas-300 hover:border-ink-300";

  return (
    <div
      role="button"
      tabIndex={0}
      onClick={p.onClick}
      onKeyDown={(e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); p.onClick?.(); } }}
      className={`text-left group rounded-lg overflow-hidden border bg-white transition cursor-pointer ${borderCls}`}
    >
      <CardThumbnail title={p.title} kind={p.kind} thumbnailUrl={p.thumbnailUrl} badge={badge} selected={p.selected} onToggleSelect={p.onToggleSelect} onDelete={p.onDelete} />
      <div className="px-3.5 py-2.5 space-y-1">
        <div className="flex items-center justify-between gap-2">
          <span className="text-[13.5px] font-medium truncate text-ink-950">{p.title}</span>
          {p.status && (
            <span className={`shrink-0 text-[10px] px-2 py-0.5 rounded-full font-semibold ${statusBadgeClass(p.status)}`}>
              {p.status}
            </span>
          )}
        </div>
        {p.snippet && (
          <p className="text-[11px] text-ink-500 truncate">
            {p.matchedModality ? `[${p.matchedModality}] ` : ""}{p.snippet}
          </p>
        )}
      </div>
    </div>
  );
}
