"use client";

import { Check, Film, Image as ImageIcon, Play, Trash2, Volume2 } from "lucide-react";
import { formatMs } from "@/lib/hash";
import type { MediaKind } from "@/lib/types";

interface MediaCardProps {
  title: string;
  kind: MediaKind;
  subtitle?: string | null;
  thumbnailUrl?: string | null;
  status?: string;
  durationMs?: number | null;
  startMs?: number | null;
  endMs?: number | null;
  snippet?: string | null;
  matchedModality?: string | null;
  selected?: boolean;
  compact?: boolean;
  aspectClass?: string;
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

function KindIcon({ kind, className }: { kind: MediaKind; className: string }) {
  if (kind === "video") return <Film className={className} strokeWidth={1.75} />;
  if (kind === "audio") return <Volume2 className={className} strokeWidth={1.75} />;
  return <ImageIcon className={className} strokeWidth={1.75} />;
}

function CornerCheck({ selected, onToggle }: { selected?: boolean; onToggle?: () => void }) {
  if (!onToggle && !selected) return null;
  const cls = selected
    ? "bg-selection-accent text-on-selection-accent border-selection-accent opacity-100 rounded-bl"
    : "bg-surface-container-lowest/95 text-on-surface border-outline-variant opacity-0 group-hover:opacity-100 rounded-bl";
  return (
    <button
      type="button"
      aria-label={selected ? "Bỏ chọn media" : "Chọn media để hỏi đáp"}
      onClick={(e) => { e.stopPropagation(); onToggle?.(); }}
      className={`absolute top-0 right-0 w-7 h-7 border-l border-b flex items-center justify-center transition-opacity duration-state-change ${cls}`}
    >
      <Check className="w-3.5 h-3.5" strokeWidth={2.5} />
    </button>
  );
}

function CornerDelete({ onDelete }: { onDelete?: () => void }) {
  if (!onDelete) return null;
  return (
    <button
      type="button"
      aria-label="Xóa media"
      onClick={(e) => { e.stopPropagation(); onDelete(); }}
      className="absolute top-0 left-0 w-7 h-7 rounded-br border-r border-b border-outline-variant bg-surface-container-lowest/95 text-error opacity-0 group-hover:opacity-100 flex items-center justify-center hover:bg-surface-container-low transition-opacity duration-state-change"
    >
      <Trash2 className="w-3.5 h-3.5" strokeWidth={1.75} />
    </button>
  );
}

function StatusTag({ status }: { status?: string }) {
  if (!status || status === "READY") return null;
  const cls = status.startsWith("FAILED") ? "text-error" : "text-on-surface-variant";
  return <span className={`shrink-0 font-mono text-[11px] ${cls}`}>{status}</span>;
}

function CardFrame(p: { title: string; kind: MediaKind; thumbnailUrl?: string | null; badge: string | null; selected?: boolean; aspect: string; onToggleSelect?: () => void; onDelete?: () => void }) {
  const frameCls = p.selected ? "border-2 border-selection-accent" : "border border-outline-variant hover:border-primary";
  return (
    <div className={`relative ${p.aspect} w-full rounded-lg overflow-hidden bg-surface-container transition-colors duration-state-change ${frameCls}`}>
      {p.thumbnailUrl ? (
        // eslint-disable-next-line @next/next/no-img-element
        <img src={p.thumbnailUrl} alt={p.title} className="w-full h-full object-cover" />
      ) : (
        <div className="w-full h-full flex items-center justify-center text-outline">
          <KindIcon kind={p.kind} className="w-7 h-7" />
        </div>
      )}
      <CornerDelete onDelete={p.onDelete} />
      <CornerCheck selected={p.selected} onToggle={p.onToggleSelect} />
      {p.badge && (
        <span className="absolute bottom-2 right-2 inline-flex items-center gap-1 px-2 py-0.5 rounded-sm bg-primary text-on-primary font-mono text-[11px]">
          <Play className="w-2.5 h-2.5 fill-current" />{p.badge}
        </span>
      )}
    </div>
  );
}

function CardCaption({ title, kind, status, subtitle, snippet, matchedModality }: Pick<MediaCardProps, "title" | "kind" | "status" | "subtitle" | "snippet" | "matchedModality">) {
  const modLabel = matchedModality ? `[${matchedModality}]` : "";
  const sub = subtitle ?? (snippet ? `${modLabel ? `${modLabel} ` : ""}${snippet}` : modLabel || null);
  return (
    <div className="space-y-0.5 min-w-0 px-0.5">
      <div className="flex items-center justify-between gap-2 min-w-0">
        <span className="inline-flex items-center gap-1.5 min-w-0">
          <KindIcon kind={kind} className="w-3.5 h-3.5 text-on-surface-variant shrink-0" />
          <span className="font-mono text-[12px] text-on-surface truncate">{title}</span>
        </span>
        <StatusTag status={status} />
      </div>
      {sub && <p className="font-body text-[12px] text-on-surface-variant truncate pl-5">{sub}</p>}
    </div>
  );
}

export function MediaCard(p: MediaCardProps) {
  const badge = formatDurationBadge(p.startMs, p.endMs, p.durationMs);
  const aspect = p.aspectClass ?? (p.compact ? "aspect-[16/10]" : "aspect-[4/3]");
  return (
    <div
      role="button" tabIndex={0} onClick={p.onClick}
      onKeyDown={(e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); p.onClick?.(); } }}
      className="group text-left flex flex-col gap-2 cursor-pointer focus-visible:outline focus-visible:outline-2 focus-visible:outline-primary rounded-lg"
    >
      <CardFrame title={p.title} kind={p.kind} thumbnailUrl={p.thumbnailUrl} badge={badge} selected={p.selected} aspect={aspect} onToggleSelect={p.onToggleSelect} onDelete={p.onDelete} />
      {!p.compact && <CardCaption title={p.title} kind={p.kind} status={p.status} subtitle={p.subtitle} snippet={p.snippet} matchedModality={p.matchedModality} />}
    </div>
  );
}
