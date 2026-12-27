"use client";

import { useEffect, useRef } from "react";
import { Play } from "lucide-react";
import { formatMs } from "@/lib/hash";

interface VideoPlayerProps {
  src: string;
  startMs?: number | null;
  endMs?: number | null;
  durationMs?: number | null;
}

function MomentTimeline(p: { startMs: number; endMs?: number | null; durationMs: number; onSeek: (ms: number) => void }) {
  const leftPct = Math.max(0, Math.min(100, (p.startMs / p.durationMs) * 100));
  const segEnd = p.endMs !== null && p.endMs !== undefined ? p.endMs : p.startMs + 2000;
  const widthPct = Math.max(2, Math.min(100 - leftPct, ((segEnd - p.startMs) / p.durationMs) * 100));
  return (
    <button
      type="button"
      onClick={(e) => {
        const rect = e.currentTarget.getBoundingClientRect();
        const ratio = Math.max(0, Math.min(1, (e.clientX - rect.left) / Math.max(1, rect.width)));
        p.onSeek(ratio * p.durationMs);
      }}
      aria-label="Thanh thời gian khoảnh khắc video"
      className="relative w-full h-2.5 rounded-full bg-canvas-300 overflow-hidden cursor-pointer"
    >
      <span className="absolute top-0 bottom-0 rounded-full bg-selection-accent" style={{ left: `${leftPct}%`, width: `${widthPct}%` }} />
    </button>
  );
}

function TimestampBar(p: { startMs: number; endMs?: number | null; durationMs?: number | null; onReplay: () => void; onSeek: (ms: number) => void }) {
  return (
    <div className="px-3.5 py-2.5 bg-canvas-100 border-t border-canvas-300 text-xs text-ink-700 space-y-2">
      <div className="flex items-center justify-between gap-2">
        <span>
          Mốc bằng chứng:{" "}
          <strong className="text-brand-700">
            {formatMs(p.startMs)}{p.endMs !== null && p.endMs !== undefined ? ` – ${formatMs(p.endMs)}` : ""}
          </strong>
        </span>
        <button type="button" onClick={p.onReplay} className="inline-flex items-center gap-1 text-brand-700 font-semibold hover:underline">
          <Play className="w-3 h-3 fill-current" />Phát từ mốc
        </button>
      </div>
      {p.durationMs && p.durationMs > 0 ? (
        <MomentTimeline startMs={p.startMs} endMs={p.endMs} durationMs={p.durationMs} onSeek={p.onSeek} />
      ) : null}
    </div>
  );
}

export function VideoPlayer({ src, startMs, endMs, durationMs }: VideoPlayerProps) {
  const ref = useRef<HTMLVideoElement | null>(null);

  useEffect(() => {
    const el = ref.current;
    if (!el || startMs === null || startMs === undefined) return;
    const seek = () => { el.currentTime = startMs / 1000; };
    if (el.readyState >= 1) {
      seek();
      return;
    }
    el.addEventListener("loadedmetadata", seek, { once: true });
    return () => el.removeEventListener("loadedmetadata", seek);
  }, [src, startMs]);

  const seekMs = (ms: number) => {
    if (!ref.current) return;
    ref.current.currentTime = ms / 1000;
    ref.current.play().catch(() => undefined);
  };

  return (
    <div className="rounded-xl overflow-hidden bg-black border border-canvas-300">
      <video ref={ref} src={src} controls className="w-full max-h-[440px]" />
      {startMs !== null && startMs !== undefined && (
        <TimestampBar startMs={startMs} endMs={endMs} durationMs={durationMs} onReplay={() => seekMs(startMs)} onSeek={seekMs} />
      )}
    </div>
  );
}
