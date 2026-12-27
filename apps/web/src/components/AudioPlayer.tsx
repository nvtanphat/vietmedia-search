"use client";

import { useEffect, useRef } from "react";
import { Play, Volume2 } from "lucide-react";
import { formatMs } from "@/lib/hash";

interface AudioPlayerProps {
  src: string;
  startMs?: number | null;
  endMs?: number | null;
}

function AudioRangeBar({ startMs, endMs, onReplay }: { startMs: number; endMs?: number | null; onReplay: () => void }) {
  return (
    <div className="flex items-center justify-between text-xs text-ink-700">
      <span>
        Mốc bằng chứng:{" "}
        <strong className="text-brand-700">
          {formatMs(startMs)}{endMs !== null && endMs !== undefined ? ` – ${formatMs(endMs)}` : ""}
        </strong>
      </span>
      <button type="button" onClick={onReplay} className="inline-flex items-center gap-1 text-brand-700 font-semibold hover:underline">
        <Play className="w-3 h-3 fill-current" />Phát từ mốc
      </button>
    </div>
  );
}

export function AudioPlayer({ src, startMs, endMs }: AudioPlayerProps) {
  const ref = useRef<HTMLAudioElement | null>(null);
  const hasRange = startMs !== null && startMs !== undefined;

  useEffect(() => {
    const el = ref.current;
    if (!el || !hasRange) return;
    const seek = () => { el.currentTime = startMs! / 1000; };
    if (el.readyState >= 1) {
      seek();
      return;
    }
    el.addEventListener("loadedmetadata", seek, { once: true });
    return () => el.removeEventListener("loadedmetadata", seek);
  }, [src, startMs, hasRange]);

  const replay = () => {
    if (!ref.current || !hasRange) return;
    ref.current.currentTime = startMs! / 1000;
    ref.current.play().catch(() => undefined);
  };

  return (
    <div className="rounded-xl border border-canvas-300 bg-canvas-100 p-4 space-y-3">
      <div className="flex items-center gap-2 text-xs font-medium text-ink-700">
        <Volume2 className="w-4 h-4 text-brand-700" />
        <span>Phát âm thanh bằng chứng</span>
      </div>
      <audio ref={ref} src={src} controls className="w-full" />
      {hasRange && <AudioRangeBar startMs={startMs!} endMs={endMs} onReplay={replay} />}
    </div>
  );
}
