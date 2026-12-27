"use client";

import { useMediaInterval } from "@/lib/use-media-interval";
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
  const { ref, seekMs, error } = useMediaInterval<HTMLAudioElement>(src, startMs, endMs);

  return (
    <div className="rounded-xl border border-canvas-300 bg-canvas-100 p-4 space-y-3">
      <div className="flex items-center gap-2 text-xs font-medium text-ink-700">
        <Volume2 className="w-4 h-4 text-brand-700" />
        <span>Phát âm thanh bằng chứng</span>
      </div>
      <audio ref={ref} src={src} controls className="w-full" />
      {startMs != null && <AudioRangeBar startMs={startMs} endMs={endMs} onReplay={() => seekMs(startMs)} />}
      {error && <p role="alert" className="text-xs text-error">{error}</p>}
    </div>
  );
}
