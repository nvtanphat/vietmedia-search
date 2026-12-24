"use client";

import { useEffect, useRef } from "react";
import { Play } from "lucide-react";
import { formatMs } from "@/lib/hash";

interface VideoPlayerProps {
  src: string;
  startMs?: number | null;
  endMs?: number | null;
}

function TimestampBar({ startMs, endMs, onReplay }: { startMs: number; endMs?: number | null; onReplay: () => void }) {
  return (
    <div className="px-3.5 py-2 bg-canvas-100 border-t border-canvas-300 text-xs text-ink-700 flex items-center justify-between gap-2">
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

export function VideoPlayer({ src, startMs, endMs }: VideoPlayerProps) {
  const ref = useRef<HTMLVideoElement | null>(null);

  useEffect(() => {
    const el = ref.current;
    if (!el || startMs === null || startMs === undefined) return;
    const seek = () => { el.currentTime = startMs / 1000; };
    if (el.readyState >= 1) seek();
    else el.addEventListener("loadedmetadata", seek, { once: true });
  }, [src, startMs]);

  const replayFromStart = () => {
    if (!ref.current || startMs === null || startMs === undefined) return;
    ref.current.currentTime = startMs / 1000;
    ref.current.play().catch(() => undefined);
  };

  return (
    <div className="rounded-xl overflow-hidden bg-black border border-canvas-300">
      <video ref={ref} src={src} controls className="w-full max-h-[440px]" />
      {startMs !== null && startMs !== undefined && <TimestampBar startMs={startMs} endMs={endMs} onReplay={replayFromStart} />}
    </div>
  );
}
