"use client";

import { useEffect, useRef } from "react";
import { formatMs } from "@/lib/hash";

interface VideoPlayerProps {
  src: string;
  startMs?: number | null;
  endMs?: number | null;
}

export function VideoPlayer({ src, startMs, endMs }: VideoPlayerProps) {
  const ref = useRef<HTMLVideoElement | null>(null);

  useEffect(() => {
    if (ref.current && startMs !== null && startMs !== undefined) {
      ref.current.currentTime = startMs / 1000;
    }
  }, [src, startMs]);

  return (
    <div className="rounded-xl overflow-hidden bg-black border border-ink-800">
      <video ref={ref} src={src} controls className="w-full max-h-[420px]" />
      {startMs !== null && startMs !== undefined && endMs !== null && endMs !== undefined && (
        <div className="px-3 py-2 bg-ink-900 border-t border-ink-800 text-xs text-ink-300 flex items-center justify-between">
          <span>
            Phân đoạn gợi ý: <strong className="text-signal-400">{formatMs(startMs)} – {formatMs(endMs)}</strong>
          </span>
          <button
            type="button"
            onClick={() => {
              if (ref.current) {
                ref.current.currentTime = startMs / 1000;
                ref.current.play().catch(() => undefined);
              }
            }}
            className="text-signal-400 hover:underline"
          >
            Phát từ mốc
          </button>
        </div>
      )}
    </div>
  );
}
