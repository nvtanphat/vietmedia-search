"use client";

import { VideoPlayer } from "@/components/VideoPlayer";
import type { MediaKind } from "@/lib/types";

interface MediaPreviewProps {
  src: string | null;
  kind: MediaKind;
  alt: string;
  startMs?: number | null;
  endMs?: number | null;
  maxHeightClass?: string;
}

export function MediaPreview({ src, kind, alt, startMs, endMs, maxHeightClass = "max-h-[440px]" }: MediaPreviewProps) {
  if (!src) {
    return (
      <div className="rounded-xl border border-canvas-300 bg-canvas-100 p-8 text-center text-xs text-ink-500">
        Không có URL xem trước khả dụng cho tài nguyên này.
      </div>
    );
  }
  if (kind === "video") return <VideoPlayer src={src} startMs={startMs} endMs={endMs} />;
  // eslint-disable-next-line @next/next/no-img-element
  return <img src={src} alt={alt} className={`w-full ${maxHeightClass} object-contain rounded-xl bg-canvas-100 border border-canvas-300`} />;
}
