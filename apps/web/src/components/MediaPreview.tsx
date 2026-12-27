"use client";

import { AudioPlayer } from "@/components/AudioPlayer";
import { VideoPlayer } from "@/components/VideoPlayer";
import type { MediaKind } from "@/lib/types";

interface MediaPreviewProps {
  src: string | null;
  kind: MediaKind;
  alt: string;
  startMs?: number | null;
  endMs?: number | null;
  durationMs?: number | null;
  bbox?: number[] | null;
  maxHeightClass?: string;
}

function ImageWithBbox({ src, alt, bbox, maxHeightClass }: { src: string; alt: string; bbox?: number[] | null; maxHeightClass: string }) {
  const valid = Array.isArray(bbox) && bbox.length === 4 && bbox[2] > bbox[0] && bbox[3] > bbox[1];
  return (
    <div className="relative flex justify-center rounded-lg overflow-hidden bg-surface-container border border-outline-variant">
      <div className="relative w-fit max-w-full">
        {/* eslint-disable-next-line @next/next/no-img-element */}
        <img src={src} alt={alt} className={`w-auto h-auto max-w-full ${maxHeightClass} block`} />
        {valid && (
          <div
            aria-label="Vùng bằng chứng"
            className="absolute border-2 border-selection-accent bg-selection-accent/20 pointer-events-none"
            style={{
              left: `${bbox[0] * 100}%`,
              top: `${bbox[1] * 100}%`,
              width: `${(bbox[2] - bbox[0]) * 100}%`,
              height: `${(bbox[3] - bbox[1]) * 100}%`,
            }}
          />
        )}
      </div>
    </div>
  );
}

export function MediaPreview({ src, kind, alt, startMs, endMs, durationMs, bbox, maxHeightClass = "max-h-[440px]" }: MediaPreviewProps) {
  if (!src) {
    return (
      <div className="rounded-xl border border-canvas-300 bg-canvas-100 p-8 text-center text-xs text-ink-500">
        Không có URL xem trước khả dụng cho tài nguyên này.
      </div>
    );
  }
  if (kind === "video") return <VideoPlayer src={src} startMs={startMs} endMs={endMs} durationMs={durationMs} />;
  if (kind === "audio") return <AudioPlayer src={src} startMs={startMs} endMs={endMs} />;
  return <ImageWithBbox src={src} alt={alt} bbox={bbox} maxHeightClass={maxHeightClass} />;
}
