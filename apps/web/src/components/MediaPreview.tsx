"use client";

import { VideoPlayer } from "@/components/VideoPlayer";

interface MediaPreviewProps {
  src?: string | null;
  kind: "image" | "video";
  alt: string;
  startMs?: number | null;
  endMs?: number | null;
  maxHeightClass?: string;
}

export function MediaPreview({
  src,
  kind,
  alt,
  startMs,
  endMs,
  maxHeightClass = "max-h-[420px]",
}: MediaPreviewProps) {
  if (!src) return null;
  if (kind === "video") {
    return <VideoPlayer src={src} startMs={startMs} endMs={endMs} />;
  }
  return (
    // eslint-disable-next-line @next/next/no-img-element
    <img src={src} alt={alt} className={`${maxHeightClass} rounded-lg border border-ink-800 object-contain mx-auto`} />
  );
}
