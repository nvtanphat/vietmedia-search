import { useEffect, useRef, useState } from "react";

export function useMediaInterval<T extends HTMLMediaElement>(src: string, startMs?: number | null, endMs?: number | null) {
  const ref = useRef<T>(null);
  const [error, setError] = useState("");
  useEffect(() => {
    const el = ref.current;
    setError("");
    if (!el || startMs == null) return;
    const seek = () => { el.currentTime = startMs / 1000; };
    const stop = () => {
      if (endMs != null && !el.paused && el.currentTime >= endMs / 1000) {
        el.pause();
        el.currentTime = endMs / 1000;
      }
    };
    if (el.readyState >= 1) seek();
    else el.addEventListener("loadedmetadata", seek, { once: true });
    el.addEventListener("timeupdate", stop);
    return () => {
      el.removeEventListener("loadedmetadata", seek);
      el.removeEventListener("timeupdate", stop);
    };
  }, [src, startMs, endMs]);

  const seekMs = (ms: number) => {
    const el = ref.current;
    if (!el) return;
    setError("");
    el.currentTime = ms / 1000;
    void el.play().catch((err: DOMException) => {
      if (err.name !== "AbortError") setError("Không thể phát media tại mốc đã chọn.");
    });
  };
  return { ref, seekMs, error };
}
