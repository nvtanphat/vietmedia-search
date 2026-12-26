"use client";

import { Loader2, X } from "lucide-react";
import { MediaPreview } from "@/components/MediaPreview";
import { formatMs } from "@/lib/hash";
import type { AssetDetail, MediaKind } from "@/lib/types";

export interface PreviewModalTarget {
  title: string;
  kind: MediaKind;
  detail: AssetDetail | null;
  loading?: boolean;
  error?: string | null;
  startMs?: number | null;
  endMs?: number | null;
  bbox?: number[] | null;
  evidenceId?: string;
}

function ModalBody({ target }: { target: PreviewModalTarget }) {
  if (target.loading) {
    return (
      <div className="py-16 flex items-center justify-center gap-2 text-sm text-ink-500">
        <Loader2 className="w-4 h-4 animate-spin text-brand-600" />
        Đang tải media từ object store…
      </div>
    );
  }
  if (target.error) {
    return <div className="rounded-xl border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-700">{target.error}</div>;
  }
  return (
    <MediaPreview
      src={target.detail?.preview_url ?? null}
      kind={target.kind}
      alt={target.title}
      startMs={target.startMs}
      endMs={target.endMs}
      durationMs={target.detail?.duration_ms ?? null}
      bbox={target.bbox}
    />
  );
}

export function MediaPreviewModal({ target, onClose }: { target: PreviewModalTarget | null; onClose: () => void }) {
  if (!target) return null;
  const hasTs = target.startMs !== null && target.startMs !== undefined;

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/45 backdrop-blur-[1px] p-4" onClick={onClose}>
      <div className="w-full max-w-3xl rounded-2xl border border-canvas-300 bg-white p-5 space-y-4 shadow-xl" onClick={(e) => e.stopPropagation()}>
        <div className="flex items-start justify-between gap-3">
          <div className="min-w-0">
            <h3 className="text-base font-bold text-ink-950 truncate">
              {target.evidenceId && <span className="text-brand-700 mr-1.5">[{target.evidenceId}]</span>}
              {target.title}
            </h3>
            {hasTs && (
              <p className="text-xs text-ink-500 mt-0.5">
                Phân đoạn: {formatMs(target.startMs!)}{target.endMs != null ? ` – ${formatMs(target.endMs)}` : ""}
              </p>
            )}
          </div>
          <button type="button" onClick={onClose} aria-label="Đóng xem trước" className="p-1.5 rounded-lg text-ink-500 hover:bg-canvas-100">
            <X className="w-4 h-4" />
          </button>
        </div>
        <ModalBody target={target} />
      </div>
    </div>
  );
}
