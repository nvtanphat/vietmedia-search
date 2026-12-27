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
      <div className="py-16 flex items-center justify-center gap-2 font-body text-[14px] text-on-surface-variant">
        <Loader2 className="w-4 h-4 animate-spin text-primary" />
        Đang tải media từ kho lưu trữ…
      </div>
    );
  }
  if (target.error) {
    return (
      <div className="rounded border border-error/40 bg-surface-container px-4 py-3 font-body text-[13px] text-error">
        {target.error}
      </div>
    );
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
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-sidebar/60 p-4" onClick={onClose}>
      <div role="dialog" aria-modal="true" aria-label={target.title} className="w-full max-w-3xl max-h-[95vh] overflow-y-auto rounded-lg border border-outline-variant bg-background p-6 space-y-4" onClick={(e) => e.stopPropagation()}>
        <div className="flex items-start justify-between gap-3 border-b border-outline-variant pb-3">
          <div className="min-w-0">
            <h3 className="font-headline text-[20px] font-bold text-on-background truncate">
              {target.evidenceId && (
                <span className="inline-flex items-center px-1.5 mr-2 rounded-sm bg-selection-accent text-on-selection-accent font-mono text-[12px] align-middle">
                  {target.evidenceId}
                </span>
              )}
              {target.title}
            </h3>
            {hasTs && (
              <p className="font-mono text-[12px] text-on-surface-variant mt-1">
                Phân đoạn: {formatMs(target.startMs!)}{target.endMs != null ? ` – ${formatMs(target.endMs)}` : ""}
              </p>
            )}
          </div>
          <button type="button" onClick={onClose} aria-label="Đóng xem trước" className="p-1.5 rounded text-on-surface-variant hover:bg-surface-container-low">
            <X className="w-4 h-4" />
          </button>
        </div>
        <ModalBody target={target} />
      </div>
    </div>
  );
}
