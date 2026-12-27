"use client";

import { useCallback, useRef, useState } from "react";
import { api } from "@/lib/api";
import type { PreviewModalTarget } from "@/components/MediaPreviewModal";
import type { CitationItem, MediaKind } from "@/lib/types";

async function loadModalDetail(
  activeWs: string,
  assetId: string,
  reqId: number,
  reqIdRef: React.MutableRefObject<number>,
  setTarget: React.Dispatch<React.SetStateAction<PreviewModalTarget | null>>,
) {
  if (!activeWs) {
    if (reqIdRef.current === reqId) {
      setTarget((prev) => (prev ? { ...prev, loading: false, error: "Chưa chọn Workspace." } : null));
    }
    return;
  }
  try {
    const detail = await api.getAsset(activeWs, assetId);
    if (reqIdRef.current === reqId) {
      setTarget((prev) => (prev ? { ...prev, loading: false, detail } : null));
    }
  } catch (err) {
    if (reqIdRef.current === reqId) {
      const msg = err instanceof Error ? err.message : "Không tải được tài nguyên.";
      setTarget((prev) => (prev ? { ...prev, loading: false, error: msg } : null));
    }
  }
}

export function useMediaPreviewModal(activeWs: string) {
  const [target, setTarget] = useState<PreviewModalTarget | null>(null);
  const reqIdRef = useRef(0);

  const openAsset = useCallback((opts: {
    assetId: string;
    title: string;
    kind: MediaKind;
    startMs?: number | null;
    endMs?: number | null;
    bbox?: number[] | null;
    evidenceId?: string;
  }) => {
    const nextReq = reqIdRef.current + 1;
    reqIdRef.current = nextReq;
    setTarget({
      title: opts.title, kind: opts.kind, detail: null, loading: true,
      startMs: opts.startMs, endMs: opts.endMs, bbox: opts.bbox, evidenceId: opts.evidenceId,
    });
    void loadModalDetail(activeWs, opts.assetId, nextReq, reqIdRef, setTarget);
  }, [activeWs]);

  const openCitation = useCallback((c: CitationItem) => {
    openAsset({
      assetId: c.asset_id, title: c.filename, kind: c.kind,
      startMs: c.start_ms, endMs: c.end_ms, bbox: c.bbox, evidenceId: c.evidence_id,
    });
  }, [openAsset]);

  const close = useCallback(() => {
    reqIdRef.current += 1;
    setTarget(null);
  }, []);
  return { target, openAsset, openCitation, close };
}
