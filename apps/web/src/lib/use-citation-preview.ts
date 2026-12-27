"use client";

import { useCallback, useRef, useState } from "react";
import { matchesSource } from "./evidence";
import { api } from "@/lib/api";
import type { PreviewModalTarget } from "@/components/MediaPreviewModal";
import type { CitationItem, MediaEvidence } from "@/lib/types";

async function loadModalDetail(
  activeWs: string,
  source: MediaEvidence | CitationItem,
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
    const detail = await api.getAsset(activeWs, source.asset_id);
    if (!matchesSource(detail, source)) {
      throw new Error("Nguồn đã thay đổi. Hãy tìm lại bằng chứng trong kho hiện tại.");
    }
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

  const openAsset = useCallback((item: MediaEvidence | CitationItem) => {
    const nextReq = ++reqIdRef.current;
    setTarget({
      title: item.filename, kind: item.kind, detail: null, loading: true,
      startMs: item.start_ms, endMs: item.end_ms, bbox: item.bbox,
      evidenceId: "evidence_id" in item ? item.evidence_id : undefined,
    });
    void loadModalDetail(activeWs, item, nextReq, reqIdRef, setTarget);
  }, [activeWs]);

  const close = useCallback(() => {
    reqIdRef.current += 1;
    setTarget(null);
  }, []);
  return { target, openAsset, openCitation: openAsset, close };
}
