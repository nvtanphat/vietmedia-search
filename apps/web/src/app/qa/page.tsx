"use client";

import { ChevronRight, Home } from "lucide-react";
import { AiAssistantPanel } from "@/components/AiAssistantPanel";
import { MediaPreviewModal } from "@/components/MediaPreviewModal";
import { useSession } from "@/lib/session-context";
import { useMediaPreviewModal } from "@/lib/use-citation-preview";

export default function QAPage() {
  const { activeWs } = useSession();
  const preview = useMediaPreviewModal(activeWs);

  return (
    <div className="w-full max-w-[1360px] px-6 md:px-8 py-6 space-y-5 flex-1 flex flex-col">
      <header>
        <div className="flex items-center gap-1.5 text-xs text-ink-500 mb-3">
          <Home className="w-3.5 h-3.5" /><ChevronRight className="w-3.5 h-3.5" /><span className="font-medium text-ink-700">Hỏi đáp AI</span>
        </div>
        <h1 className="text-2xl font-bold tracking-tight text-ink-950">Hỏi AI về media có trích dẫn</h1>
        <p className="text-sm text-ink-500 mt-1">Nhấn vào nguồn tham chiếu để mở đúng ảnh hoặc mốc thời gian video tương ứng.</p>
      </header>
      <div className="flex-1 min-h-[540px] rounded-xl overflow-hidden border border-canvas-300 shadow-sm flex">
        <AiAssistantPanel className="w-full border-l-0" onSelectCitation={preview.openCitation} />
      </div>
      <MediaPreviewModal target={preview.target} onClose={preview.close} />
    </div>
  );
}
