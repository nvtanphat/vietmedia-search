"use client";

import { useState } from "react";
import { Film, Image as ImageIcon, Loader2, MessageSquareText, Send, Sparkles, UserRound, X } from "lucide-react";
import { CitationChip } from "@/components/CitationChip";
import { api } from "@/lib/api";
import { useSession, type SelectedMediaItem } from "@/lib/session-context";
import type { CitationItem, QAResponse } from "@/lib/types";

export interface QaTurn {
  id: string;
  question: string;
  loading?: boolean;
  error?: string | null;
  response?: QAResponse;
}

function SelectedMediaList({ items, onRemove }: { items: SelectedMediaItem[]; onRemove: (id: string) => void }) {
  return (
    <div className="space-y-2">
      <div className="text-xs font-semibold text-ink-900">Media đã chọn ({items.length})</div>
      {items.length === 0 ? (
        <div className="rounded-xl border border-dashed border-canvas-300 bg-white/70 px-3 py-2.5 text-xs text-ink-500">
          Chưa chọn media cụ thể — AI sẽ tự truy xuất toàn kho khi bạn đặt câu hỏi.
        </div>
      ) : (
        <div className="space-y-1.5 max-h-36 overflow-y-auto pr-1">
          {items.map((m) => (
            <div key={m.asset_id} className="flex items-center gap-2.5 rounded-xl bg-white border border-canvas-300 p-1.5">
              <div className="w-12 h-8 rounded-lg bg-canvas-200 overflow-hidden shrink-0 flex items-center justify-center text-ink-500">
                {m.thumbnail_url ? (
                  // eslint-disable-next-line @next/next/no-img-element
                  <img src={m.thumbnail_url} alt={m.filename} className="w-full h-full object-cover" />
                ) : m.kind === "video" ? <Film className="w-3.5 h-3.5" /> : <ImageIcon className="w-3.5 h-3.5" />}
              </div>
              <span className="text-xs font-medium text-ink-900 truncate flex-1">{m.filename}</span>
              <button type="button" onClick={() => onRemove(m.asset_id)} aria-label="Bỏ chọn" className="p-1 rounded-md text-ink-500 hover:bg-canvas-100">
                <X className="w-3.5 h-3.5" />
              </button>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

function AnswerText({ answer, citations, onSelectCitation }: { answer: string; citations: CitationItem[]; onSelectCitation: (c: CitationItem) => void }) {
  const parts = answer.split(/(\[\d+\])/g);
  return (
    <div className="text-[13.5px] leading-relaxed text-ink-900 whitespace-pre-wrap">
      {parts.map((part, idx) => {
        const match = /^\[(\d+)\]$/.exec(part);
        const found = match ? citations.find((c) => c.evidence_id === match[1]) : undefined;
        if (!found) return <span key={idx}>{part}</span>;
        return (
          <button key={idx} type="button" onClick={() => onSelectCitation(found)} className="inline-flex items-center px-1.5 py-0.2 mx-0.5 rounded bg-brand-100 text-brand-700 font-semibold text-xs hover:bg-brand-600 hover:text-white transition">
            {part}
          </button>
        );
      })}
    </div>
  );
}

function AssistantBubble({ turn, thumbMap, onSelectCitation }: { turn: QaTurn; thumbMap: Record<string, string | null>; onSelectCitation: (c: CitationItem) => void }) {
  return (
    <div className="flex items-start gap-2.5">
      <span className="w-7 h-7 rounded-full bg-brand-600 text-white flex items-center justify-center shrink-0 mt-0.5">
        <Sparkles className="w-3.5 h-3.5" />
      </span>
      <div className="flex-1 min-w-0 rounded-2xl border border-canvas-300 bg-white p-3.5 shadow-sm space-y-3">
        {turn.loading && (
          <div className="flex items-center gap-2 text-xs text-ink-500">
            <Loader2 className="w-3.5 h-3.5 animate-spin text-brand-600" />
            Đang suy luận từ bằng chứng…
          </div>
        )}
        {turn.error && <div className="rounded-xl bg-rose-50 border border-rose-200 px-3 py-2 text-xs text-rose-700">{turn.error}</div>}
        {turn.response && (
          <>
            {turn.response.status !== "answered" && (
              <span className="inline-block text-[11px] font-semibold px-2 py-0.5 rounded-full bg-amber-100 text-amber-800">
                {turn.response.status} · {turn.response.qa_mode}
              </span>
            )}
            <AnswerText answer={turn.response.answer_vi} citations={turn.response.citations} onSelectCitation={onSelectCitation} />
            {turn.response.citations.length > 0 && (
              <div className="rounded-xl bg-canvas-50 border border-canvas-300 p-2.5 space-y-2">
                <div className="text-xs font-semibold text-ink-900">Nguồn tham chiếu</div>
                <div className="space-y-1.5">
                  {turn.response.citations.map((c) => (
                    <CitationChip key={c.evidence_id} citation={c} thumbnailUrl={thumbMap[c.asset_id]} onSelect={onSelectCitation} />
                  ))}
                </div>
              </div>
            )}
          </>
        )}
      </div>
    </div>
  );
}

function TurnList({ turns, thumbMap, onSelectCitation }: { turns: QaTurn[]; thumbMap: Record<string, string | null>; onSelectCitation: (c: CitationItem) => void }) {
  if (turns.length === 0) {
    return (
      <div className="py-10 text-center text-xs text-ink-500 space-y-1">
        <p className="font-medium text-ink-700">Sẵn sàng trả lời từ bằng chứng thực tế</p>
        <p>Đặt câu hỏi tiếng Việt về ảnh, infographic hoặc video trong kho.</p>
      </div>
    );
  }
  return (
    <div className="space-y-4">
      {turns.map((t) => (
        <div key={t.id} className="space-y-3">
          <div className="flex items-start gap-2.5">
            <span className="w-7 h-7 rounded-full border border-canvas-300 bg-white text-ink-500 flex items-center justify-center shrink-0 mt-0.5">
              <UserRound className="w-3.5 h-3.5" />
            </span>
            <div className="rounded-2xl bg-brand-50 border border-brand-100 px-3.5 py-2.5 text-[13.5px] text-ink-950 flex-1">{t.question}</div>
          </div>
          <AssistantBubble turn={t} thumbMap={thumbMap} onSelectCitation={onSelectCitation} />
        </div>
      ))}
    </div>
  );
}

function useAiChat() {
  const { activeWs, selectedMedia, removeSelectedMedia, openAuth } = useSession();
  const [question, setQuestion] = useState("");
  const [turns, setTurns] = useState<QaTurn[]>([]);
  const [busy, setBusy] = useState(false);

  const ask = async (e: React.FormEvent) => {
    e.preventDefault();
    const q = question.trim();
    if (!q || busy) return;
    if (!activeWs) { openAuth(); return; }
    const turnId = `${Date.now()}`;
    setQuestion("");
    setBusy(true);
    setTurns((prev) => [...prev, { id: turnId, question: q, loading: true }]);
    try {
      const ids = selectedMedia.map((m) => m.asset_id);
      const resp = await api.askQA({ workspace_id: activeWs, question: q, asset_ids: ids.length > 0 ? ids : undefined, top_k: 4 });
      setTurns((prev) => prev.map((t) => (t.id === turnId ? { ...t, loading: false, response: resp } : t)));
    } catch (err) {
      const msg = err instanceof Error ? err.message : "Truy vấn QA thất bại.";
      setTurns((prev) => prev.map((t) => (t.id === turnId ? { ...t, loading: false, error: msg } : t)));
    } finally { setBusy(false); }
  };

  return { selectedMedia, removeSelectedMedia, question, setQuestion, turns, busy, ask };
}

export function AiAssistantPanel({
  thumbnailMap = {},
  onSelectCitation,
  className = "",
}: {
  thumbnailMap?: Record<string, string | null>;
  onSelectCitation: (c: CitationItem) => void;
  className?: string;
}) {
  const chat = useAiChat();
  const mergedThumbs: Record<string, string | null> = { ...thumbnailMap };
  chat.selectedMedia.forEach((m) => { if (m.thumbnail_url) mergedThumbs[m.asset_id] = m.thumbnail_url; });

  return (
    <aside className={`flex flex-col bg-canvas-100 border-l border-canvas-300 ${className}`}>
      <div className="px-5 py-4 border-b border-canvas-300 flex items-center gap-2.5">
        <MessageSquareText className="w-5 h-5 text-ink-900" />
        <h2 className="text-[17px] font-bold text-ink-950">Hỏi AI về media</h2>
      </div>
      <div className="flex-1 overflow-y-auto p-4 space-y-4">
        <SelectedMediaList items={chat.selectedMedia} onRemove={chat.removeSelectedMedia} />
        <TurnList turns={chat.turns} thumbMap={mergedThumbs} onSelectCitation={onSelectCitation} />
      </div>
      <form onSubmit={chat.ask} className="p-4 border-t border-canvas-300 bg-canvas-100">
        <div className="flex items-center gap-2 rounded-xl border border-canvas-300 bg-white px-3 py-1.5 shadow-sm focus-within:border-brand-600">
          <input value={chat.question} onChange={(e) => chat.setQuestion(e.target.value)} placeholder="Đặt câu hỏi về media đã chọn…" className="flex-1 text-sm text-ink-950 bg-transparent py-1.5 focus:outline-none" />
          <button type="submit" disabled={chat.busy || !chat.question.trim()} aria-label="Gửi câu hỏi" className="w-8 h-8 rounded-lg bg-brand-600 text-white flex items-center justify-center hover:bg-brand-700 disabled:opacity-40 transition shrink-0">
            <Send className="w-4 h-4" />
          </button>
        </div>
      </form>
    </aside>
  );
}
