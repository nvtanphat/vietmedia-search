"use client";

import { useEffect, useRef, useState } from "react";
import { ArrowUp, Loader2, Trash2 } from "lucide-react";
import { CitationChip } from "@/components/CitationChip";
import { api, inferenceError } from "@/lib/api";
import { saveQaSession } from "@/lib/qa-history";
import { resolveQaDisplay } from "@/lib/qa-status";
import { evidenceKey, MAX_EVIDENCE, toEvidenceRef } from "@/lib/evidence";
import { useSession } from "@/lib/session-context";
import type { CitationItem, QAResponse, EvidenceRef } from "@/lib/types";

export interface QaTurn {
  id: string;
  question: string;
  loading?: boolean;
  error?: string | null;
  response?: QAResponse;
}

function PanelHeader({
  selectedCount,
  hasTurns,
  onClearSelection,
  onClearTurns,
}: {
  selectedCount: number;
  hasTurns: boolean;
  onClearSelection: () => void;
  onClearTurns: () => void;
}) {
  const countCls = selectedCount > 0
    ? "bg-selection-accent text-on-selection-accent"
    : "bg-surface-container-low text-on-surface-variant";
  return (
    <div className="flex items-center justify-between gap-2 border-b border-outline-variant pb-3">
      <div className="flex items-center gap-2 min-w-0">
        <h2 className="font-title text-[1.125rem] font-bold tracking-[-0.012em] text-on-background truncate">
          Hỏi đáp media
        </h2>
        <span className={`font-label text-[11px] font-medium px-2 py-0.5 rounded-sm shrink-0 ${countCls}`}>
          {selectedCount} đã chọn
        </span>
      </div>
      <div className="flex items-center gap-3 shrink-0">
        {selectedCount > 0 && (
          <button type="button" onClick={onClearSelection} className="font-label text-[12px] text-on-surface-variant hover:text-on-surface underline underline-offset-4">
            Bỏ chọn
          </button>
        )}
        {hasTurns && (
          <button type="button" onClick={onClearTurns} aria-label="Xóa chat" title="Xóa chat" className="text-on-surface-variant hover:text-error transition-colors duration-state-change">
            <Trash2 className="w-3.5 h-3.5" strokeWidth={1.75} />
          </button>
        )}
      </div>
    </div>
  );
}

function AnswerBody({ answer, citations, onSelectCitation }: { answer: string; citations: CitationItem[]; onSelectCitation: (c: CitationItem) => void }) {
  const isShort = answer.trim().length <= 28 && !answer.includes("\n");
  const parts = answer.split(/(\[(?:ev_)?\d+\])/g);
  const cls = isShort
    ? "font-title text-[1.75rem] leading-[2.125rem] tracking-[-0.015em] font-bold text-on-background tabular-nums"
    : "font-body text-[0.875rem] leading-[1.375rem] text-on-background whitespace-pre-wrap";

  return (
    <div className={cls}>
      {parts.map((part, idx) => {
        const match = /^\[((?:ev_)?\d+)\]$/.exec(part);
        const found = match ? citations.find((c) => c.evidence_id === match[1]) : undefined;
        if (!found) return <span key={idx}>{part}</span>;
        return (
          <button
            key={idx}
            type="button"
            onClick={() => onSelectCitation(found)}
            className="inline-flex items-center px-1.5 mx-0.5 rounded-sm bg-selection-accent text-on-selection-accent font-mono text-[11px] font-medium hover:opacity-80"
          >
            {part}
          </button>
        );
      })}
    </div>
  );
}

function TurnCitations({ citations, thumbMap, onSelectCitation }: { citations: CitationItem[]; thumbMap: Record<string, string | null>; onSelectCitation: (c: CitationItem) => void }) {
  if (citations.length === 0) return null;
  return (
    <div className="border-t border-outline-variant pt-3 space-y-2">
      <h3 className="font-label text-[12px] font-medium text-on-surface-variant">Nguồn tham chiếu</h3>
      <div className="space-y-1.5">
        {citations.map((c, idx) => (
          <CitationChip key={c.evidence_id} citation={c} index={idx} active={idx === 0} thumbnailUrl={thumbMap[evidenceKey(c)]} onSelect={onSelectCitation} />
        ))}
      </div>
    </div>
  );
}

function ResponseTiming({ response }: { response: QAResponse }) {
  const timing = response.latency_breakdown_ms;
  const seconds = (ms: number) => (ms / 1000).toLocaleString("vi-VN", { maximumFractionDigits: 2 }) + " s";
  return (
    <div className="font-mono text-[11px] text-on-surface-variant">
      Tổng {seconds(response.latency_ms)}
      {timing && <div>
        {(timing.model_load_ms ?? 0) > 0 && <>Nạp mô hình {seconds(timing.model_load_ms)} · </>}
        {(timing.rerank_ms ?? 0) > 0 && <>Xếp hạng {seconds(timing.rerank_ms)} · </>}
        Suy luận {seconds(timing.qa_inference_ms)}
      </div>}
    </div>
  );
}

function TurnResponseBlock({ response, thumbMap, onSelectCitation }: { response: QAResponse; thumbMap: Record<string, string | null>; onSelectCitation: (c: CitationItem) => void }) {
  const display = resolveQaDisplay(response);
  return (
    <div className="space-y-3">
      {display.badgeLabel && (
        <span className="inline-block font-mono text-[11px] px-2 py-0.5 rounded-sm border border-outline-variant bg-surface-container-low text-on-surface-variant">
          {display.badgeLabel}
        </span>
      )}
      {display.isAnswer ? (
        <AnswerBody answer={display.bodyText} citations={response.citations} onSelectCitation={onSelectCitation} />
      ) : (
        <p className="font-body text-[0.875rem] leading-[1.375rem] text-on-surface-variant">{display.bodyText}</p>
      )}
      {display.warningText && (
        <p role="note" className="rounded-sm border border-outline-variant bg-surface-container-low px-2.5 py-1.5 font-body text-[12px] text-on-surface-variant">
          {display.warningText}
        </p>
      )}
      <ResponseTiming response={response} />
      {display.isAnswer && <TurnCitations citations={response.citations} thumbMap={thumbMap} onSelectCitation={onSelectCitation} />}
    </div>
  );
}

function TurnView({ turn, thumbMap, onSelectCitation, onDelete }: { turn: QaTurn; thumbMap: Record<string, string | null>; onSelectCitation: (c: CitationItem) => void; onDelete: () => void }) {
  return (
    <section aria-live="polite" className="group space-y-3 pt-1">
      <div className="flex items-start justify-between gap-2">
        <p className="font-label text-[0.8125rem] font-medium text-on-surface-variant">{turn.question}</p>
        <button type="button" disabled={turn.loading} onClick={onDelete} aria-label="Xóa lượt hỏi đáp" className="text-outline opacity-0 group-hover:opacity-100 hover:text-error transition-opacity duration-state-change shrink-0">
          <Trash2 className="w-3.5 h-3.5" strokeWidth={1.75} />
        </button>
      </div>
      {turn.loading && <div className="flex items-center gap-2 font-body text-[13px] text-on-surface-variant"><Loader2 className="w-3.5 h-3.5 animate-spin text-primary" />Đang chờ AI xử lý…</div>}
      {turn.error && <div className="rounded border border-error/40 bg-surface-container-lowest px-3 py-2 font-body text-[12.5px] text-error">{turn.error}</div>}
      {turn.response && <TurnResponseBlock response={turn.response} thumbMap={thumbMap} onSelectCitation={onSelectCitation} />}
    </section>
  );
}

function persistCompletedTurn(userId: string, activeWs: string, wsName: string, turnId: string, q: string, resp: QAResponse) {
  if (!userId) return;
  saveQaSession({ id: resp.request_id || turnId, user_id: userId, workspace_id: activeWs, workspace_name: wsName, question: q, response: resp, created_at: new Date().toISOString() });
}

function buildAskPayload(
  activeWs: string,
  question: string,
  selectedMedia: EvidenceRef[],
) {
  const refs = selectedMedia.map(toEvidenceRef);
  return { workspace_id: activeWs, question, evidence_refs: refs.length > 0 ? refs : undefined, top_k: MAX_EVIDENCE };
}

function resolveWorkspaceName(workspaces: { id: string; name: string }[], activeWs: string): string {
  return workspaces.find((w) => w.id === activeWs)?.name ?? "Kho hiện tại";
}

async function runAskRequest(p: {
  activeWs: string; q: string; turnId: string; userId: string; wsName: string;
  selectedMedia: EvidenceRef[];
  isCurrent: () => boolean;
  signal: AbortSignal;
  setTurns: React.Dispatch<React.SetStateAction<QaTurn[]>>;
}) {
  try {
    const resp = await api.askQA(buildAskPayload(p.activeWs, p.q, p.selectedMedia), p.signal);
    if (!p.isCurrent()) return;
    p.setTurns((prev) => prev.map((t) => (t.id === p.turnId ? { ...t, loading: false, response: resp } : t)));
    persistCompletedTurn(p.userId, p.activeWs, p.wsName, p.turnId, p.q, resp);
  } catch (err) {
    if (!p.isCurrent() || (err instanceof DOMException && err.name === "AbortError")) return;
    const msg = inferenceError(err, "Truy vấn QA thất bại.");
    p.setTurns((prev) => prev.map((t) => (t.id === p.turnId ? { ...t, loading: false, error: msg } : t)));
  }
}

function useAiChat() {
  const { user, activeWs, workspaces, selectedMedia, clearSelectedMedia, openAuth } = useSession();
  const [question, setQuestion] = useState("");
  const [turns, setTurns] = useState<QaTurn[]>([]);
  const [busy, setBusy] = useState(false);
  const wsSeqRef = useRef(0);
  const abortRef = useRef<AbortController | null>(null);

  useEffect(() => {
    wsSeqRef.current += 1;
    abortRef.current?.abort();
    abortRef.current = null;
    setTurns([]);
    setBusy(false);
    return () => { abortRef.current?.abort(); };
  }, [activeWs]);

  const ask = async (e: React.FormEvent) => {
    e.preventDefault();
    const q = question.trim();
    if (!q || busy || selectedMedia.length > MAX_EVIDENCE || (!activeWs && (openAuth(), true))) return;
    const turnId = `${Date.now()}`, seq = wsSeqRef.current, ctrl = new AbortController();
    abortRef.current = ctrl;
    const isCurrent = () => wsSeqRef.current === seq;
    setQuestion(""); setBusy(true);
    setTurns((prev) => [...prev, { id: turnId, question: q, loading: true }]);
    await runAskRequest({ activeWs, q, turnId, userId: user?.id ?? "", wsName: resolveWorkspaceName(workspaces, activeWs), selectedMedia, isCurrent, signal: ctrl.signal, setTurns });
    if (isCurrent()) setBusy(false);
  };

  const cancel = () => {
    wsSeqRef.current += 1;
    abortRef.current?.abort();
    setBusy(false);
    setTurns((prev) => prev.filter((t) => !t.loading));
  };
  return { selectedMedia, clearSelectedMedia, question, setQuestion, turns, busy, ask, cancel, deleteTurn: (id: string) => setTurns((p) => p.filter((t) => t.id !== id)), clearTurns: () => { cancel(); setTurns([]); } };
}

function ChatComposer({ value, busy, blocked, cancel, onChange, onSubmit }: { blocked: boolean; cancel: () => void; value: string; busy: boolean; onChange: (v: string) => void; onSubmit: (e: React.FormEvent) => void }) {
  return (
    <form onSubmit={onSubmit} className="flex items-center gap-2 bg-surface-container-lowest border border-outline-variant rounded-lg p-1 pl-4 focus-within:border-primary transition-colors duration-state-change">
      <input value={value} onChange={(e) => onChange(e.target.value)} aria-label="Đặt câu hỏi về media" placeholder="Đặt câu hỏi về media..." className="flex-1 min-w-0 bg-transparent border-0 font-body text-[0.875rem] text-on-surface placeholder:text-on-surface-variant py-1.5" />
      <button type={busy ? "button" : "submit"} onClick={busy ? (e) => { e.preventDefault(); cancel(); } : undefined} disabled={!busy && (blocked || !value.trim())} aria-label={busy ? "Hủy chờ trả lời" : "Gửi câu hỏi"} className="inline-flex items-center justify-center w-9 h-9 bg-primary text-on-primary rounded hover:opacity-90 disabled:opacity-35 transition-opacity duration-state-change shrink-0">
        {busy ? <span className="text-xs">Hủy</span> : <ArrowUp className="w-[1.125rem] h-[1.125rem]" strokeWidth={2} />}
      </button>
    </form>
  );
}

function ChatTurnBody({ turns, selectedCount, thumbMap, onSelectCitation, onDeleteTurn }: { turns: QaTurn[]; selectedCount: number; thumbMap: Record<string, string | null>; onSelectCitation: (c: CitationItem) => void; onDeleteTurn: (id: string) => void }) {
  if (turns.length === 0) {
    return (
      <p className="font-body text-[13px] leading-relaxed text-on-surface-variant pt-2">
        {selectedCount > 0 ? "Đặt câu hỏi tiếng Việt để đối chiếu trên các media đã chọn." : "Chưa chọn media cụ thể — hệ thống sẽ tự truy xuất toàn kho khi bạn đặt câu hỏi."}
      </p>
    );
  }
  return (
    <>
      {turns.map((t, idx) => (
        <div key={t.id} className={idx > 0 ? "border-t border-outline-variant pt-5" : ""}>
          <TurnView turn={t} thumbMap={thumbMap} onSelectCitation={onSelectCitation} onDelete={() => onDeleteTurn(t.id)} />
        </div>
      ))}
    </>
  );
}

export function AiAssistantPanel({ thumbnailMap = {}, onSelectCitation, className = "" }: { thumbnailMap?: Record<string, string | null>; onSelectCitation: (c: CitationItem) => void; className?: string }) {
  const chat = useAiChat();
  const mergedThumbs: Record<string, string | null> = { ...thumbnailMap };
  chat.selectedMedia.forEach((m) => { if (m.thumbnail_url) mergedThumbs[evidenceKey(m)] = m.thumbnail_url; });
  return (
    <aside aria-label="Hỏi đáp media" className={`border-t lg:border-t-0 lg:border-l border-outline-variant bg-background px-6 py-4 flex flex-col justify-between gap-6 ${className}`}>
      <div className="flex-1 min-h-0 flex flex-col gap-4 overflow-hidden">
        <PanelHeader selectedCount={chat.selectedMedia.length} hasTurns={chat.turns.length > 0} onClearSelection={chat.clearSelectedMedia} onClearTurns={chat.clearTurns} />
        <div className="flex-1 overflow-y-auto space-y-6 pr-0.5">
          <ChatTurnBody turns={chat.turns} selectedCount={chat.selectedMedia.length} thumbMap={mergedThumbs} onSelectCitation={onSelectCitation} onDeleteTurn={chat.deleteTurn} />
        </div>
      </div>
      {chat.selectedMedia.length > MAX_EVIDENCE && <p role="alert" className="text-xs text-error">Hãy chọn tối đa {MAX_EVIDENCE} bằng chứng.</p>}
      <ChatComposer blocked={chat.selectedMedia.length > MAX_EVIDENCE} cancel={chat.cancel} value={chat.question} busy={chat.busy} onChange={chat.setQuestion} onSubmit={chat.ask} />
    </aside>
  );
}
