"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";
import { useEffect, useState } from "react";
import { ArrowRight, Trash2 } from "lucide-react";
import { BrandHeader } from "@/components/BrandHeader";
import { MediaPreviewModal } from "@/components/MediaPreviewModal";
import { clearQaHistory, formatShortDateVi, loadQaHistory, removeQaSession, type SavedQaSession } from "@/lib/qa-history";
import { resolveQaDisplay, type QaDisplayState } from "@/lib/qa-status";
import { useSession } from "@/lib/session-context";
import { useMediaPreviewModal } from "@/lib/use-citation-preview";
import type { CitationItem } from "@/lib/types";

function SessionCitations({ citations, onOpen }: { citations: CitationItem[]; onOpen: (c: CitationItem) => void }) {
  return (
    <section className="border-t border-outline-variant pt-5 space-y-2">
      <h3 className="font-headline text-[16px] font-semibold text-on-background">Nguồn tham chiếu</h3>
      {citations.length === 0 ? (
        <p className="font-body text-[13px] text-on-surface-variant">Không có nguồn trích dẫn kèm theo.</p>
      ) : (
        <ul className="divide-y divide-outline-variant">
          {citations.map((c, idx) => (
            <li key={c.evidence_id}>
              <button type="button" onClick={() => onOpen(c)} className="w-full py-2.5 flex items-center justify-between gap-3 text-left hover:opacity-75 transition-opacity duration-state-change">
                <span className="flex items-center gap-2 min-w-0">
                  <span className="font-mono text-[12px] text-on-surface-variant shrink-0">[{idx + 1}]</span>
                  <span className="font-body text-[14px] text-on-surface truncate">{c.filename}</span>
                </span>
                <ArrowRight className="w-4 h-4 text-on-surface-variant shrink-0" strokeWidth={1.75} />
              </button>
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}

function SessionActions({ onContinue, onDelete }: { onContinue: () => void; onDelete: () => void }) {
  return (
    <div className="space-y-2">
      <button type="button" onClick={onContinue} className="w-full inline-flex items-center justify-center gap-2 bg-primary text-on-primary rounded px-6 py-2.5 font-label text-[13px] font-medium hover:opacity-90 transition-opacity duration-state-change">
        Tiếp tục phiên này<ArrowRight className="w-4 h-4" strokeWidth={1.75} />
      </button>
      <button type="button" onClick={onDelete} className="w-full inline-flex items-center justify-center gap-1.5 py-1.5 font-label text-[12px] text-on-surface-variant hover:text-error">
        <Trash2 className="w-3.5 h-3.5" strokeWidth={1.75} />Xóa phiên này
      </button>
    </div>
  );
}

function answerClass(display: QaDisplayState): string {
  if (!display.isAnswer) return "font-body text-[0.9375rem] leading-[1.5rem] text-on-surface-variant";
  const isShort = display.bodyText.trim().length <= 28 && !display.bodyText.includes("\n");
  return isShort
    ? "font-headline text-[2.5rem] leading-[2.875rem] font-bold text-on-background tabular-nums break-words"
    : "font-body text-[0.9375rem] leading-[1.5rem] text-on-background whitespace-pre-wrap";
}

function SessionDetailBody({ session, display, onOpenCitation }: { session: SavedQaSession; display: QaDisplayState; onOpenCitation: (c: CitationItem) => void }) {
  const citations = display.isAnswer ? session.response.citations : [];
  return (
    <>
      <section className="space-y-3">
        <p className="font-body text-[14px] text-on-surface">{session.question}</p>
        {display.badgeLabel && (
          <span className="inline-block font-mono text-[11px] px-2 py-0.5 rounded-sm border border-outline-variant bg-surface-container-low text-on-surface-variant">
            {display.badgeLabel}
          </span>
        )}
        <p className={answerClass(display)}>{display.bodyText}</p>
        {display.warningText && (
          <p role="note" className="rounded-sm border border-outline-variant bg-surface-container-low px-2.5 py-1.5 font-body text-[12px] text-on-surface-variant">
            {display.warningText}
          </p>
        )}
        <p className="font-mono text-[11px] text-on-surface-variant">{session.response.latency_ms.toFixed(0)} ms</p>
      </section>
      <SessionCitations citations={citations} onOpen={onOpenCitation} />
    </>
  );
}

function SessionDetailPanel({ session, onOpenCitation, onContinue, onDelete }: { session: SavedQaSession | null; onOpenCitation: (c: CitationItem) => void; onContinue: (s: SavedQaSession) => void; onDelete: (id: string) => void }) {
  const subtitle = session ? `${formatShortDateVi(session.created_at)} · ${session.workspace_name}` : "Chưa chọn phiên";
  const body = session ? (
    <SessionDetailBody session={session} display={resolveQaDisplay(session.response)} onOpenCitation={onOpenCitation} />
  ) : (
    <p className="font-body text-[14px] text-on-surface-variant">Khi bạn đặt câu hỏi tại Evidence Studio, câu trả lời và nguồn trích dẫn sẽ được lưu lại tại đây.</p>
  );
  return (
    <aside aria-label="Kết quả đối chiếu" className="border-t lg:border-t-0 lg:border-l border-outline-variant bg-background px-6 py-6 flex flex-col justify-between gap-8 lg:sticky lg:top-0 lg:h-screen">
      <div className="flex flex-col gap-6 min-h-0 overflow-y-auto">
        <div className="border-b border-outline-variant pb-4 space-y-1">
          <h2 className="font-headline text-[1.75rem] leading-[2.125rem] font-bold text-on-background">Kết quả đối chiếu</h2>
          <span className="font-body text-[13px] text-on-surface-variant">{subtitle}</span>
        </div>
        {body}
      </div>
      {session && <SessionActions onContinue={() => onContinue(session)} onDelete={() => onDelete(session.id)} />}
    </aside>
  );
}

function SessionListBody({ sessions, activeId, onSelect }: { sessions: SavedQaSession[]; activeId?: string; onSelect: (id: string) => void }) {
  if (sessions.length === 0) {
    return (
      <div className="border border-outline-variant rounded-lg p-12 text-center bg-surface-container space-y-3">
        <p className="font-body text-[14px] text-on-surface-variant">Chưa có phiên hỏi đáp nào được lưu trong kho hiện tại.</p>
        <Link href="/" className="inline-flex items-center gap-1.5 bg-primary text-on-primary rounded px-5 py-2 font-label text-[13px] font-medium">Đặt câu hỏi mới</Link>
      </div>
    );
  }
  return (
    <ul className="flex flex-col gap-3">
      {sessions.map((s) => {
        const cls = activeId === s.id ? "border-2 border-selection-accent bg-surface-container-lowest" : "border border-outline-variant bg-surface-container-lowest hover:border-primary";
        const display = resolveQaDisplay(s.response);
        const summary = display.isAnswer ? display.bodyText : (display.badgeLabel ?? display.bodyText);
        return (
          <li key={s.id}>
            <button type="button" onClick={() => onSelect(s.id)} className={`w-full rounded-lg p-5 flex items-center justify-between gap-6 text-left transition-colors duration-state-change ${cls}`}>
              <div className="min-w-0 flex-1 space-y-1">
                <div className="font-body text-[14.5px] font-medium text-on-surface truncate">{s.question}</div>
                <div className="font-label text-[12px] text-on-surface-variant">{formatShortDateVi(s.created_at)} · {s.workspace_name}</div>
              </div>
              <span className={display.isAnswer ? "font-headline text-[19px] font-bold text-on-background tabular-nums max-w-[40%] truncate shrink-0" : "font-mono text-[11px] px-2 py-0.5 rounded-sm border border-outline-variant bg-surface-container-low text-on-surface-variant shrink-0"}>{summary}</span>
            </button>
          </li>
        );
      })}
    </ul>
  );
}

export default function QAPage() {
  const router = useRouter();
  const { user, activeWs, addSelectedMedia } = useSession();
  const preview = useMediaPreviewModal(activeWs);
  const [sessions, setSessions] = useState<SavedQaSession[]>([]);
  const [activeId, setActiveId] = useState<string>("");
  const userId = user?.id ?? "";
  useEffect(() => { const loaded = loadQaHistory(userId, activeWs); setSessions(loaded); setActiveId(loaded[0]?.id ?? ""); }, [userId, activeWs]);
  const activeSession = sessions.find((s) => s.id === activeId) ?? sessions[0] ?? null;
  const handleDelete = (id: string) => { const next = removeQaSession(userId, activeWs, id); setSessions(next); setActiveId((prev) => (prev === id ? next[0]?.id ?? "" : prev)); };
  const handleClearAll = () => { clearQaHistory(userId, activeWs); setSessions([]); setActiveId(""); };
  const handleContinue = (s: SavedQaSession) => {
    addSelectedMedia(s.response.citations.map((c) => ({ ...c, thumbnail_url: null })));
    router.push("/");
  };
  return (
    <div className="min-h-screen grid grid-cols-1 lg:grid-cols-[1fr_22.5rem] xl:grid-cols-[1fr_23.75rem] bg-background">
      <div className="flex flex-col justify-between px-4 py-4 lg:px-8 lg:py-4 gap-8 min-w-0">
        <div className="flex flex-col gap-5">
          <BrandHeader />
          <div className="flex items-baseline justify-between gap-4 border-b border-outline-variant pb-3">
            <h1 className="font-headline text-[1.75rem] leading-[2.125rem] font-bold text-on-background">Lịch sử hỏi đáp media</h1>
            <div className="flex items-center gap-3 shrink-0">
              {sessions.length > 0 && <button type="button" onClick={handleClearAll} className="font-label text-[12px] text-on-surface-variant hover:text-error underline underline-offset-4">Xóa tất cả</button>}
              <span className="font-label text-[12px] text-on-surface-variant">{sessions.length} phiên đã lưu</span>
            </div>
          </div>
          <SessionListBody sessions={sessions} activeId={activeSession?.id} onSelect={setActiveId} />
        </div>
        <footer className="flex items-center justify-between border-t border-outline-variant pt-4 gap-4">
          <span className="font-label text-[12px] text-on-surface-variant">Mọi câu trả lời đều kèm nguồn media đối chiếu</span>
          <Link href="/" className="font-label text-[13px] font-medium text-on-surface underline underline-offset-4 hover:text-on-surface-variant">Đặt câu hỏi mới</Link>
        </footer>
      </div>
      <SessionDetailPanel session={activeSession} onOpenCitation={preview.openCitation} onContinue={handleContinue} onDelete={handleDelete} />
      <MediaPreviewModal target={preview.target} onClose={preview.close} />
    </div>
  );
}
