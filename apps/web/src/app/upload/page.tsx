"use client";

import Link from "next/link";
import { useEffect, useRef, useState } from "react";
import { Check, FileUp, RefreshCw, Trash2 } from "lucide-react";
import { BrandHeader } from "@/components/BrandHeader";
import { api, putBlobWithProgress } from "@/lib/api";
import { formatBytes, sha256Hex } from "@/lib/hash";
import { useSession } from "@/lib/session-context";
import type { JobStatus } from "@/lib/types";

interface UploadEntry {
  id: string;
  file?: File;
  filename: string;
  size: number;
  progress: number;
  phase: string;
  job?: JobStatus;
  error?: string;
}

const ACCEPTED_MIME =
  "image/jpeg,image/png,image/webp,video/mp4,video/x-msvideo,video/quicktime,video/webm,audio/mpeg,audio/wav,audio/x-wav,audio/flac,audio/ogg,audio/mp4,audio/webm";

async function uploadSingleFile(
  ws: string,
  f: File,
  update: (patch: Partial<UploadEntry>) => void,
  pollJob: (ws: string, jobId: string) => Promise<void>,
) {
  const digest = await sha256Hex(f);
  update({ phase: "Đang khởi tạo upload…" });
  const intent = await api.createUploadIntent({
    workspace_id: ws,
    filename: f.name,
    mime: f.type || "application/octet-stream",
    size_bytes: f.size,
    sha256: digest,
    idempotency_key: `${digest.slice(0, 24)}_${f.size}`,
  });
  update({ phase: "Đang tải lên kho…" });
  await putBlobWithProgress(intent.upload_url, f, (pct) => update({ progress: pct }));
  update({ progress: 100, phase: "Đang trích xuất & lập chỉ mục…" });
  const job = await api.completeUpload(ws, intent.asset_id);
  update({ job, phase: job.state });
  void pollJob(ws, job.id);
}

function Dropzone({ onFiles }: { onFiles: (f: FileList | null) => void }) {
  const [dragging, setDragging] = useState(false);
  return (
    <label
      onDragOver={(e) => { e.preventDefault(); setDragging(true); }}
      onDragLeave={() => setDragging(false)}
      onDrop={(e) => { e.preventDefault(); setDragging(false); onFiles(e.dataTransfer.files); }}
      className={`block rounded-lg border border-dashed p-12 text-center cursor-pointer transition-colors duration-state-change ${dragging ? "border-primary bg-surface-container-low" : "border-outline bg-surface-container/60 hover:border-primary"}`}
    >
      <span className="w-12 h-12 rounded-md bg-surface-container-low text-on-surface flex items-center justify-center mx-auto mb-4">
        <FileUp className="w-5 h-5" strokeWidth={1.75} />
      </span>
      <div className="font-title text-[16px] font-medium text-on-background">Kéo thả tệp vào đây hoặc chọn từ máy</div>
      <div className="font-body text-[12.5px] text-on-surface-variant mt-1.5">
        Hỗ trợ JPEG, PNG, WebP, MP4, AVI, MOV, WebM, MP3, WAV, FLAC, OGG, M4A
      </div>
      <input type="file" multiple accept={ACCEPTED_MIME} className="hidden" onChange={(e) => onFiles(e.target.files)} />
    </label>
  );
}

function QueueMetaError({ entry, onRetry }: { entry: UploadEntry; onRetry: () => void }) {
  const errMsg = entry.error ?? entry.job?.last_error;
  const canRetryJob = Boolean(entry.job?.retryable && entry.job.state.startsWith("FAILED"));
  const canRetryUpload = Boolean(entry.error && entry.file && !entry.job);
  return (
    <>
      {errMsg && <p className="font-body text-[12px] text-error">{errMsg}</p>}
      {(canRetryJob || canRetryUpload) && (
        <button type="button" onClick={onRetry} className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded border border-outline-variant bg-surface-container-lowest font-label text-[12px] text-on-surface hover:bg-surface-container-low">
          <RefreshCw className="w-3 h-3" />Thử lại
        </button>
      )}
    </>
  );
}

function QueueRow({ entry, onRetry }: { entry: UploadEntry; onRetry: () => void }) {
  const pct = entry.job ? entry.job.progress_pct : entry.progress;
  const ready = entry.job?.state === "READY";
  const failed = Boolean(entry.error || entry.job?.state.startsWith("FAILED"));
  return (
    <li className="py-3.5 space-y-2">
      <div className="flex items-start justify-between gap-3">
        <div className="min-w-0 flex-1">
          <div className="font-mono text-[12px] text-on-surface truncate">{entry.filename}</div>
          <div className="font-body text-[12px] text-on-surface-variant mt-0.5 tabular-nums">{formatBytes(entry.size)} · {entry.phase}</div>
        </div>
        {ready && <span className="w-6 h-6 rounded-sm bg-selection-accent text-on-selection-accent flex items-center justify-center shrink-0"><Check className="w-3.5 h-3.5" strokeWidth={2.5} /></span>}
      </div>
      {!ready && <div className="h-1.5 rounded-full bg-surface-container-high overflow-hidden"><div className={`h-full transition-all ${failed ? "bg-error" : "bg-primary"}`} style={{ width: `${pct}%` }} /></div>}
      <QueueMetaError entry={entry} onRetry={onRetry} />
    </li>
  );
}

function makeEntryId(): string {
  return typeof crypto !== "undefined" && crypto.randomUUID ? crypto.randomUUID() : `${Date.now()}-${Math.random()}`;
}

async function pollUploadJob(
  ws: string,
  jobId: string,
  isMounted: () => boolean,
  update: (patch: Partial<UploadEntry>) => void,
) {
  for (let i = 0; i < 60; i += 1) {
    await new Promise((r) => setTimeout(r, 2000));
    if (!isMounted()) return;
    try {
      const job = await api.getJob(ws, jobId);
      update({ job, phase: job.state, error: undefined });
      if (job.state === "READY" || job.state.startsWith("FAILED") || job.state === "CANCELLED") return;
    } catch (err) {
      update({ error: err instanceof Error ? err.message : "Mất kết nối theo dõi tác vụ." });
      return;
    }
  }
  update({ error: "Hết thời gian chờ lập chỉ mục. Hãy kiểm tra Thư viện." });
}

async function runRetryAction(ws: string, entry: UploadEntry, isMounted: () => boolean, upd: (p: Partial<UploadEntry>) => void) {
  if (!entry.job && entry.file) {
    upd({ progress: 0, phase: "Đang thử lại…", error: undefined });
    try { await uploadSingleFile(ws, entry.file, upd, (w, j) => pollUploadJob(w, j, isMounted, upd)); }
    catch (err) { upd({ phase: "Lỗi", error: err instanceof Error ? err.message : "Upload thất bại." }); }
    return;
  }
  if (!entry.job) return;
  try {
    const next = await api.retryJob(ws, entry.job.id);
    upd({ job: next, phase: next.state, error: undefined });
    void pollUploadJob(ws, next.id, isMounted, upd);
  } catch (err) { upd({ error: err instanceof Error ? err.message : "Không thể thử lại tác vụ." }); }
}

function useUploadEntries() {
  const { activeWs, openAuth } = useSession();
  const [entries, setEntries] = useState<UploadEntry[]>([]);
  const mountedRef = useRef(true);
  useEffect(() => {
    mountedRef.current = true;
    return () => { mountedRef.current = false; };
  }, []);
  const isMounted = () => mountedRef.current;
  const updateById = (id: string, patch: Partial<UploadEntry>) => {
    if (mountedRef.current) setEntries((prev) => prev.map((e) => (e.id === id ? { ...e, ...patch } : e)));
  };
  const handleFiles = async (fileList: FileList | null) => {
    if (!fileList || fileList.length === 0) return;
    if (!activeWs) { openAuth(); return; }
    const created = Array.from(fileList).map((f) => ({ id: makeEntryId(), file: f, filename: f.name, size: f.size, progress: 0, phase: "Đang tính SHA-256…" }));
    setEntries((prev) => [...prev, ...created]);
    for (const item of created) {
      const upd = (p: Partial<UploadEntry>) => updateById(item.id, p);
      try { await uploadSingleFile(activeWs, item.file, upd, (w, j) => pollUploadJob(w, j, isMounted, upd)); }
      catch (err) { upd({ phase: "Lỗi", error: err instanceof Error ? err.message : "Upload thất bại." }); }
    }
  };
  const retryEntry = async (id: string) => {
    const entry = entries.find((e) => e.id === id);
    if (activeWs && entry) await runRetryAction(activeWs, entry, isMounted, (p) => updateById(id, p));
  };
  return { entries, handleFiles, retryEntry, clearEntries: () => setEntries([]) };
}

function UploadQueueSidebar({ entries, onRetry, onClear }: { entries: UploadEntry[]; onRetry: (id: string) => void; onClear: () => void }) {
  const readyCount = entries.filter((e) => e.job?.state === "READY").length;
  return (
    <aside aria-label="Hàng đợi xử lý" className="border-t lg:border-t-0 lg:border-l border-outline-variant bg-background px-6 py-6 flex flex-col justify-between gap-6 lg:sticky lg:top-0 lg:h-screen">
      <div className="flex flex-col gap-4 min-h-0 overflow-hidden flex-1">
        <div className="border-b border-outline-variant pb-4 flex items-end justify-between gap-2">
          <div>
            <h2 className="font-headline text-[1.75rem] leading-[2.125rem] font-bold text-on-background">Hàng đợi xử lý</h2>
            <p className="font-body text-[13px] text-on-surface-variant mt-1">
              {entries.length === 0 ? "Chưa có tệp trong phiên này" : `${readyCount}/${entries.length} tệp sẵn sàng lập chỉ mục`}
            </p>
          </div>
          {entries.length > 0 && <button type="button" onClick={onClear} aria-label="Xóa danh sách" className="text-on-surface-variant hover:text-error"><Trash2 className="w-4 h-4" strokeWidth={1.75} /></button>}
        </div>
        {entries.length > 0 && (
          <ul className="divide-y divide-outline-variant overflow-y-auto flex-1 pr-0.5">
            {entries.map((e) => <QueueRow key={e.id} entry={e} onRetry={() => onRetry(e.id)} />)}
          </ul>
        )}
      </div>
      <p className="border-t border-outline-variant pt-4 font-body text-[12.5px] leading-relaxed text-on-surface-variant">
        Mỗi tệp sau khi lập chỉ mục sẽ tự động khả dụng trong khung tìm kiếm và Hỏi đáp media.
      </p>
    </aside>
  );
}

function UploadSettingsRow() {
  const { activeWs, workspaces, changeWorkspace } = useSession();
  const activeWsName = workspaces.find((w) => w.id === activeWs)?.name ?? "Chưa đăng nhập";
  return (
    <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
      <div className="space-y-1.5">
        <label className="font-label text-[0.75rem] font-medium text-on-background block">Kho lưu trữ đích</label>
        {workspaces.length > 1 ? (
          <select value={activeWs} onChange={(e) => changeWorkspace(e.target.value)} className="w-full h-10 rounded bg-surface-container-lowest border border-outline-variant px-3.5 font-body text-[0.875rem] text-on-surface focus:border-primary">
            {workspaces.map((ws) => <option key={ws.id} value={ws.id}>{ws.name}</option>)}
          </select>
        ) : (
          <div className="w-full h-10 flex items-center rounded bg-surface-container-lowest border border-outline-variant px-3.5 font-body text-[0.875rem] text-on-surface">{activeWsName}</div>
        )}
      </div>
      <div className="space-y-1.5">
        <span className="font-label text-[0.75rem] font-medium text-on-background block">Xử lý tự động</span>
        <div className="w-full h-10 flex items-center rounded bg-surface-container border border-outline-variant px-3.5 font-mono text-[0.75rem] text-on-surface-variant">SHA-256 · OCR · SigLIP-2</div>
      </div>
    </div>
  );
}

export default function UploadPage() {
  const up = useUploadEntries();
  return (
    <div className="min-h-screen grid grid-cols-1 lg:grid-cols-[1fr_22.5rem] xl:grid-cols-[1fr_23.75rem] bg-background">
      <div className="flex flex-col justify-between px-4 py-4 lg:px-8 lg:py-4 gap-8 min-w-0">
        <div className="flex flex-col gap-5">
          <BrandHeader />
          <div className="space-y-1">
            <h1 className="font-headline text-[1.75rem] leading-[2.125rem] font-bold text-on-background">Tải lên và lập chỉ mục media</h1>
            <p className="font-body text-[14px] text-on-surface-variant">Thêm ảnh infographic, video hoặc bản ghi âm để tìm kiếm và đối chiếu bằng chứng.</p>
          </div>
          <Dropzone onFiles={up.handleFiles} />
          <UploadSettingsRow />
        </div>
        <footer className="flex items-center justify-between border-t border-outline-variant pt-4 gap-4">
          <Link href="/library" className="font-label text-[13px] font-medium text-on-surface underline underline-offset-4 hover:text-on-surface-variant">Xem thư mục lưu trữ</Link>
          <Link href="/library" className="inline-flex items-center justify-center bg-primary text-on-primary rounded px-6 py-2.5 font-label text-[13px] font-medium hover:opacity-90 transition-opacity duration-state-change">Hoàn tất tải lên</Link>
        </footer>
      </div>
      <UploadQueueSidebar entries={up.entries} onRetry={(id) => void up.retryEntry(id)} onClear={up.clearEntries} />
    </div>
  );
}
