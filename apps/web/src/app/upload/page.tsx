"use client";

import { useState } from "react";
import { ChevronRight, Home, RefreshCw, Trash2, UploadCloud } from "lucide-react";
import { api, putBlobWithProgress } from "@/lib/api";
import { formatBytes, sha256Hex } from "@/lib/hash";
import { useSession } from "@/lib/session-context";
import type { JobStatus } from "@/lib/types";

interface UploadEntry {
  filename: string;
  size: number;
  progress: number;
  phase: string;
  job?: JobStatus;
  error?: string;
}

function UploadEntryRow({ entry, onRetry }: { entry: UploadEntry; onRetry: () => void }) {
  const pct = entry.job ? entry.job.progress_pct : entry.progress;
  const barCls = entry.error ? "bg-rose-500" : "bg-brand-600";
  return (
    <div className="rounded-xl bg-white border border-canvas-300 p-4 space-y-2.5 shadow-sm">
      <div className="flex items-center justify-between gap-3 text-sm">
        <span className="font-semibold text-ink-950 truncate">{entry.filename}</span>
        <span className="text-xs text-ink-500 shrink-0">{formatBytes(entry.size)} · {entry.phase}</span>
      </div>
      <div className="h-2 rounded-full bg-canvas-200 overflow-hidden">
        <div className={`h-full transition-all ${barCls}`} style={{ width: `${pct}%` }} />
      </div>
      {entry.error && <p className="text-xs text-rose-700">{entry.error}</p>}
      {entry.job?.last_error && <p className="text-xs text-rose-700">{entry.job.last_error}</p>}
      {entry.job?.retryable && entry.job.state.startsWith("FAILED") && (
        <button type="button" onClick={onRetry} className="inline-flex items-center gap-1.5 text-xs font-semibold px-3 py-1.5 rounded-lg border border-canvas-300 text-ink-800 hover:bg-canvas-100">
          <RefreshCw className="w-3 h-3" />Thử lại
        </button>
      )}
    </div>
  );
}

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
  update({ phase: "Đang tải lên object store…" });
  await putBlobWithProgress(intent.upload_url, f, (pct) => update({ progress: pct }));
  update({ progress: 100, phase: "Đang xử lý & tạo chỉ mục…" });
  const job = await api.completeUpload(ws, intent.asset_id);
  update({ job, phase: job.state });
  void pollJob(ws, job.id);
}

function UploadDropzone({ onFiles }: { onFiles: (f: FileList | null) => void }) {
  return (
    <label className="block rounded-xl border-2 border-dashed border-canvas-300 hover:border-brand-600 bg-white p-10 text-center cursor-pointer transition shadow-sm">
      <span className="w-11 h-11 rounded-xl bg-brand-100 text-brand-700 flex items-center justify-center mx-auto mb-3">
        <UploadCloud className="w-5 h-5" />
      </span>
      <div className="text-sm font-semibold text-ink-950">Chọn ảnh, video hoặc âm thanh (JPEG, PNG, WebP, MP4, AVI, MOV, WebM, MP3, WAV, FLAC, OGG, M4A)</div>
      <div className="text-xs text-ink-500 mt-1">Tự động tính SHA-256 chống trùng lặp, trích xuất OCR và tạo embedding đa phương thức.</div>
      <input type="file" multiple accept="image/jpeg,image/png,image/webp,video/mp4,video/x-msvideo,video/quicktime,video/webm,audio/mpeg,audio/wav,audio/x-wav,audio/flac,audio/ogg,audio/mp4,audio/webm" className="hidden" onChange={(e) => onFiles(e.target.files)} />
    </label>
  );
}

function useUploadEntries() {
  const { activeWs, openAuth } = useSession();
  const [entries, setEntries] = useState<UploadEntry[]>([]);
  const updateEntry = (idx: number, patch: Partial<UploadEntry>) =>
    setEntries((prev) => prev.map((e, i) => (i === idx ? { ...e, ...patch } : e)));

  const pollJob = async (ws: string, jobId: string, idx: number) => {
    for (let i = 0; i < 60; i += 1) {
      await new Promise((r) => setTimeout(r, 2000));
      const job = await api.getJob(ws, jobId);
      updateEntry(idx, { job, phase: job.state });
      if (job.state === "READY" || job.state.startsWith("FAILED") || job.state === "CANCELLED") return;
    }
  };

  const handleFiles = async (fileList: FileList | null) => {
    if (!fileList || fileList.length === 0) return;
    if (!activeWs) { openAuth(); return; }
    const files = Array.from(fileList);
    const startIdx = entries.length;
    setEntries((prev) => [...prev, ...files.map((f) => ({ filename: f.name, size: f.size, progress: 0, phase: "Đang tính SHA-256…" }))]);
    for (let i = 0; i < files.length; i += 1) {
      try { await uploadSingleFile(activeWs, files[i], (p) => updateEntry(startIdx + i, p), (w, j) => pollJob(w, j, startIdx + i)); }
      catch (err) { updateEntry(startIdx + i, { phase: "Lỗi", error: err instanceof Error ? err.message : "Upload thất bại." }); }
    }
  };

  const retryEntry = async (idx: number) => {
    const job = entries[idx]?.job;
    if (!activeWs || !job) return;
    const next = await api.retryJob(activeWs, job.id);
    updateEntry(idx, { job: next, phase: next.state, error: undefined });
    void pollJob(activeWs, next.id, idx);
  };

  const clearEntries = () => setEntries([]);

  return { entries, handleFiles, retryEntry, clearEntries };
}

export default function UploadPage() {
  const { entries, handleFiles, retryEntry, clearEntries } = useUploadEntries();
  return (
    <div className="w-full max-w-[1360px] px-6 md:px-8 py-6 space-y-5">
      <header className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <div className="flex items-center gap-1.5 text-xs text-ink-500 mb-3">
            <Home className="w-3.5 h-3.5" /><ChevronRight className="w-3.5 h-3.5" /><span className="font-medium text-ink-700">Tải lên</span>
          </div>
          <h1 className="text-2xl font-bold tracking-tight text-ink-950">Tải lên &amp; lập chỉ mục media</h1>
          <p className="text-sm text-ink-500 mt-1">Tải lên trực tiếp qua pre-signed URL và theo dõi tiến trình indexing bất đồng bộ.</p>
        </div>
        {entries.length > 0 && (
          <button type="button" onClick={clearEntries} className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg border border-canvas-300 bg-white text-xs font-medium text-ink-700 hover:text-rose-600 transition">
            <Trash2 className="w-3.5 h-3.5" />Xóa danh sách
          </button>
        )}
      </header>
      <UploadDropzone onFiles={handleFiles} />
      {entries.length > 0 && (
        <div className="space-y-3">
          {entries.map((e, idx) => <UploadEntryRow key={`${e.filename}-${idx}`} entry={e} onRetry={() => void retryEntry(idx)} />)}
        </div>
      )}
    </div>
  );
}
