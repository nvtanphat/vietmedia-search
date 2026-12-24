"use client";

import { useState } from "react";
import { UploadCloud } from "lucide-react";
import { api, putBlobWithProgress } from "@/lib/api";
import { formatBytes, sha256Hex } from "@/lib/hash";
import { getStoredWorkspaceId } from "@/lib/storage";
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
  const barCls = entry.error ? "bg-rose-500" : "bg-signal-500";
  return (
    <div className="rounded-xl bg-ink-900 border border-ink-800 p-4 space-y-2">
      <div className="flex items-center justify-between text-sm">
        <span className="font-medium truncate">{entry.filename}</span>
        <span className="text-xs text-ink-300">{formatBytes(entry.size)} · {entry.phase}</span>
      </div>
      <div className="h-2 rounded-full bg-ink-950 overflow-hidden">
        <div className={`h-full transition-all ${barCls}`} style={{ width: `${pct}%` }} />
      </div>
      {entry.error && <p className="text-xs text-rose-300">{entry.error}</p>}
      {entry.job?.last_error && <p className="text-xs text-rose-300">{entry.job.last_error}</p>}
      {entry.job?.retryable && entry.job.state.startsWith("FAILED") && (
        <button type="button" onClick={onRetry} className="text-xs px-2.5 py-1 rounded-md border border-ink-700 text-ink-200 hover:bg-ink-800">Thử lại</button>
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
  update({ phase: "Đang tải lên kho đối tượng…" });
  await putBlobWithProgress(intent.upload_url, f, (pct) => update({ progress: pct }));
  update({ progress: 100, phase: "Đang xếp hàng xử lý…" });
  const job = await api.completeUpload(ws, intent.asset_id);
  update({ job, phase: job.state });
  void pollJob(ws, job.id);
}

function UploadDropzone({ onFiles }: { onFiles: (f: FileList | null) => void }) {
  return (
    <label className="block rounded-2xl border-2 border-dashed border-ink-700 hover:border-signal-500 bg-ink-900 p-10 text-center cursor-pointer transition">
      <UploadCloud className="w-10 h-10 text-signal-400 mx-auto mb-3" />
      <div className="text-sm font-medium">Chọn ảnh hoặc video (JPEG, PNG, WebP, MP4, AVI, MOV, WebM)</div>
      <div className="text-xs text-ink-500 mt-1">Giới hạn mặc định 500 MB / tệp, tối đa 30 phút cho video.</div>
      <input type="file" multiple accept="image/jpeg,image/png,image/webp,video/mp4,video/x-msvideo,video/quicktime,video/webm" className="hidden" onChange={(e) => onFiles(e.target.files)} />
    </label>
  );
}

function useUploadEntries() {
  const [entries, setEntries] = useState<UploadEntry[]>([]);
  const updateEntry = (idx: number, patch: Partial<UploadEntry>) => setEntries((prev) => prev.map((e, i) => (i === idx ? { ...e, ...patch } : e)));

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
    const ws = getStoredWorkspaceId();
    if (!ws) { setEntries([{ filename: "—", size: 0, progress: 0, phase: "Lỗi", error: "Chưa cấu hình Workspace ID." }]); return; }
    const files = Array.from(fileList);
    const startIdx = entries.length;
    setEntries((prev) => [...prev, ...files.map((f) => ({ filename: f.name, size: f.size, progress: 0, phase: "Đang tính SHA-256…" }))]);
    for (let i = 0; i < files.length; i += 1) {
      try { await uploadSingleFile(ws, files[i], (p) => updateEntry(startIdx + i, p), (w, j) => pollJob(w, j, startIdx + i)); }
      catch (err) { updateEntry(startIdx + i, { phase: "Lỗi", error: err instanceof Error ? err.message : "Upload thất bại." }); }
    }
  };

  const retryEntry = async (idx: number) => {
    const entry = entries[idx];
    const ws = getStoredWorkspaceId();
    if (!entry?.job || !ws) return;
    try { const job = await api.retryJob(ws, entry.job.id); updateEntry(idx, { job, phase: job.state, error: undefined }); void pollJob(ws, job.id, idx); }
    catch (err) { updateEntry(idx, { error: err instanceof Error ? err.message : "Không retry được job." }); }
  };

  return { entries, handleFiles, retryEntry };
}

export default function UploadPage() {
  const { entries, handleFiles, retryEntry } = useUploadEntries();
  return (
    <div className="max-w-3xl mx-auto space-y-6">
      <header>
        <h1 className="text-2xl font-semibold tracking-tight">Tải lên media</h1>
        <p className="text-sm text-ink-300 mt-1">Tải trực tiếp lên MinIO bằng presigned URL, xác thực SHA-256 và idempotency key, sau đó theo dõi tiến trình indexing bất đồng bộ.</p>
      </header>
      <UploadDropzone onFiles={(f) => void handleFiles(f)} />
      {entries.length > 0 && <div className="space-y-3">{entries.map((e, idx) => <UploadEntryRow key={`${e.filename}-${idx}`} entry={e} onRetry={() => void retryEntry(idx)} />)}</div>}
    </div>
  );
}
