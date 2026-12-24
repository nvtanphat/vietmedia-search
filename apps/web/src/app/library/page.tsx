"use client";

import Link from "next/link";
import { useCallback, useEffect, useState } from "react";
import { ChevronRight, Home, RefreshCw, Trash2, UploadCloud } from "lucide-react";
import { MediaCard } from "@/components/MediaCard";
import { MediaPreview } from "@/components/MediaPreview";
import { api } from "@/lib/api";
import { formatBytes } from "@/lib/hash";
import { useSession } from "@/lib/session-context";
import type { AssetDetail } from "@/lib/types";

function LibraryHeader(p: { kindFilter: string; onKindChange: (v: string) => void; onRefresh: () => void }) {
  const pillCls = (v: string) =>
    p.kindFilter === v ? "bg-brand-600 text-white border-brand-600" : "bg-white text-ink-700 border-canvas-300 hover:bg-canvas-100";
  return (
    <header className="flex flex-wrap items-end justify-between gap-4">
      <div>
        <div className="flex items-center gap-1.5 text-xs text-ink-500 mb-3">
          <Home className="w-3.5 h-3.5" /><ChevronRight className="w-3.5 h-3.5" /><span className="font-medium text-ink-700">Thư viện</span>
        </div>
        <h1 className="text-2xl font-bold tracking-tight text-ink-950">Thư viện media</h1>
        <p className="text-sm text-ink-500 mt-1">Quản lý tài nguyên, trạng thái chỉ mục, reindex và chọn media để hỏi AI.</p>
      </div>
      <div className="flex flex-wrap items-center gap-2 text-xs font-medium">
        <button type="button" onClick={() => p.onKindChange("")} className={`px-3.5 py-1.5 rounded-lg border transition ${pillCls("")}`}>Tất cả</button>
        <button type="button" onClick={() => p.onKindChange("image")} className={`px-3.5 py-1.5 rounded-lg border transition ${pillCls("image")}`}>Hình ảnh</button>
        <button type="button" onClick={() => p.onKindChange("video")} className={`px-3.5 py-1.5 rounded-lg border transition ${pillCls("video")}`}>Video</button>
        <button type="button" onClick={p.onRefresh} className="inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-lg border border-canvas-300 bg-white text-ink-700 hover:bg-canvas-100 transition">
          <RefreshCw className="w-3.5 h-3.5" />Làm mới
        </button>
      </div>
    </header>
  );
}

function SelectedAssetPanel(p: { selected: AssetDetail; onReindex: (a: AssetDetail) => void; onDelete: (a: AssetDetail) => void }) {
  return (
    <section className="rounded-xl border border-canvas-300 bg-white p-5 space-y-4 shadow-sm">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <h2 className="text-base font-bold text-ink-950">{p.selected.filename}</h2>
          <p className="text-xs text-ink-500 mt-1">
            {p.selected.mime} · {formatBytes(p.selected.bytes)} · {p.selected.segments.length} phân đoạn · {p.selected.has_audio ? "có audio" : "không audio"}
          </p>
        </div>
        <div className="flex items-center gap-2">
          <button type="button" onClick={() => p.onReindex(p.selected)} className="inline-flex items-center gap-1.5 px-3.5 py-1.5 text-xs font-semibold rounded-xl border border-canvas-300 bg-canvas-50 text-ink-800 hover:bg-canvas-100 transition">
            <RefreshCw className="w-3.5 h-3.5" />Reindex
          </button>
          <button type="button" onClick={() => p.onDelete(p.selected)} className="inline-flex items-center gap-1.5 px-3.5 py-1.5 text-xs font-semibold rounded-xl border border-rose-200 bg-rose-50 text-rose-700 hover:bg-rose-100 transition">
            <Trash2 className="w-3.5 h-3.5" />Xóa
          </button>
        </div>
      </div>
      <MediaPreview src={p.selected.preview_url} kind={p.selected.kind} alt={p.selected.filename} />
    </section>
  );
}

function EmptyLibrary({ activeWs }: { activeWs: string }) {
  return (
    <div className="rounded-xl border border-canvas-300 bg-white p-10 text-center space-y-3">
      <p className="text-sm text-ink-500">{activeWs ? "Workspace chưa có media nào." : "Vui lòng đăng nhập để xem thư viện của bạn."}</p>
      {activeWs && (
        <Link href="/upload" className="inline-flex items-center gap-2 px-4 py-2 rounded-lg bg-brand-600 text-white text-xs font-semibold hover:bg-brand-700 transition">
          <UploadCloud className="w-4 h-4" />Tải lên media đầu tiên
        </Link>
      )}
    </div>
  );
}

function LibraryGrid(p: {
  items: AssetDetail[];
  loading: boolean;
  error: string | null;
  activeWs: string;
  inspectId?: string;
  selectedIds: Set<string>;
  onInspect: (a: AssetDetail) => void;
  onToggleSelect: (a: AssetDetail) => void;
  onDelete: (a: AssetDetail) => void;
}) {
  if (p.loading) {
    return (
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-4">
        {[0, 1, 2].map((i) => <div key={i} className="rounded-xl border border-canvas-300 bg-white aspect-[16/10] animate-pulse bg-canvas-200" />)}
      </div>
    );
  }
  if (p.items.length === 0 && !p.error) return <EmptyLibrary activeWs={p.activeWs} />;
  return (
    <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-4">
      {p.items.map((a) => (
        <MediaCard
          key={a.id} title={a.filename} kind={a.kind} status={a.status} durationMs={a.duration_ms}
          thumbnailUrl={a.segments[0]?.thumbnail_url || a.preview_url}
          selected={p.selectedIds.has(a.id)}
          onClick={() => p.onInspect(a)}
          onToggleSelect={() => p.onToggleSelect(a)}
          onDelete={() => p.onDelete(a)}
        />
      ))}
    </div>
  );
}

function useLibraryState(activeWs: string, kindFilter: string) {
  const [items, setItems] = useState<AssetDetail[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [inspect, setInspect] = useState<AssetDetail | null>(null);

  const load = useCallback(async () => {
    if (!activeWs) { setItems([]); return; }
    setLoading(true); setError(null);
    try { setItems((await api.listAssets(activeWs, kindFilter || undefined)).items); }
    catch (err) { setError(err instanceof Error ? err.message : "Không tải được thư viện."); }
    finally { setLoading(false); }
  }, [activeWs, kindFilter]);

  useEffect(() => { void load(); }, [load]);
  return { items, loading, error, inspect, setError, setInspect, load };
}

export default function LibraryPage() {
  const { activeWs, selectedMedia, toggleSelectedMedia, removeSelectedMedia } = useSession();
  const [kindFilter, setKindFilter] = useState("");
  const lib = useLibraryState(activeWs, kindFilter);

  const handleReindex = async (a: AssetDetail) => {
    if (!activeWs) return;
    try { await api.reindexAsset(activeWs, a.id); void lib.load(); }
    catch (err) { lib.setError(err instanceof Error ? err.message : "Reindex thất bại."); }
  };

  const handleDelete = async (a: AssetDetail) => {
    if (!activeWs) return;
    try {
      await api.deleteAsset(activeWs, a.id);
      removeSelectedMedia(a.id);
      if (lib.inspect?.id === a.id) lib.setInspect(null);
      void lib.load();
    } catch (err) { lib.setError(err instanceof Error ? err.message : "Xóa media thất bại."); }
  };

  const selectedIds = new Set(selectedMedia.map((m) => m.asset_id));

  return (
    <div className="w-full max-w-[1360px] px-6 md:px-8 py-6 space-y-5">
      <LibraryHeader kindFilter={kindFilter} onKindChange={setKindFilter} onRefresh={lib.load} />
      {lib.error && <div className="rounded-xl border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-700">{lib.error}</div>}
      {lib.inspect && <SelectedAssetPanel selected={lib.inspect} onReindex={handleReindex} onDelete={handleDelete} />}
      <LibraryGrid
        items={lib.items} loading={lib.loading} error={lib.error} activeWs={activeWs} inspectId={lib.inspect?.id} selectedIds={selectedIds}
        onInspect={(a) => api.getAsset(activeWs, a.id).then(lib.setInspect).catch(() => lib.setInspect(a))}
        onToggleSelect={(a) => toggleSelectedMedia({ asset_id: a.id, filename: a.filename, kind: a.kind, thumbnail_url: a.segments[0]?.thumbnail_url || a.preview_url })}
        onDelete={(a) => void handleDelete(a)}
      />
    </div>
  );
}
