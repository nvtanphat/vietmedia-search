"use client";

import { useCallback, useEffect, useState } from "react";
import { RefreshCw, Trash2 } from "lucide-react";
import { MediaCard } from "@/components/MediaCard";
import { VideoPlayer } from "@/components/VideoPlayer";
import { api } from "@/lib/api";
import { getStoredWorkspaceId } from "@/lib/storage";
import { formatBytes } from "@/lib/hash";
import type { AssetDetail } from "@/lib/types";

export default function LibraryPage() {
  const [items, setItems] = useState<AssetDetail[]>([]);
  const [kindFilter, setKindFilter] = useState<string>("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [selected, setSelected] = useState<AssetDetail | null>(null);

  const load = useCallback(async () => {
    const ws = getStoredWorkspaceId();
    if (!ws) {
      setError("Chưa cấu hình Workspace ID trong mục Phiên làm việc.");
      return;
    }
    setLoading(true);
    setError(null);
    try {
      const data = await api.listAssets(ws, kindFilter || undefined);
      setItems(data.items);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Không tải được thư viện.");
    } finally {
      setLoading(false);
    }
  }, [kindFilter]);

  useEffect(() => {
    load();
  }, [load]);

  const handleReindex = async (asset: AssetDetail) => {
    const ws = getStoredWorkspaceId();
    try {
      await api.reindexAsset(ws, asset.id);
      await load();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Không gửi được yêu cầu reindex.");
    }
  };

  const handleDelete = async (asset: AssetDetail) => {
    const ws = getStoredWorkspaceId();
    try {
      await api.deleteAsset(ws, asset.id);
      setSelected(null);
      await load();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Không xóa được media.");
    }
  };

  return (
    <div className="max-w-6xl mx-auto space-y-6">
      <header className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight">Kho media</h1>
          <p className="text-sm text-ink-300">Quản lý vòng đời tài nguyên, trạng thái indexing, reindex và xóa an toàn.</p>
        </div>
        <div className="flex items-center gap-2">
          <select
            value={kindFilter}
            onChange={(e) => setKindFilter(e.target.value)}
            className="rounded-lg bg-ink-900 border border-ink-700 px-3 py-2 text-xs text-ink-100"
          >
            <option value="">Tất cả</option>
            <option value="image">Ảnh</option>
            <option value="video">Video</option>
          </select>
          <button
            type="button"
            onClick={load}
            className="inline-flex items-center gap-1.5 px-3 py-2 rounded-lg border border-ink-700 text-xs hover:bg-ink-800"
          >
            <RefreshCw className="w-3.5 h-3.5" />
            Làm mới
          </button>
        </div>
      </header>

      {error && (
        <div className="rounded-lg border border-rose-500/40 bg-rose-500/10 px-4 py-3 text-sm text-rose-200">
          {error}
        </div>
      )}

      {loading && <div className="text-sm text-ink-300">Đang tải danh sách media…</div>}

      {!loading && items.length === 0 && !error && (
        <div className="rounded-xl border border-ink-800 bg-ink-900 p-8 text-center text-sm text-ink-300">
          Workspace chưa có media nào. Hãy vào mục Tải lên để thêm ảnh hoặc video.
        </div>
      )}

      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-4">
        {items.map((asset) => (
          <MediaCard
            key={asset.id}
            title={asset.filename}
            kind={asset.kind}
            status={asset.status}
            durationMs={asset.duration_ms}
            thumbnailUrl={asset.segments[0]?.thumbnail_url || asset.preview_url}
            selected={selected?.id === asset.id}
            onClick={() => setSelected(asset)}
          />
        ))}
      </div>

      {selected && (
        <section className="rounded-xl border border-ink-700 bg-ink-900 p-5 space-y-4">
          <div className="flex flex-wrap items-start justify-between gap-3">
            <div>
              <h2 className="text-base font-semibold">{selected.filename}</h2>
              <p className="text-xs text-ink-300 mt-1">
                {selected.mime} · {formatBytes(selected.bytes)} · {selected.segments.length} mục chỉ mục ·{" "}
                {selected.has_audio ? "có audio" : "không audio"}
              </p>
            </div>
            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={() => handleReindex(selected)}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs rounded-lg border border-ink-700 hover:bg-ink-800"
              >
                <RefreshCw className="w-3.5 h-3.5" />
                Reindex
              </button>
              <button
                type="button"
                onClick={() => handleDelete(selected)}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs rounded-lg border border-rose-500/40 text-rose-300 hover:bg-rose-500/10"
              >
                <Trash2 className="w-3.5 h-3.5" />
                Xóa
              </button>
            </div>
          </div>
          {selected.preview_url &&
            (selected.kind === "video" ? (
              <VideoPlayer src={selected.preview_url} />
            ) : (
              // eslint-disable-next-line @next/next/no-img-element
              <img
                src={selected.preview_url}
                alt={selected.filename}
                className="max-h-[420px] rounded-lg border border-ink-800 object-contain mx-auto"
              />
            ))}
        </section>
      )}
    </div>
  );
}
