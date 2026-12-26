"use client";

import { useEffect, useState } from "react";
import { ChevronRight, Film, Home, Image as ImageIcon, Search as SearchIcon, Volume2, X } from "lucide-react";
import { AiAssistantPanel } from "@/components/AiAssistantPanel";
import { getRegionBbox, ImageQueryControls, type ImageQueryState } from "@/components/ImageQueryControls";
import { MediaCard } from "@/components/MediaCard";
import { MediaPreviewModal } from "@/components/MediaPreviewModal";
import { api } from "@/lib/api";
import { useSession } from "@/lib/session-context";
import { useMediaPreviewModal } from "@/lib/use-citation-preview";
import type { AssetDetail, SearchResponse, SearchResultItem } from "@/lib/types";

type KindFilter = "" | "image" | "video" | "audio";
type SearchMode = "hybrid" | "dense" | "bm25";

function Breadcrumb({ label }: { label: string }) {
  return (
    <div className="flex items-center gap-1.5 text-xs text-ink-500">
      <Home className="w-3.5 h-3.5" />
      <ChevronRight className="w-3.5 h-3.5" />
      <span className="font-medium text-ink-700">{label}</span>
    </div>
  );
}

function SearchBar(p: { query: string; loading: boolean; hasImage: boolean; onChange: (v: string) => void; onSubmit: (e: React.FormEvent) => void }) {
  return (
    <form onSubmit={p.onSubmit} className="flex flex-col sm:flex-row gap-2.5">
      <div className="relative flex-1">
        <SearchIcon className="w-4 h-4 text-ink-500 absolute left-3.5 top-1/2 -translate-y-1/2" />
        <input
          value={p.query}
          onChange={(e) => p.onChange(e.target.value)}
          placeholder={p.hasImage ? "Tùy chọn: mô tả thêm để kết hợp với ảnh tham chiếu…" : "Tìm kiếm theo ngữ nghĩa, chữ trong ảnh hoặc âm thanh…"}
          className="w-full pl-10 pr-9 py-2 rounded-lg bg-white border border-canvas-300 text-sm text-ink-950 shadow-sm focus:outline-none focus:border-brand-600"
        />
        {p.query && (
          <button type="button" onClick={() => p.onChange("")} aria-label="Xóa từ khóa" className="absolute right-3 top-1/2 -translate-y-1/2 text-ink-500 hover:text-ink-900">
            <X className="w-4 h-4" />
          </button>
        )}
      </div>
      <button type="submit" disabled={p.loading} className="px-5 py-2 rounded-lg bg-brand-600 text-white font-semibold text-sm hover:bg-brand-700 disabled:opacity-50 transition shrink-0 shadow-sm">
        {p.loading ? "Đang tìm…" : "Tìm kiếm"}
      </button>
    </form>
  );
}

function FilterRow(p: {
  targetKind: KindFilter;
  mode: SearchMode;
  imgQuery: ImageQueryState | null;
  onKind: (k: KindFilter) => void;
  onMode: (m: SearchMode) => void;
  onImgQuery: (v: ImageQueryState | null) => void;
  onError: (msg: string) => void;
}) {
  const pillCls = (active: boolean) =>
    active ? "bg-brand-600 text-white border-brand-600" : "bg-white text-ink-700 border-canvas-300 hover:bg-canvas-100";
  return (
    <div className="space-y-2.5">
      <div className="flex flex-wrap items-center justify-between gap-2.5">
        <div className="flex flex-wrap items-center gap-2 text-xs font-medium">
          <button type="button" onClick={() => p.onKind("")} className={`px-3.5 py-1.5 rounded-lg border transition ${pillCls(p.targetKind === "")}`}>Tất cả</button>
          <button type="button" onClick={() => p.onKind("image")} className={`inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-lg border transition ${pillCls(p.targetKind === "image")}`}>
            <ImageIcon className="w-3.5 h-3.5" />Hình ảnh
          </button>
          <button type="button" onClick={() => p.onKind("video")} className={`inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-lg border transition ${pillCls(p.targetKind === "video")}`}>
            <Film className="w-3.5 h-3.5" />Video
          </button>
          <button type="button" onClick={() => p.onKind("audio")} className={`inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-lg border transition ${pillCls(p.targetKind === "audio")}`}>
            <Volume2 className="w-3.5 h-3.5" />Âm thanh
          </button>
        </div>
        <select value={p.mode} onChange={(e) => p.onMode(e.target.value as SearchMode)} className="rounded-lg bg-white border border-canvas-300 px-3 py-1.5 text-xs font-medium text-ink-700 focus:outline-none focus:border-brand-600">
          <option value="hybrid">Kết hợp (Dense + BM25)</option>
          <option value="dense">Ngữ nghĩa (SigLIP 2)</option>
          <option value="bm25">Chữ / Lời thoại (BM25)</option>
        </select>
      </div>
      <ImageQueryControls value={p.imgQuery} onChange={p.onImgQuery} onError={p.onError} />
    </div>
  );
}

function LoadingGrid() {
  return (
    <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-3.5">
      {[0, 1, 2, 3, 4, 5].map((i) => (
        <div key={i} className="rounded-lg border border-canvas-300 bg-white overflow-hidden animate-pulse">
          <div className="aspect-[4/3] bg-canvas-200" />
          <div className="p-3"><div className="h-3.5 w-2/3 rounded bg-canvas-200" /></div>
        </div>
      ))}
    </div>
  );
}

function SearchResultsCards(p: {
  resp: SearchResponse;
  selectedIds: Set<string>;
  onOpenHit: (h: SearchResultItem) => void;
  onToggleHit: (h: SearchResultItem) => void;
  onDeleteId: (id: string) => void;
}) {
  if (p.resp.results.length === 0) {
    return <div className="rounded-lg border border-canvas-300 bg-canvas-100 p-10 text-center text-sm text-ink-500">Không tìm thấy media phù hợp với truy vấn hiện tại.</div>;
  }
  return (
    <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-3.5">
      {p.resp.results.map((hit) => (
        <MediaCard
          key={`${hit.asset_id}-${hit.segment_id ?? "root"}`}
          title={hit.filename} kind={hit.kind} thumbnailUrl={hit.thumbnail_url} startMs={hit.start_ms} endMs={hit.end_ms}
          snippet={hit.snippet} matchedModality={hit.matched_modality}
          selected={p.selectedIds.has(hit.asset_id)} onClick={() => p.onOpenHit(hit)} onToggleSelect={() => p.onToggleHit(hit)} onDelete={() => p.onDeleteId(hit.asset_id)}
        />
      ))}
    </div>
  );
}

function ExploreGrid(p: {
  loading: boolean;
  resp: SearchResponse | null;
  initialAssets: AssetDetail[];
  selectedIds: Set<string>;
  onOpenHit: (h: SearchResultItem) => void;
  onOpenAsset: (a: AssetDetail) => void;
  onToggleHit: (h: SearchResultItem) => void;
  onToggleAsset: (a: AssetDetail) => void;
  onDeleteId: (id: string) => void;
}) {
  if (p.loading) return <LoadingGrid />;
  if (p.resp) return <SearchResultsCards resp={p.resp} selectedIds={p.selectedIds} onOpenHit={p.onOpenHit} onToggleHit={p.onToggleHit} onDeleteId={p.onDeleteId} />;
  if (p.initialAssets.length === 0) {
    return <div className="rounded-lg border border-canvas-300 bg-canvas-100 p-10 text-center text-sm text-ink-500">Đăng nhập và tải lên ảnh, video hoặc âm thanh để bắt đầu tìm kiếm.</div>;
  }
  return (
    <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-3.5">
      {p.initialAssets.map((a) => (
        <MediaCard
          key={a.id} title={a.filename} kind={a.kind} durationMs={a.duration_ms} thumbnailUrl={a.segments[0]?.thumbnail_url || a.preview_url}
          selected={p.selectedIds.has(a.id)} onClick={() => p.onOpenAsset(a)} onToggleSelect={() => p.onToggleAsset(a)} onDelete={() => p.onDeleteId(a.id)}
        />
      ))}
    </div>
  );
}

function buildSearchBody(ws: string, q: string, img: ImageQueryState | null, kind: KindFilter, mode: SearchMode) {
  return {
    workspace_id: ws,
    query: q.trim() || undefined,
    query_image_b64: img?.b64,
    query_bbox: img ? getRegionBbox(img.regionId) : undefined,
    target_kind: kind || null,
    top_k: 12,
    mode,
  };
}

function useExploreSearch(activeWs: string, openAuth: () => void, removeSelectedMedia: (id: string) => void) {
  const [query, setQuery] = useState("");
  const [imgQuery, setImgQuery] = useState<ImageQueryState | null>(null);
  const [targetKind, setTargetKind] = useState<KindFilter>("");
  const [mode, setMode] = useState<SearchMode>("hybrid");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [resp, setResp] = useState<SearchResponse | null>(null);
  const [initialAssets, setInitialAssets] = useState<AssetDetail[]>([]);

  useEffect(() => {
    if (!activeWs) { setInitialAssets([]); return; }
    api.listAssets(activeWs, targetKind || undefined).then((r) => setInitialAssets(r.items.slice(0, 8))).catch(() => undefined);
  }, [activeWs, targetKind]);

  const runSearch = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!activeWs) { openAuth(); return; }
    if (!query.trim() && !imgQuery) { setResp(null); return; }
    setLoading(true); setError(null);
    try { setResp(await api.search(buildSearchBody(activeWs, query, imgQuery, targetKind, mode))); }
    catch (err) { setError(err instanceof Error ? err.message : "Tìm kiếm thất bại."); }
    finally { setLoading(false); }
  };

  const deleteAsset = async (id: string) => {
    if (!activeWs) return;
    try {
      await api.deleteAsset(activeWs, id);
      removeSelectedMedia(id);
      setInitialAssets((prev) => prev.filter((a) => a.id !== id));
      setResp((prev) => (prev ? { ...prev, results: prev.results.filter((r) => r.asset_id !== id) } : null));
    } catch (err) { setError(err instanceof Error ? err.message : "Xóa media thất bại."); }
  };

  return { query, setQuery, imgQuery, setImgQuery, targetKind, setTargetKind, mode, setMode, loading, error, setError, resp, initialAssets, runSearch, deleteAsset };
}

export default function SearchPage() {
  const { activeWs, selectedMedia, toggleSelectedMedia, removeSelectedMedia, openAuth } = useSession();
  const preview = useMediaPreviewModal(activeWs);
  const s = useExploreSearch(activeWs, openAuth, removeSelectedMedia);
  const selectedIds = new Set(selectedMedia.map((m) => m.asset_id));
  const thumbMap: Record<string, string | null> = {};
  s.initialAssets.forEach((a) => { thumbMap[a.id] = a.segments[0]?.thumbnail_url || a.preview_url; });
  s.resp?.results.forEach((r) => { thumbMap[r.asset_id] = r.thumbnail_url; });

  return (
    <div className="flex-1 flex flex-col xl:flex-row min-w-0">
      <div className="flex-1 min-w-0 px-6 md:px-8 py-6 space-y-5">
        <Breadcrumb label="Khám phá" />
        <h1 className="text-2xl font-bold tracking-tight text-ink-950">Tìm kiếm đa phương thức</h1>
        <SearchBar query={s.query} loading={s.loading} hasImage={Boolean(s.imgQuery)} onChange={s.setQuery} onSubmit={s.runSearch} />
        <FilterRow targetKind={s.targetKind} mode={s.mode} imgQuery={s.imgQuery} onKind={s.setTargetKind} onMode={s.setMode} onImgQuery={s.setImgQuery} onError={s.setError} />
        {s.error && <div className="rounded-xl border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-700">{s.error}</div>}
        {s.resp?.degraded && (
          <div className="rounded-xl border border-amber-200 bg-amber-50 px-4 py-2.5 text-xs text-amber-800">
            Chế độ dự phòng: {s.resp.degraded_reason || "một nhánh truy xuất tạm thời không khả dụng"}.
          </div>
        )}
        <div className="flex items-center justify-between pt-1">
          <h2 className="text-base font-bold text-ink-950">{s.resp ? "Kết quả tìm kiếm" : "Media trong thư viện"}</h2>
          {s.resp && <span className="text-xs text-ink-500">{s.resp.results.length} kết quả · {s.resp.latency_ms.total.toFixed(0)} ms</span>}
        </div>
        <ExploreGrid
          loading={s.loading} resp={s.resp} initialAssets={s.initialAssets} selectedIds={selectedIds}
          onOpenHit={(h) => void preview.openAsset({ assetId: h.asset_id, title: h.filename, kind: h.kind, startMs: h.start_ms, endMs: h.end_ms, bbox: h.bbox })}
          onOpenAsset={(a) => void preview.openAsset({ assetId: a.id, title: a.filename, kind: a.kind })}
          onToggleHit={(h) => toggleSelectedMedia({ asset_id: h.asset_id, filename: h.filename, kind: h.kind, thumbnail_url: h.thumbnail_url, start_ms: h.start_ms, end_ms: h.end_ms })}
          onToggleAsset={(a) => toggleSelectedMedia({ asset_id: a.id, filename: a.filename, kind: a.kind, thumbnail_url: a.segments[0]?.thumbnail_url || a.preview_url })}
          onDeleteId={(id) => void s.deleteAsset(id)}
        />
      </div>
      <AiAssistantPanel className="w-full xl:w-[350px] shrink-0 xl:sticky xl:top-0 xl:h-screen" thumbnailMap={thumbMap} onSelectCitation={preview.openCitation} />
      <MediaPreviewModal target={preview.target} onClose={preview.close} />
    </div>
  );
}
