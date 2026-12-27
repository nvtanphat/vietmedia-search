"use client";

import { useEffect, useRef, useState } from "react";
import { ChevronDown, Film, Image as ImageIcon, Layers, Search as SearchIcon, Volume2, X } from "lucide-react";
import { AiAssistantPanel } from "@/components/AiAssistantPanel";
import { BrandHeader } from "@/components/BrandHeader";
import { getRegionBbox, ImageQueryAttachment, ImageQueryButton, type ImageQueryState } from "@/components/ImageQueryControls";
import { MediaCard } from "@/components/MediaCard";
import { MediaPreviewModal } from "@/components/MediaPreviewModal";
import { MomentStrip } from "@/components/MomentStrip";
import { api } from "@/lib/api";
import { useSession } from "@/lib/session-context";
import { useMediaPreviewModal } from "@/lib/use-citation-preview";
import type { AssetDetail, SearchResponse, SearchResultItem } from "@/lib/types";

type KindFilter = "" | "image" | "video" | "audio";
type SearchMode = "hybrid" | "dense" | "bm25";

function SearchBar(p: {
  query: string;
  loading: boolean;
  hasImage: boolean;
  onChange: (v: string) => void;
  onSubmit: (e: React.FormEvent) => void;
  onImgQuery: (v: ImageQueryState | null) => void;
  onError: (msg: string) => void;
}) {
  return (
    <form onSubmit={p.onSubmit} role="search" className="flex flex-wrap sm:flex-nowrap items-center gap-2 bg-surface-container border border-outline-variant rounded-lg px-4 py-2 focus-within:border-primary transition-colors duration-state-change">
      <SearchIcon className="w-4 h-4 text-on-surface-variant shrink-0" strokeWidth={1.75} />
      <input
        value={p.query} onChange={(e) => p.onChange(e.target.value)} aria-label="Tìm kiếm media"
        placeholder={p.hasImage ? "Mô tả thêm để kết hợp với ảnh tham chiếu..." : "Tìm theo ngữ nghĩa, chữ trong ảnh hoặc âm thanh..."}
        className="flex-1 min-w-0 bg-transparent border-0 font-body text-[0.9375rem] text-on-surface placeholder:text-on-surface-variant py-1"
      />
      {p.query && (
        <button type="button" onClick={() => p.onChange("")} aria-label="Xóa từ khóa" className="text-on-surface-variant hover:text-on-surface shrink-0">
          <X className="w-4 h-4" />
        </button>
      )}
      <ImageQueryButton onChange={p.onImgQuery} onError={p.onError} />
      <span className="hidden sm:inline-block h-5 w-px bg-outline-variant shrink-0" aria-hidden="true" />
      <button type="submit" disabled={p.loading} className="inline-flex items-center justify-center bg-primary text-on-primary rounded px-5 py-2 font-label text-[0.8125rem] font-medium hover:opacity-90 disabled:opacity-50 transition-opacity duration-state-change shrink-0">
        {p.loading ? "Đang tìm…" : "Tìm kiếm"}
      </button>
    </form>
  );
}

function FilterStrip(p: { targetKind: KindFilter; mode: SearchMode; onKind: (k: KindFilter) => void; onMode: (m: SearchMode) => void }) {
  const tabs: Array<{ id: KindFilter; label: string; icon?: typeof ImageIcon }> = [
    { id: "", label: "Tất cả" },
    { id: "image", label: "Ảnh", icon: ImageIcon },
    { id: "video", label: "Video", icon: Film },
    { id: "audio", label: "Âm thanh", icon: Volume2 },
  ];
  return (
    <div className="flex flex-wrap items-center justify-between gap-4 border-b border-outline-variant pt-1">
      <div role="tablist" aria-label="Bộ lọc loại media" className="flex items-center gap-6">
        {tabs.map(({ id, label, icon: Icon }) => {
          const active = p.targetKind === id;
          return (
            <button key={id || "all"} role="tab" type="button" aria-selected={active} onClick={() => p.onKind(id)} className={`inline-flex items-center gap-1.5 pb-2 border-b-2 font-label text-[13px] font-medium transition-colors duration-state-change ${active ? "border-primary text-on-surface" : "border-transparent text-on-surface-variant hover:text-on-surface"}`}>
              {Icon && <Icon className="w-3.5 h-3.5" strokeWidth={1.75} />}{label}
            </button>
          );
        })}
      </div>
      <div className="pb-1.5">
        <select value={p.mode} onChange={(e) => p.onMode(e.target.value as SearchMode)} aria-label="Chế độ truy xuất" className="bg-surface-container border border-outline-variant rounded px-3 py-1.5 font-label text-[0.75rem] font-medium text-on-surface hover:bg-surface-container-low focus:border-primary cursor-pointer">
          <option value="hybrid">Kết hợp</option>
          <option value="dense">Ngữ nghĩa</option>
          <option value="bm25">Từ khóa / OCR</option>
        </select>
      </div>
    </div>
  );
}

function LoadingShowcase() {
  return <div className="grid grid-cols-1 md:grid-cols-2 gap-6">{[0, 1].map((i) => <div key={i} className="space-y-2 animate-pulse"><div className="aspect-[4/3] rounded-lg bg-surface-container-high border border-outline-variant" /><div className="h-3.5 w-1/2 rounded-sm bg-surface-container-high" /></div>)}</div>;
}

function WorkspaceFooterPill() {
  const { workspaces, activeWs, changeWorkspace, openAuth, user } = useSession();
  const current = workspaces.find((w) => w.id === activeWs);
  if (!user) {
    return (
      <button type="button" onClick={openAuth} className="inline-flex items-center gap-2 bg-surface-container border border-outline-variant rounded px-3.5 py-2 font-label text-[12px] font-medium text-on-surface hover:bg-surface-container-low transition-colors duration-state-change">
        <Layers className="w-3.5 h-3.5 text-on-surface-variant" strokeWidth={1.75} />
        Chọn kho lưu trữ
      </button>
    );
  }
  if (workspaces.length <= 1) {
    return (
      <div className="inline-flex items-center gap-2 bg-surface-container border border-outline-variant rounded px-3.5 py-2 font-label text-[12px] font-medium text-on-surface">
        <Layers className="w-3.5 h-3.5 text-on-surface-variant" strokeWidth={1.75} />
        <span>{current?.name ?? "Kho demo"}</span>
      </div>
    );
  }
  return (
    <div className="relative inline-flex items-center">
      <Layers className="w-3.5 h-3.5 text-on-surface-variant pointer-events-none absolute left-3" strokeWidth={1.75} />
      <select
        value={activeWs}
        onChange={(e) => changeWorkspace(e.target.value)}
        aria-label="Chọn kho lưu trữ"
        className="appearance-none bg-surface-container border border-outline-variant rounded pl-8 pr-8 py-2 font-label text-[12px] font-medium text-on-surface hover:bg-surface-container-low focus:border-primary cursor-pointer"
      >
        {workspaces.map((ws) => <option key={ws.id} value={ws.id}>{ws.name}</option>)}
      </select>
      <ChevronDown className="w-3.5 h-3.5 text-on-surface-variant pointer-events-none absolute right-2.5" />
    </div>
  );
}

interface UnifiedItem {
  key: string;
  assetId: string;
  segmentId?: string | null;
  title: string;
  kind: AssetDetail["kind"];
  thumbnailUrl: string | null;
  startMs?: number | null;
  endMs?: number | null;
  durationMs?: number | null;
  snippet?: string | null;
  matchedModality?: string | null;
  bbox?: number[] | null;
}

function toUnifiedFromResults(resp: SearchResponse): UnifiedItem[] {
  return resp.results.map((h: SearchResultItem) => ({
    key: `${h.asset_id}-${h.segment_id ?? "root"}`, assetId: h.asset_id, segmentId: h.segment_id, title: h.filename, kind: h.kind,
    thumbnailUrl: h.thumbnail_url, startMs: h.start_ms, endMs: h.end_ms, snippet: h.snippet, matchedModality: h.matched_modality, bbox: h.bbox,
  }));
}

function assetSegFields(seg: AssetDetail["segments"][number] | undefined, fallbackUrl: string | null) {
  if (!seg) return { segmentId: null, thumbnailUrl: fallbackUrl, startMs: null, endMs: null, bbox: null };
  return { segmentId: seg.id, thumbnailUrl: seg.thumbnail_url || fallbackUrl, startMs: seg.start_ms, endMs: seg.end_ms, bbox: seg.bbox ?? null };
}

function toUnifiedFromAssets(assets: AssetDetail[]): UnifiedItem[] {
  return assets.map((a) => ({
    key: a.id, assetId: a.id, title: a.filename, kind: a.kind, durationMs: a.duration_ms,
    ...assetSegFields(a.segments[0], a.preview_url),
  }));
}

async function runExploreQuery(activeWs: string, query: string, imgQuery: ImageQueryState | null, targetKind: KindFilter, mode: SearchMode, signal: AbortSignal) {
  return api.search({
    workspace_id: activeWs, query: query.trim() || undefined, query_image_b64: imgQuery?.b64,
    query_bbox: imgQuery ? getRegionBbox(imgQuery.regionId) : undefined, target_kind: targetKind || null, top_k: 12, mode,
  }, signal);
}

function useInitialAssetList(activeWs: string, targetKind: KindFilter, setError: (m: string | null) => void, onReset: () => void) {
  const [initialAssets, setInitialAssets] = useState<AssetDetail[]>([]);
  const listSeqRef = useRef(0);
  useEffect(() => {
    onReset();
    const seq = listSeqRef.current + 1;
    listSeqRef.current = seq;
    if (!activeWs) { setInitialAssets([]); return; }
    api.listAssets(activeWs, targetKind || undefined)
      .then((r) => { if (listSeqRef.current === seq) setInitialAssets(r.items.slice(0, 12)); })
      .catch(() => { if (listSeqRef.current === seq) setError("Không tải được danh sách media."); });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [activeWs, targetKind]);
  return { initialAssets, setInitialAssets };
}

function useDeleteAssetAction(
  activeWs: string,
  removeSelectedMedia: (id: string) => void,
  setInitialAssets: React.Dispatch<React.SetStateAction<AssetDetail[]>>,
  setResp: React.Dispatch<React.SetStateAction<SearchResponse | null>>,
  setError: (m: string | null) => void,
) {
  return async (id: string) => {
    if (!activeWs) return;
    try {
      await api.deleteAsset(activeWs, id);
      removeSelectedMedia(id);
      setInitialAssets((p) => p.filter((a) => a.id !== id));
      setResp((p) => (p ? { ...p, results: p.results.filter((r) => r.asset_id !== id) } : null));
    } catch (err) { setError(err instanceof Error ? err.message : "Xóa media thất bại."); }
  };
}

async function runAbortableSearch(
  activeWs: string, query: string, imgQuery: ImageQueryState | null, targetKind: KindFilter, mode: SearchMode,
  ctrl: AbortController, isCurrent: () => boolean,
  setResp: (r: SearchResponse | null) => void, setError: (m: string | null) => void, setLoading: (v: boolean) => void,
) {
  setLoading(true); setError(null);
  try {
    const next = await runExploreQuery(activeWs, query, imgQuery, targetKind, mode, ctrl.signal);
    if (isCurrent()) setResp(next);
  } catch (err) {
    if (isCurrent() && !(err instanceof DOMException && err.name === "AbortError")) setError(err instanceof Error ? err.message : "Tìm kiếm thất bại.");
  } finally { if (isCurrent()) setLoading(false); }
}

function useExploreSearch(activeWs: string, openAuth: () => void, removeSelectedMedia: (id: string) => void) {
  const [query, setQuery] = useState("");
  const [imgQuery, setImgQuery] = useState<ImageQueryState | null>(null);
  const [targetKind, setTargetKind] = useState<KindFilter>("");
  const [mode, setMode] = useState<SearchMode>("hybrid");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [resp, setResp] = useState<SearchResponse | null>(null);
  const searchSeqRef = useRef(0);
  const abortRef = useRef<AbortController | null>(null);
  const { initialAssets, setInitialAssets } = useInitialAssetList(activeWs, targetKind, setError, () => { searchSeqRef.current += 1; abortRef.current?.abort(); setResp(null); setError(null); });
  useEffect(() => () => { abortRef.current?.abort(); }, []);
  const deleteAsset = useDeleteAssetAction(activeWs, removeSelectedMedia, setInitialAssets, setResp, setError);
  const runSearch = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!activeWs) { openAuth(); return; }
    abortRef.current?.abort();
    if (!query.trim() && !imgQuery) { searchSeqRef.current += 1; setResp(null); return; }
    const ctrl = new AbortController(), seq = ++searchSeqRef.current;
    abortRef.current = ctrl;
    await runAbortableSearch(activeWs, query, imgQuery, targetKind, mode, ctrl, () => searchSeqRef.current === seq, setResp, setError, setLoading);
  };
  return { query, setQuery, imgQuery, setImgQuery, targetKind, setTargetKind, mode, setMode: (m: SearchMode) => { searchSeqRef.current += 1; abortRef.current?.abort(); setMode(m); setResp(null); }, loading, error, setError, resp, initialAssets, runSearch, deleteAsset };
}

function PrimaryShowcase(p: { loading: boolean; hasResp: boolean; items: UnifiedItem[]; selectedIds: Set<string>; onOpen: (i: UnifiedItem) => void; onToggle: (i: UnifiedItem) => void; onDelete: (id: string) => void }) {
  if (p.loading) return <LoadingShowcase />;
  if (p.items.length === 0) return <div className="border border-outline-variant rounded-lg p-12 text-center bg-surface-container font-body text-[14px] text-on-surface-variant">{p.hasResp ? "Không tìm thấy media phù hợp với truy vấn hiện tại." : "Đăng nhập và tải lên ảnh, video hoặc âm thanh để bắt đầu tìm kiếm."}</div>;
  return <div className="grid grid-cols-1 md:grid-cols-2 gap-6 items-stretch">{p.items.map((it) => <MediaCard key={it.key} title={it.title} kind={it.kind} thumbnailUrl={it.thumbnailUrl} startMs={it.startMs} endMs={it.endMs} durationMs={it.durationMs} snippet={it.snippet} matchedModality={it.matchedModality} selected={p.selectedIds.has(it.assetId)} onClick={() => p.onOpen(it)} onToggleSelect={() => p.onToggle(it)} onDelete={() => p.onDelete(it.assetId)} />)}</div>;
}

function OtherResultsFooter({ items, resp, selectedIds, onOpen, onToggle }: { items: UnifiedItem[]; resp: SearchResponse | null; selectedIds: Set<string>; onOpen: (i: UnifiedItem) => void; onToggle: (i: UnifiedItem) => void }) {
  return (
    <footer className="flex flex-wrap items-end justify-between gap-6 pt-2">
      <WorkspaceFooterPill />
      {items.length > 0 && (
        <section aria-label="Kết quả khác" className="flex-1 min-w-[260px] max-w-2xl flex flex-col gap-1.5">
          <div className="flex items-baseline justify-between gap-3">
            <h2 className="font-headline text-[1rem] font-semibold text-on-background">Kết quả khác</h2>
            {resp && <span className="font-mono text-[11px] text-on-surface-variant">{resp.results.length} kết quả · {resp.latency_ms.total.toFixed(0)} ms</span>}
          </div>
          <div className="grid grid-cols-2 sm:grid-cols-4 md:grid-cols-5 gap-3">
            {items.map((it) => (
              <MediaCard key={it.key} title={it.title} kind={it.kind} thumbnailUrl={it.thumbnailUrl} startMs={it.startMs} endMs={it.endMs} durationMs={it.durationMs} compact selected={selectedIds.has(it.assetId)} onClick={() => onOpen(it)} onToggleSelect={() => onToggle(it)} />
            ))}
          </div>
        </section>
      )}
    </footer>
  );
}

export default function SearchPage() {
  const { activeWs, selectedMedia, toggleSelectedMedia, removeSelectedMedia, openAuth } = useSession();
  const preview = useMediaPreviewModal(activeWs);
  const s = useExploreSearch(activeWs, openAuth, removeSelectedMedia);
  const selectedIds = new Set(selectedMedia.map((m) => m.asset_id));
  const items = s.resp ? toUnifiedFromResults(s.resp) : toUnifiedFromAssets(s.initialAssets);
  const thumbMap = Object.fromEntries(items.map((it) => [it.assetId, it.thumbnailUrl]));
  const openItem = (it: UnifiedItem) => void preview.openAsset({ assetId: it.assetId, title: it.title, kind: it.kind, startMs: it.startMs, endMs: it.endMs, bbox: it.bbox });
  const toggleItem = (it: UnifiedItem) => toggleSelectedMedia({ asset_id: it.assetId, segment_id: it.segmentId, filename: it.title, kind: it.kind, thumbnail_url: it.thumbnailUrl, start_ms: it.startMs, end_ms: it.endMs, bbox: it.bbox });

  return (
    <div className="min-h-screen grid grid-cols-1 lg:grid-cols-[1fr_22.5rem] xl:grid-cols-[1fr_23.75rem] bg-background">
      <div className="flex flex-col justify-between px-4 py-4 lg:px-8 lg:py-4 gap-6 min-w-0">
        <div className="flex flex-col gap-4">
          <BrandHeader />
          <SearchBar query={s.query} loading={s.loading} hasImage={Boolean(s.imgQuery)} onChange={s.setQuery} onSubmit={s.runSearch} onImgQuery={s.setImgQuery} onError={s.setError} />
          <ImageQueryAttachment value={s.imgQuery} onChange={s.setImgQuery} />
          <FilterStrip targetKind={s.targetKind} mode={s.mode} onKind={s.setTargetKind} onMode={s.setMode} />
          {s.error && <div className="rounded border border-error/40 bg-surface-container px-4 py-3 font-body text-[13px] text-error">{s.error}</div>}
          {s.resp?.degraded && <div className="rounded border border-outline-variant bg-surface-container-low px-4 py-2 font-body text-[12px] text-on-surface-variant">Chế độ dự phòng: {s.resp.degraded_reason || "một nhánh truy xuất tạm thời không khả dụng"}.</div>}
          <MomentStrip moments={s.resp?.moments ?? []} titleForAsset={(aid) => items.find((it) => it.assetId === aid)?.title || aid} onSelect={(m) => void preview.openAsset({ assetId: m.asset_id, title: items.find((it) => it.assetId === m.asset_id)?.title || m.asset_id, kind: "video", startMs: m.start_ms, endMs: m.end_ms })} />
          <section aria-label="Kết quả media chính" className="pt-1">
            <PrimaryShowcase loading={s.loading} hasResp={Boolean(s.resp)} items={items.slice(0, 2)} selectedIds={selectedIds} onOpen={openItem} onToggle={toggleItem} onDelete={(id) => void s.deleteAsset(id)} />
          </section>
        </div>
        <OtherResultsFooter items={items.slice(2)} resp={s.resp} selectedIds={selectedIds} onOpen={openItem} onToggle={toggleItem} />
      </div>
      <AiAssistantPanel className="lg:sticky lg:top-0 lg:h-screen" thumbnailMap={thumbMap} onSelectCitation={preview.openCitation} />
      <MediaPreviewModal target={preview.target} onClose={preview.close} />
    </div>
  );
}
