"use client";

import { useEffect, useRef, useState } from "react";
import { ChevronDown, Film, Image as ImageIcon, Layers, Search as SearchIcon, Volume2, X } from "lucide-react";
import { AiAssistantPanel } from "@/components/AiAssistantPanel";
import { BrandHeader } from "@/components/BrandHeader";
import { getRegionBbox, ImageQueryAttachment, ImageQueryButton, type ImageQueryState } from "@/components/ImageQueryControls";
import { MediaCard } from "@/components/MediaCard";
import { MediaPreviewModal } from "@/components/MediaPreviewModal";
import { MomentStrip } from "@/components/MomentStrip";
import { api, inferenceError } from "@/lib/api";
import { assetEvidence, evidenceKey } from "@/lib/evidence";
import { useSession } from "@/lib/session-context";
import { useMediaPreviewModal } from "@/lib/use-citation-preview";
import type { AssetDetail, SearchResponse, MediaEvidence } from "@/lib/types";

type KindFilter = "" | "image" | "video" | "audio";
type SearchMode = "hybrid" | "dense" | "bm25";

function SearchBar(p: {
  query: string;
  loading: boolean;
  hasImage: boolean;
  onCancel: () => void;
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
      <button type={p.loading ? "button" : "submit"} onClick={p.loading ? (e) => { e.preventDefault(); p.onCancel(); } : undefined} className="inline-flex items-center justify-center bg-primary text-on-primary rounded px-5 py-2 font-label text-[0.8125rem] font-medium hover:opacity-90 disabled:opacity-50 transition-opacity duration-state-change shrink-0">
        {p.loading ? "Hủy tìm" : "Tìm kiếm"}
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

async function runExploreQuery(activeWs: string, query: string, imgQuery: ImageQueryState | null, targetKind: KindFilter, mode: SearchMode, signal: AbortSignal) {
  return api.search({
    rerank_moments: targetKind === "video" && mode !== "bm25" && Boolean(query.trim()),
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
      setResp((p) => (p ? { ...p, moments: p.moments?.filter((m) => m.asset_id !== id), results: p.results.filter((r) => r.asset_id !== id) } : null));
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
    if (isCurrent() && !(err instanceof DOMException && err.name === "AbortError")) setError(inferenceError(err, "Tìm kiếm thất bại."));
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
  const cancel = () => {
    searchSeqRef.current += 1;
    abortRef.current?.abort();
    setLoading(false); setResp(null); setError(null);
  };
  const { initialAssets, setInitialAssets } = useInitialAssetList(activeWs, targetKind, setError, cancel);
  useEffect(() => () => { abortRef.current?.abort(); }, []);
  const deleteAsset = useDeleteAssetAction(activeWs, removeSelectedMedia, setInitialAssets, setResp, setError);
  const runSearch = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!activeWs) { openAuth(); return; }
    cancel();
    if (!query.trim() && !imgQuery) return;
    const ctrl = new AbortController(), seq = ++searchSeqRef.current;
    abortRef.current = ctrl;
    await runAbortableSearch(activeWs, query, imgQuery, targetKind, mode, ctrl, () => searchSeqRef.current === seq, setResp, setError, setLoading);
  };
  return { query, setQuery, imgQuery, setImgQuery, targetKind, setTargetKind, mode, setMode: (m: SearchMode) => { cancel(); setMode(m); }, cancel, loading, error, setError, resp, initialAssets, runSearch, deleteAsset };
}

function PrimaryShowcase(p: { loading: boolean; hasResp: boolean; items: MediaEvidence[]; selectedIds: Set<string>; onOpen: (i: MediaEvidence) => void; onToggle: (i: MediaEvidence) => void; onDelete: (id: string) => void }) {
  if (p.loading) return <LoadingShowcase />;
  if (p.items.length === 0) return <div className="border border-outline-variant rounded-lg p-12 text-center bg-surface-container font-body text-[14px] text-on-surface-variant">{p.hasResp ? "Không tìm thấy media phù hợp với truy vấn hiện tại." : "Đăng nhập và tải lên ảnh, video hoặc âm thanh để bắt đầu tìm kiếm."}</div>;
  return <div className="grid grid-cols-1 md:grid-cols-2 gap-6 items-stretch">{p.items.map((it) => <MediaCard key={evidenceKey(it)} title={it.filename} kind={it.kind} thumbnailUrl={it.thumbnail_url} startMs={it.start_ms} endMs={it.end_ms} durationMs={it.duration_ms} snippet={it.snippet} matchedModality={it.matched_modality} selected={p.selectedIds.has(evidenceKey(it))} onClick={() => p.onOpen(it)} onToggleSelect={() => p.onToggle(it)} onDelete={() => p.onDelete(it.asset_id)} />)}</div>;
}

function OtherResultsFooter({ items, resp, selectedIds, onOpen, onToggle }: { items: MediaEvidence[]; resp: SearchResponse | null; selectedIds: Set<string>; onOpen: (i: MediaEvidence) => void; onToggle: (i: MediaEvidence) => void }) {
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
              <MediaCard key={evidenceKey(it)} title={it.filename} kind={it.kind} thumbnailUrl={it.thumbnail_url} startMs={it.start_ms} endMs={it.end_ms} durationMs={it.duration_ms} compact selected={selectedIds.has(evidenceKey(it))} onClick={() => onOpen(it)} onToggleSelect={() => onToggle(it)} />
            ))}
          </div>
        </section>
      )}
    </footer>
  );
}

function SearchStatus({ response, loading }: { response: SearchResponse | null; loading: boolean }) {
  if (loading) return <p role="status" className="font-body text-xs text-on-surface-variant">Đang tìm kiếm trong kho media…</p>;
  if (!response?.degraded) return null;
  const reason = response.degraded_reason;
  return (
    <div role="status" className="rounded border border-outline-variant bg-surface-container-low px-4 py-2 font-body text-[12px] text-on-surface-variant">
      {reason?.startsWith("moment_") ? "Không đủ dữ liệu để xác minh một số đoạn video." : "Một nhánh truy xuất tạm thời không khả dụng."} ({reason})
    </div>
  );
}

export default function SearchPage() {
  const { activeWs, selectedMedia, toggleSelectedMedia, removeSelectedMedia, openAuth } = useSession();
  const preview = useMediaPreviewModal(activeWs);
  const s = useExploreSearch(activeWs, openAuth, removeSelectedMedia);
  const selectedIds = new Set(selectedMedia.map(evidenceKey));
  const items: MediaEvidence[] = s.resp?.results ?? s.initialAssets.map(assetEvidence);
  const thumbMap = Object.fromEntries(items.map((it) => [evidenceKey(it), it.thumbnail_url]));

  return (
    <div className="min-h-screen grid grid-cols-1 lg:grid-cols-[1fr_22.5rem] xl:grid-cols-[1fr_23.75rem] bg-background">
      <div className="flex flex-col justify-between px-4 py-4 lg:px-8 lg:py-4 gap-6 min-w-0">
        <div className="flex flex-col gap-4">
          <BrandHeader />
          <SearchBar query={s.query} loading={s.loading} hasImage={Boolean(s.imgQuery)} onChange={s.setQuery} onSubmit={s.runSearch} onCancel={s.cancel} onImgQuery={s.setImgQuery} onError={s.setError} />
          <ImageQueryAttachment value={s.imgQuery} onChange={s.setImgQuery} />
          <FilterStrip targetKind={s.targetKind} mode={s.mode} onKind={s.setTargetKind} onMode={s.setMode} />
          {s.error && <div className="rounded border border-error/40 bg-surface-container px-4 py-3 font-body text-[13px] text-error">{s.error}</div>}
          <SearchStatus response={s.resp} loading={s.loading} />
          <MomentStrip moments={s.resp?.moments ?? []} items={items} onOpen={preview.openAsset} />
          <section aria-label="Kết quả media chính" className="pt-1">
            <PrimaryShowcase loading={s.loading} hasResp={Boolean(s.resp)} items={items.slice(0, 2)} selectedIds={selectedIds} onOpen={preview.openAsset} onToggle={toggleSelectedMedia} onDelete={(id) => void s.deleteAsset(id)} />
          </section>
        </div>
        <OtherResultsFooter items={s.loading ? [] : items.slice(2)} resp={s.resp} selectedIds={selectedIds} onOpen={preview.openAsset} onToggle={toggleSelectedMedia} />
      </div>
      <AiAssistantPanel className="lg:sticky lg:top-0 lg:h-screen" thumbnailMap={thumbMap} onSelectCitation={preview.openCitation} />
      <MediaPreviewModal target={preview.target} onClose={preview.close} />
    </div>
  );
}
