"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";
import { useCallback, useEffect, useState } from "react";
import { ArrowRight, RefreshCw, Search as SearchIcon, Trash2, Upload } from "lucide-react";
import { BrandHeader } from "@/components/BrandHeader";
import { MediaCard } from "@/components/MediaCard";
import { MediaPreview } from "@/components/MediaPreview";
import { api } from "@/lib/api";
import { formatBytes } from "@/lib/hash";
import { formatShortDateVi } from "@/lib/qa-history";
import { useSession } from "@/lib/session-context";
import type { AssetDetail } from "@/lib/types";

function LibrarySearchBar({ query, onChange }: { query: string; onChange: (v: string) => void }) {
  return (
    <div className="flex flex-wrap sm:flex-nowrap items-center gap-2 bg-surface-container border border-outline-variant rounded-lg px-4 py-2 focus-within:border-primary transition-colors duration-state-change">
      <SearchIcon className="w-4 h-4 text-on-surface-variant shrink-0" strokeWidth={1.75} />
      <input
        value={query}
        onChange={(e) => onChange(e.target.value)}
        aria-label="Lọc tệp trong thư mục"
        placeholder="Tìm theo tên tệp hoặc định dạng..."
        className="flex-1 min-w-0 bg-transparent border-0 font-body text-[15px] text-on-surface placeholder:text-on-surface-variant py-1"
      />
      <Link
        href="/upload"
        className="inline-flex items-center gap-1.5 bg-primary text-on-primary rounded px-5 py-2 font-label text-[13px] font-medium hover:opacity-90 transition-opacity duration-state-change shrink-0"
      >
        <Upload className="w-3.5 h-3.5" strokeWidth={1.75} />
        Tải media mới
      </Link>
    </div>
  );
}

function KindTabs({ kindFilter, count, onChange, onRefresh }: { kindFilter: string; count: number; onChange: (v: string) => void; onRefresh: () => void }) {
  const tabs = [
    { id: "", label: "Tất cả kho" },
    { id: "image", label: "Ảnh" },
    { id: "video", label: "Video" },
    { id: "audio", label: "Âm thanh" },
  ];
  return (
    <div className="flex flex-wrap items-center justify-between gap-4 border-b border-outline-variant pt-1">
      <div role="tablist" aria-label="Phân loại tài nguyên" className="flex items-center gap-6">
        {tabs.map((t) => {
          const active = kindFilter === t.id;
          return (
            <button
              key={t.id || "all"}
              role="tab"
              type="button"
              aria-selected={active}
              onClick={() => onChange(t.id)}
              className={`pb-2 border-b-2 font-label text-[13px] font-medium transition-colors duration-state-change ${active ? "border-primary text-on-surface" : "border-transparent text-on-surface-variant hover:text-on-surface"}`}
            >
              {t.label}
            </button>
          );
        })}
      </div>
      <div className="flex items-center gap-3 pb-1.5">
        <button type="button" onClick={onRefresh} aria-label="Làm mới thư viện" className="text-on-surface-variant hover:text-on-surface">
          <RefreshCw className="w-3.5 h-3.5" strokeWidth={1.75} />
        </button>
        <span className="font-label text-[12px] text-on-surface-variant">{count} tệp media</span>
      </div>
    </div>
  );
}

function InspectorMeta({ asset }: { asset: AssetDetail }) {
  const rows = [
    ["Định dạng", asset.mime, true],
    ["Dung lượng", formatBytes(asset.bytes), false],
    ["Ngày cập nhật", formatShortDateVi(asset.updated_at), false],
    ["Âm thanh", asset.has_audio ? "Có kênh audio" : "Không có audio", false],
  ] as const;
  return (
    <dl className="divide-y divide-outline-variant border-t border-b border-outline-variant text-[13px]">
      {rows.map(([label, val, mono]) => (
        <div key={label} className="py-2.5 flex items-center justify-between gap-3">
          <dt className="font-label text-on-surface-variant">{label}</dt>
          <dd className={mono ? "font-mono text-[12px] text-on-surface truncate" : "font-body text-on-surface tabular-nums"}>{val}</dd>
        </div>
      ))}
    </dl>
  );
}

function InspectorBody({ asset, onReindex, onDelete }: { asset: AssetDetail; onReindex: (a: AssetDetail) => void; onDelete: (a: AssetDetail) => void }) {
  return (
    <>
      <div className="rounded-lg overflow-hidden border-2 border-selection-accent bg-surface-container">
        <MediaPreview
          src={asset.preview_url}
          kind={asset.kind}
          alt={asset.filename}
          startMs={asset.segments[0]?.start_ms}
          endMs={asset.segments[0]?.end_ms}
          durationMs={asset.duration_ms}
          bbox={asset.segments[0]?.bbox}
          maxHeightClass="max-h-[210px]"
        />
      </div>
      <div className="space-y-1">
        <h2 className="font-headline text-[1.25rem] leading-[1.625rem] font-bold text-on-background break-words">{asset.filename}</h2>
        <p className="font-mono text-[12px] text-on-surface-variant">{asset.status} · {asset.segments.length} phân đoạn</p>
      </div>
      <InspectorMeta asset={asset} />
      <div className="flex items-center gap-2">
        <button type="button" onClick={() => onReindex(asset)} className="flex-1 inline-flex items-center justify-center gap-1.5 px-3 py-2 rounded border border-outline-variant bg-surface-container-lowest font-label text-[12px] font-medium text-on-surface hover:bg-surface-container-low">
          <RefreshCw className="w-3.5 h-3.5" strokeWidth={1.75} />Reindex
        </button>
        <button type="button" onClick={() => onDelete(asset)} className="flex-1 inline-flex items-center justify-center gap-1.5 px-3 py-2 rounded border border-error/40 bg-surface-container-lowest font-label text-[12px] font-medium text-error hover:bg-surface-container-low">
          <Trash2 className="w-3.5 h-3.5" strokeWidth={1.75} />Xóa tệp
        </button>
      </div>
    </>
  );
}

function AssetInspector({ asset, workspaceName, onReindex, onDelete, onOpenInQa }: { asset: AssetDetail | null; workspaceName: string; onReindex: (a: AssetDetail) => void; onDelete: (a: AssetDetail) => void; onOpenInQa: (a: AssetDetail) => void }) {
  return (
    <aside aria-label="Chi tiết tệp" className="border-t lg:border-t-0 lg:border-l border-outline-variant bg-background px-6 py-6 flex flex-col justify-between gap-8 lg:sticky lg:top-0 lg:h-screen">
      <div className="flex flex-col gap-6 min-h-0 overflow-y-auto">
        <div className="border-b border-outline-variant pb-4 space-y-1">
          <h1 className="font-headline text-[1.75rem] leading-[2.125rem] font-bold text-on-background">Chi tiết tệp</h1>
          <span className="font-body text-[14px] text-on-surface-variant">{workspaceName}</span>
        </div>
        {!asset ? (
          <p className="font-body text-[14px] text-on-surface-variant">Chọn một tệp bên trái để xem thông tin chi tiết, reindex hoặc đưa vào Hỏi đáp media.</p>
        ) : (
          <InspectorBody asset={asset} onReindex={onReindex} onDelete={onDelete} />
        )}
      </div>
      {asset && (
        <button type="button" onClick={() => onOpenInQa(asset)} className="w-full inline-flex items-center justify-center gap-2 bg-primary text-on-primary rounded px-6 py-2.5 font-label text-[13px] font-medium hover:opacity-90 transition-opacity duration-state-change">
          Mở trong Hỏi đáp media<ArrowRight className="w-4 h-4" strokeWidth={1.75} />
        </button>
      )}
    </aside>
  );
}

function useLibraryState(activeWs: string, kindFilter: string) {
  const [items, setItems] = useState<AssetDetail[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [inspect, setInspect] = useState<AssetDetail | null>(null);

  const load = useCallback(async () => {
    if (!activeWs) { setItems([]); setInspect(null); return; }
    setLoading(true); setError(null);
    try {
      const next = (await api.listAssets(activeWs, kindFilter || undefined)).items;
      setItems(next);
      setInspect((prev) => (prev && next.some((a) => a.id === prev.id) ? prev : next[0] ?? null));
    } catch (err) { setError(err instanceof Error ? err.message : "Không tải được thư viện."); }
    finally { setLoading(false); }
  }, [activeWs, kindFilter]);

  useEffect(() => { void load(); }, [load]);
  return { items, loading, error, inspect, setError, setInspect, load };
}

function LibraryGridBody({ loading, visible, activeWs, workspaceName, inspectId, onInspect, onToggle, onDelete }: { loading: boolean; visible: AssetDetail[]; activeWs: string; workspaceName: string; inspectId?: string; onInspect: (a: AssetDetail) => void; onToggle: (a: AssetDetail) => void; onDelete: (a: AssetDetail) => void }) {
  if (loading) {
    return (
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        {[0, 1, 2, 3].map((i) => <div key={i} className="aspect-[4/3] rounded-lg border border-outline-variant bg-surface-container-high animate-pulse" />)}
      </div>
    );
  }
  if (visible.length === 0) {
    return (
      <div className="border border-outline-variant rounded-lg p-12 text-center bg-surface-container space-y-3">
        <p className="font-body text-[14px] text-on-surface-variant">{activeWs ? "Không có tệp media phù hợp." : "Vui lòng đăng nhập để xem thư mục lưu trữ."}</p>
        {activeWs && <Link href="/upload" className="inline-flex items-center gap-1.5 bg-primary text-on-primary rounded px-4 py-2 font-label text-[13px] font-medium"><Upload className="w-3.5 h-3.5" />Tải media mới</Link>}
      </div>
    );
  }
  return (
    <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4 items-stretch">
      {visible.map((a) => (
        <MediaCard key={a.id} title={a.filename} kind={a.kind} status={a.status} subtitle={workspaceName} durationMs={a.duration_ms} thumbnailUrl={a.segments[0]?.thumbnail_url || a.preview_url} selected={inspectId === a.id} onClick={() => onInspect(a)} onToggleSelect={() => onToggle(a)} onDelete={() => onDelete(a)} />
      ))}
    </div>
  );
}

function filterAssets(items: AssetDetail[], query: string): AssetDetail[] {
  const needle = query.trim().toLowerCase();
  return needle ? items.filter((a) => a.filename.toLowerCase().includes(needle) || a.mime.toLowerCase().includes(needle)) : items;
}

function segBounds(seg: AssetDetail["segments"][number] | undefined) {
  if (!seg) return { segment_id: null, start_ms: null, end_ms: null, bbox: null };
  return { segment_id: seg.id, start_ms: seg.start_ms, end_ms: seg.end_ms, bbox: seg.bbox ?? null };
}

function toSelectedFromAsset(a: AssetDetail) {
  const seg = a.segments[0];
  return {
    asset_id: a.id,
    filename: a.filename,
    kind: a.kind,
    thumbnail_url: seg?.thumbnail_url || a.preview_url,
    ...segBounds(seg),
  };
}

export default function LibraryPage() {
  const router = useRouter();
  const { activeWs, workspaces, selectedMedia, toggleSelectedMedia, removeSelectedMedia } = useSession();
  const [kindFilter, setKindFilter] = useState("");
  const [query, setQuery] = useState("");
  const lib = useLibraryState(activeWs, kindFilter);
  const workspaceName = workspaces.find((w) => w.id === activeWs)?.name ?? "Kho demo";
  const visible = filterAssets(lib.items, query);
  const totalBytes = lib.items.reduce((acc, a) => acc + a.bytes, 0);

  const handleReindex = (a: AssetDetail) => { if (activeWs) api.reindexAsset(activeWs, a.id).then(() => void lib.load()).catch((e: unknown) => lib.setError(e instanceof Error ? e.message : "Reindex thất bại.")); };
  const handleDelete = (a: AssetDetail) => { if (activeWs) api.deleteAsset(activeWs, a.id).then(() => { removeSelectedMedia(a.id); if (lib.inspect?.id === a.id) lib.setInspect(null); void lib.load(); }).catch((e: unknown) => lib.setError(e instanceof Error ? e.message : "Xóa media thất bại.")); };
  const openInQa = (a: AssetDetail) => { if (!selectedMedia.some((m) => m.asset_id === a.id)) toggleSelectedMedia(toSelectedFromAsset(a)); router.push("/"); };

  return (
    <div className="min-h-screen grid grid-cols-1 lg:grid-cols-[1fr_22.5rem] xl:grid-cols-[1fr_23.75rem] bg-background">
      <div className="flex flex-col justify-between px-4 py-4 lg:px-8 lg:py-4 gap-6 min-w-0">
        <div className="flex flex-col gap-4">
          <BrandHeader />
          <LibrarySearchBar query={query} onChange={setQuery} />
          <KindTabs kindFilter={kindFilter} count={visible.length} onChange={setKindFilter} onRefresh={lib.load} />
          {lib.error && <div className="rounded border border-error/40 bg-surface-container px-4 py-3 font-body text-[13px] text-error">{lib.error}</div>}
          <LibraryGridBody loading={lib.loading} visible={visible} activeWs={activeWs} workspaceName={workspaceName} inspectId={lib.inspect?.id} onInspect={(a) => api.getAsset(activeWs, a.id).then(lib.setInspect).catch(() => lib.setInspect(a))} onToggle={(a) => toggleSelectedMedia(toSelectedFromAsset(a))} onDelete={handleDelete} />
        </div>
        <footer className="flex items-center justify-between border-t border-outline-variant pt-4">
          <span className="font-label text-[12px] text-on-surface-variant">Dung lượng đã lập chỉ mục: {formatBytes(totalBytes)}</span>
          <Link href="/" className="font-label text-[13px] font-medium text-on-surface underline underline-offset-4 hover:text-on-surface-variant">Quay lại tìm kiếm</Link>
        </footer>
      </div>
      <AssetInspector asset={lib.inspect} workspaceName={workspaceName} onReindex={handleReindex} onDelete={handleDelete} onOpenInQa={openInQa} />
    </div>
  );
}
