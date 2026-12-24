"use client";

import { useState } from "react";
import { Search as SearchIcon } from "lucide-react";
import { MediaCard } from "@/components/MediaCard";
import { MediaPreview } from "@/components/MediaPreview";
import { api } from "@/lib/api";
import { getStoredWorkspaceId } from "@/lib/storage";
import type { AssetDetail, SearchResponse, SearchResultItem } from "@/lib/types";

function SearchMetaBar({ resp }: { resp: SearchResponse }) {
  return (
    <span className="text-ink-300 ml-auto">
      {resp.results.length} kết quả · {resp.latency_ms.total.toFixed(0)} ms · gen{" "}
      <code className="text-signal-400">{resp.index_generation}</code>
      {resp.degraded && (
        <span className="ml-2 text-amber-400">(degraded{resp.degraded_reason ? `: ${resp.degraded_reason}` : ""})</span>
      )}
    </span>
  );
}

function SearchForm(p: {
  query: string; targetKind: "" | "image" | "video"; mode: "hybrid" | "dense" | "bm25"; loading: boolean; resp: SearchResponse | null;
  onQueryChange: (v: string) => void; onKindChange: (v: "" | "image" | "video") => void; onModeChange: (v: "hybrid" | "dense" | "bm25") => void; onSubmit: (e: React.FormEvent) => void;
}) {
  return (
    <form onSubmit={p.onSubmit} className="space-y-3 bg-ink-900 border border-ink-800 rounded-xl p-4">
      <div className="flex flex-col md:flex-row gap-3">
        <div className="relative flex-1">
          <SearchIcon className="w-4 h-4 text-ink-500 absolute left-3.5 top-1/2 -translate-y-1/2" />
          <input value={p.query} onChange={(e) => p.onQueryChange(e.target.value)} placeholder="Ví dụ: người đang nấu ăn trong bếp, biểu đồ tăng trưởng năm 2024…" className="w-full pl-10 pr-4 py-2.5 rounded-lg bg-ink-950 border border-ink-700 text-sm focus:outline-none focus:border-signal-500" />
        </div>
        <button type="submit" disabled={p.loading} className="px-5 py-2.5 rounded-lg bg-signal-500 text-ink-950 font-semibold text-sm hover:bg-signal-400 disabled:opacity-50">
          {p.loading ? "Đang tìm…" : "Tìm kiếm"}
        </button>
      </div>
      <div className="flex flex-wrap items-center gap-3 text-xs">
        <select value={p.targetKind} onChange={(e) => p.onKindChange(e.target.value as "" | "image" | "video")} className="rounded-md bg-ink-950 border border-ink-700 px-2.5 py-1.5 text-ink-100">
          <option value="">Tất cả loại media</option>
          <option value="image">Chỉ ảnh</option>
          <option value="video">Chỉ video</option>
        </select>
        <select value={p.mode} onChange={(e) => p.onModeChange(e.target.value as "hybrid" | "dense" | "bm25")} className="rounded-md bg-ink-950 border border-ink-700 px-2.5 py-1.5 text-ink-100">
          <option value="hybrid">Hybrid (Dense + BM25)</option>
          <option value="dense">Chỉ Dense (SigLIP-2)</option>
          <option value="bm25">Chỉ Lexical (BM25 VI)</option>
        </select>
        {p.resp && <SearchMetaBar resp={p.resp} />}
      </div>
    </form>
  );
}

function ActiveHitPanel({ active, onClose }: { active: { hit: SearchResultItem; detail: AssetDetail | null }; onClose: () => void }) {
  return (
    <section className="rounded-xl border border-ink-700 bg-ink-900 p-5 space-y-4">
      <div className="flex items-center justify-between">
        <div>
          <h2 className="font-semibold">{active.hit.filename}</h2>
          <p className="text-xs text-ink-300">
            Asset ID: <code>{active.hit.asset_id}</code> · Ranking score: {active.hit.ranking_score.toFixed(4)} (không phải xác suất)
          </p>
        </div>
        <button type="button" onClick={onClose} className="text-xs px-3 py-1.5 rounded-lg border border-ink-700 text-ink-300 hover:bg-ink-800">Đóng</button>
      </div>
      {active.detail?.preview_url ? (
        <MediaPreview src={active.detail.preview_url} kind={active.hit.kind} alt={active.hit.filename} startMs={active.hit.start_ms} endMs={active.hit.end_ms} maxHeightClass="max-h-[480px]" />
      ) : (
        <p className="text-xs text-ink-500">Đang tải preview từ object store…</p>
      )}
    </section>
  );
}

function SearchResultsGrid({ resp, activeId, onOpen }: { resp: SearchResponse | null; activeId?: string; onOpen: (h: SearchResultItem) => void }) {
  if (!resp) return null;
  if (resp.results.length === 0) {
    return <div className="rounded-xl border border-ink-800 bg-ink-900 p-8 text-center text-sm text-ink-300">Không tìm thấy tài nguyên phù hợp trong workspace hiện tại.</div>;
  }
  return (
    <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-4">
      {resp.results.map((hit) => (
        <MediaCard key={`${hit.asset_id}-${hit.segment_id ?? "root"}`} title={hit.filename} kind={hit.kind} thumbnailUrl={hit.thumbnail_url} startMs={hit.start_ms} endMs={hit.end_ms} rankingScore={hit.ranking_score} selected={activeId === hit.asset_id} onClick={() => onOpen(hit)} />
      ))}
    </div>
  );
}

export default function SearchPage() {
  const [query, setQuery] = useState("");
  const [targetKind, setTargetKind] = useState<"" | "image" | "video">("");
  const [mode, setMode] = useState<"hybrid" | "dense" | "bm25">("hybrid");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [resp, setResp] = useState<SearchResponse | null>(null);
  const [active, setActive] = useState<{ hit: SearchResultItem; detail: AssetDetail | null } | null>(null);

  const runSearch = async (e: React.FormEvent) => {
    e.preventDefault();
    const ws = getStoredWorkspaceId();
    if (!ws) { setError("Chưa cấu hình Workspace ID trong mục Phiên làm việc."); return; }
    if (!query.trim()) return;
    setLoading(true);
    setError(null);
    try {
      setResp(await api.search({ workspace_id: ws, query: query.trim(), target_kind: targetKind || null, mode, top_k: 20 }));
      setActive(null);
    } catch (err) { setError(err instanceof Error ? err.message : "Tìm kiếm thất bại."); } finally { setLoading(false); }
  };

  const openHit = async (hit: SearchResultItem) => {
    setActive({ hit, detail: null });
    try { setActive({ hit, detail: await api.getAsset(getStoredWorkspaceId(), hit.asset_id) }); } catch { /* keep hit */ }
  };

  return (
    <div className="max-w-6xl mx-auto space-y-6">
      <header className="space-y-1">
        <h1 className="text-2xl font-semibold tracking-tight">Tìm kiếm media tiếng Việt</h1>
        <p className="text-sm text-ink-300">Truy vấn ngữ nghĩa trên ảnh và video clip nguyên bản (SigLIP-2 Dual LoRA 4f mean + BM25 tiếng Việt + RRF).</p>
      </header>
      <SearchForm query={query} targetKind={targetKind} mode={mode} loading={loading} resp={resp} onQueryChange={setQuery} onKindChange={setTargetKind} onModeChange={setMode} onSubmit={runSearch} />
      {error && <div className="rounded-lg border border-rose-500/40 bg-rose-500/10 px-4 py-3 text-sm text-rose-200">{error}</div>}
      <SearchResultsGrid resp={resp} activeId={active?.hit.asset_id} onOpen={openHit} />
      {active && <ActiveHitPanel active={active} onClose={() => setActive(null)} />}
    </div>
  );
}
