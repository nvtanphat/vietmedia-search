"use client";

import { useState } from "react";
import { Search as SearchIcon } from "lucide-react";
import { MediaCard } from "@/components/MediaCard";
import { VideoPlayer } from "@/components/VideoPlayer";
import { api } from "@/lib/api";
import { getStoredWorkspaceId } from "@/lib/storage";
import type { AssetDetail, SearchResponse, SearchResultItem } from "@/lib/types";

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
    if (!ws) {
      setError("Chưa cấu hình Workspace ID trong mục Phiên làm việc.");
      return;
    }
    if (!query.trim()) return;
    setLoading(true);
    setError(null);
    try {
      const data = await api.search({
        workspace_id: ws,
        query: query.trim(),
        target_kind: targetKind || null,
        mode,
        top_k: 20,
      });
      setResp(data);
      setActive(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Tìm kiếm thất bại.");
    } finally {
      setLoading(false);
    }
  };

  const openHit = async (hit: SearchResultItem) => {
    const ws = getStoredWorkspaceId();
    setActive({ hit, detail: null });
    try {
      const detail = await api.getAsset(ws, hit.asset_id);
      setActive({ hit, detail });
    } catch {
      // keep hit summary even if preview request fails
    }
  };

  return (
    <div className="max-w-6xl mx-auto space-y-6">
      <header className="space-y-1">
        <h1 className="text-2xl font-semibold tracking-tight">Tìm kiếm media tiếng Việt</h1>
        <p className="text-sm text-ink-300">
          Truy vấn ngữ nghĩa trên ảnh và video clip nguyên bản (SigLIP-2 Dual LoRA 4f mean + BM25 tiếng Việt + RRF).
        </p>
      </header>

      <form onSubmit={runSearch} className="space-y-3 bg-ink-900 border border-ink-800 rounded-xl p-4">
        <div className="flex flex-col md:flex-row gap-3">
          <div className="relative flex-1">
            <SearchIcon className="w-4 h-4 text-ink-500 absolute left-3.5 top-1/2 -translate-y-1/2" />
            <input
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Ví dụ: người đang nấu ăn trong bếp, biểu đồ tăng trưởng năm 2024…"
              className="w-full pl-10 pr-4 py-2.5 rounded-lg bg-ink-950 border border-ink-700 text-sm focus:outline-none focus:border-signal-500"
            />
          </div>
          <button
            type="submit"
            disabled={loading}
            className="px-5 py-2.5 rounded-lg bg-signal-500 text-ink-950 font-semibold text-sm hover:bg-signal-400 disabled:opacity-50"
          >
            {loading ? "Đang tìm…" : "Tìm kiếm"}
          </button>
        </div>
        <div className="flex flex-wrap items-center gap-3 text-xs">
          <select
            value={targetKind}
            onChange={(e) => setTargetKind(e.target.value as "" | "image" | "video")}
            className="rounded-md bg-ink-950 border border-ink-700 px-2.5 py-1.5 text-ink-100"
          >
            <option value="">Tất cả loại media</option>
            <option value="image">Chỉ ảnh</option>
            <option value="video">Chỉ video</option>
          </select>
          <select
            value={mode}
            onChange={(e) => setMode(e.target.value as "hybrid" | "dense" | "bm25")}
            className="rounded-md bg-ink-950 border border-ink-700 px-2.5 py-1.5 text-ink-100"
          >
            <option value="hybrid">Hybrid (Dense + BM25)</option>
            <option value="dense">Chỉ Dense (SigLIP-2)</option>
            <option value="bm25">Chỉ Lexical (BM25 VI)</option>
          </select>
          {resp && (
            <span className="text-ink-300 ml-auto">
              {resp.results.length} kết quả · {resp.latency_ms.total.toFixed(0)} ms · gen{" "}
              <code className="text-signal-400">{resp.index_generation}</code>
              {resp.degraded && (
                <span className="ml-2 text-amber-400">
                  (degraded{resp.degraded_reason ? `: ${resp.degraded_reason}` : ""})
                </span>
              )}
            </span>
          )}
        </div>
      </form>

      {error && (
        <div className="rounded-lg border border-rose-500/40 bg-rose-500/10 px-4 py-3 text-sm text-rose-200">
          {error}
        </div>
      )}

      {resp && resp.results.length === 0 && (
        <div className="rounded-xl border border-ink-800 bg-ink-900 p-8 text-center text-sm text-ink-300">
          Không tìm thấy tài nguyên phù hợp trong workspace hiện tại.
        </div>
      )}

      {resp && resp.results.length > 0 && (
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-4">
          {resp.results.map((hit) => (
            <MediaCard
              key={`${hit.asset_id}-${hit.segment_id ?? "root"}`}
              title={hit.filename}
              kind={hit.kind}
              thumbnailUrl={hit.thumbnail_url}
              startMs={hit.start_ms}
              endMs={hit.end_ms}
              rankingScore={hit.ranking_score}
              selected={active?.hit.asset_id === hit.asset_id}
              onClick={() => openHit(hit)}
            />
          ))}
        </div>
      )}

      {active && (
        <section className="rounded-xl border border-ink-700 bg-ink-900 p-5 space-y-4">
          <div className="flex items-center justify-between">
            <div>
              <h2 className="font-semibold">{active.hit.filename}</h2>
              <p className="text-xs text-ink-300">
                Asset ID: <code>{active.hit.asset_id}</code> · Ranking score: {active.hit.ranking_score.toFixed(4)} (không phải xác suất)
              </p>
            </div>
            <button
              type="button"
              onClick={() => setActive(null)}
              className="text-xs px-3 py-1.5 rounded-lg border border-ink-700 text-ink-300 hover:bg-ink-800"
            >
              Đóng
            </button>
          </div>
          {active.detail?.preview_url ? (
            active.hit.kind === "video" ? (
              <VideoPlayer
                src={active.detail.preview_url}
                startMs={active.hit.start_ms}
                endMs={active.hit.end_ms}
              />
            ) : (
              // eslint-disable-next-line @next/next/no-img-element
              <img
                src={active.detail.preview_url}
                alt={active.hit.filename}
                className="max-h-[480px] rounded-lg border border-ink-800 object-contain mx-auto"
              />
            )
          ) : (
            <p className="text-xs text-ink-500">Đang tải preview từ object store…</p>
          )}
        </section>
      )}
    </div>
  );
}
