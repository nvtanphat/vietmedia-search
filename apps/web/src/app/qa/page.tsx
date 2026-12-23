"use client";

import { useState } from "react";
import { Send } from "lucide-react";
import { CitationChip } from "@/components/CitationChip";
import { VideoPlayer } from "@/components/VideoPlayer";
import { api } from "@/lib/api";
import { getStoredWorkspaceId } from "@/lib/storage";
import type { AssetDetail, CitationItem, QAResponse } from "@/lib/types";

export default function QAPage() {
  const [question, setQuestion] = useState("");
  const [assetIdsRaw, setAssetIdsRaw] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [resp, setResp] = useState<QAResponse | null>(null);
  const [preview, setPreview] = useState<{ citation: CitationItem; detail: AssetDetail } | null>(null);

  const submit = async (e: React.FormEvent) => {
    e.preventDefault();
    const ws = getStoredWorkspaceId();
    if (!ws) {
      setError("Chưa cấu hình Workspace ID trong mục Phiên làm việc.");
      return;
    }
    if (!question.trim()) return;
    setLoading(true);
    setError(null);
    setPreview(null);
    try {
      const ids = assetIdsRaw
        .split(",")
        .map((s) => s.trim())
        .filter(Boolean);
      const data = await api.askQA({
        workspace_id: ws,
        question: question.trim(),
        asset_ids: ids.length > 0 ? ids : undefined,
        top_k: 2,
      });
      setResp(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Truy vấn QA thất bại.");
    } finally {
      setLoading(false);
    }
  };

  const openCitation = async (citation: CitationItem) => {
    const ws = getStoredWorkspaceId();
    try {
      const detail = await api.getAsset(ws, citation.asset_id);
      setPreview({ citation, detail });
    } catch (err) {
      setError(err instanceof Error ? err.message : "Không tải được nguồn tham chiếu.");
    }
  };

  return (
    <div className="max-w-4xl mx-auto space-y-6">
      <header>
        <h1 className="text-2xl font-semibold tracking-tight">Hỏi đáp media có trích dẫn (Visual QA)</h1>
        <p className="text-sm text-ink-300 mt-1">
          Sử dụng Qwen3-VL-8B-Instruct (FullCorpus_final) kèm nguồn tham chiếu được kiểm tra quyền trên server.
        </p>
      </header>

      <form onSubmit={submit} className="rounded-xl bg-ink-900 border border-ink-800 p-4 space-y-3">
        <textarea
          rows={3}
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          placeholder="Đặt câu hỏi tiếng Việt về infographic, ảnh hoặc kho media trong workspace…"
          className="w-full rounded-lg bg-ink-950 border border-ink-700 px-3.5 py-2.5 text-sm focus:outline-none focus:border-signal-500"
        />
        <div className="flex flex-col sm:flex-row gap-3 items-stretch sm:items-center">
          <input
            value={assetIdsRaw}
            onChange={(e) => setAssetIdsRaw(e.target.value)}
            placeholder="Asset IDs tùy chọn (cách nhau dấu phẩy; để trống sẽ tự truy xuất corpus)"
            className="flex-1 rounded-lg bg-ink-950 border border-ink-700 px-3 py-2 text-xs focus:outline-none focus:border-signal-500"
          />
          <button
            type="submit"
            disabled={loading}
            className="inline-flex items-center justify-center gap-2 px-5 py-2 rounded-lg bg-signal-500 text-ink-950 font-semibold text-sm hover:bg-signal-400 disabled:opacity-50"
          >
            <Send className="w-4 h-4" />
            {loading ? "Đang suy luận…" : "Gửi câu hỏi"}
          </button>
        </div>
      </form>

      {error && (
        <div className="rounded-lg border border-rose-500/40 bg-rose-500/10 px-4 py-3 text-sm text-rose-200">
          {error}
        </div>
      )}

      {resp && (
        <section className="rounded-xl bg-ink-900 border border-ink-800 p-5 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
            <span
              className={`px-2.5 py-0.5 rounded-full font-medium ${
                resp.status === "answered"
                  ? "bg-emerald-500/15 text-emerald-300"
                  : "bg-amber-500/15 text-amber-300"
              }`}
            >
              {resp.status} · {resp.qa_mode}
            </span>
            <span className="text-ink-300">
              {resp.model_version} · {resp.latency_ms.toFixed(0)} ms
            </span>
          </div>
          <p className="text-base leading-relaxed text-ink-100 whitespace-pre-wrap">{resp.answer_vi}</p>
          <div className="space-y-2 pt-2 border-t border-ink-800">
            <div className="text-xs font-medium text-ink-300">Nguồn tham chiếu</div>
            {resp.citations.length === 0 ? (
              <div className="text-xs text-ink-500">Không có nguồn tham chiếu hợp lệ.</div>
            ) : (
              <div className="flex flex-wrap gap-2">
                {resp.citations.map((c) => (
                  <CitationChip key={c.evidence_id} citation={c} onSelect={openCitation} />
                ))}
              </div>
            )}
          </div>
        </section>
      )}

      {preview && preview.detail.preview_url && (
        <section className="rounded-xl border border-ink-700 bg-ink-900 p-4 space-y-3">
          <div className="text-xs text-ink-300">
            Bằng chứng <code>[{preview.citation.evidence_id}]</code> — {preview.detail.filename}
          </div>
          {preview.detail.kind === "video" ? (
            <VideoPlayer
              src={preview.detail.preview_url}
              startMs={preview.citation.start_ms}
              endMs={preview.citation.end_ms}
            />
          ) : (
            // eslint-disable-next-line @next/next/no-img-element
            <img
              src={preview.detail.preview_url}
              alt={preview.detail.filename}
              className="max-h-[420px] rounded-lg border border-ink-800 object-contain mx-auto"
            />
          )}
        </section>
      )}
    </div>
  );
}
