"""GT-free Multimodal RAG evidence selection, sufficiency/verification parsing, and selective answering.

Grounded in:
- Reciprocal Rank Fusion (Cormack et al.) reusing `src.vietmedia.retrieval.hybrid.rrf_fuse_rankings`.
- Sufficient Context (Joren et al., ICLR 2025): separate context sufficiency from answer verification
  and combine signals via a lightweight calibrated gate tuned strictly on an independent calibration split.
- Strictly zero GT leakage: NO selector or confidence feature may inspect ground-truth answers or image counts.
"""
from __future__ import annotations

import math
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from src.vietmedia.retrieval.hybrid import VietnameseBM25Index, rrf_fuse_rankings, tokenize_vi

SUFFICIENT_LABELS = frozenset({"sufficient", "insufficient", "unknown"})
VERIFICATION_LABELS = frozenset({"supported", "contradicted", "insufficient", "unknown"})

_YES_TOKENS = ("sufficient", "đủ thông tin", "đủ bằng chứng", "có đủ")
_NO_TOKENS = ("insufficient", "không đủ", "thiếu thông tin", "thiếu bằng chứng", "không có thông tin")
_CONTRA_TOKENS = ("contradicted", "mâu thuẫn", "sai lệch", "không khớp", "bác bỏ")
_SUPP_TOKENS = ("supported", "được hỗ trợ", "chính xác", "phù hợp với hình ảnh", "đúng")


def _norm_vi(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", str(text or "")).lower().split())


def build_ocr_bm25_index(ocr_by_id: dict[str, str], k1: float = 1.5, b: float = 0.75) -> VietnameseBM25Index:
    """Build an inverted Okapi BM25 index over pre-extracted cached OCR text (zero query-time OCR)."""
    doc_ids = sorted(ocr_by_id.keys())
    texts = [ocr_by_id[d] for d in doc_ids]
    return VietnameseBM25Index(doc_ids, texts, k1=k1, b=b)


def hybrid_retrieve_rrf(
    query_vi: str,
    visual_ranked_ids: list[str],
    bm25_index: VietnameseBM25Index | None = None,
    *,
    rrf_k: int = 60,
    top_n: int = 10,
    bm25_top_k: int = 20,
    visual_weight: float = 1.0,
    bm25_weight: float = 1.0,
) -> list[tuple[str, float]]:
    """Fuse visual ranking and cached OCR-BM25 ranking via weighted Reciprocal Rank Fusion."""
    if bm25_index is None or bm25_weight <= 0.0:
        return [(d, round(visual_weight / (rrf_k + r), 6)) for r, d in enumerate(visual_ranked_ids[:top_n], start=1)]
    bm25_hits = bm25_index.search(query_vi, top_k=bm25_top_k)
    bm25_ids = [d for d, _ in bm25_hits]
    if abs(visual_weight - 1.0) < 1e-9 and abs(bm25_weight - 1.0) < 1e-9:
        return rrf_fuse_rankings([visual_ranked_ids, bm25_ids], k=rrf_k, top_n=top_n)
    fused: dict[str, float] = {}
    for rank, doc_id in enumerate(visual_ranked_ids, start=1):
        fused[doc_id] = fused.get(doc_id, 0.0) + visual_weight / (rrf_k + rank)
    for rank, doc_id in enumerate(bm25_ids, start=1):
        fused[doc_id] = fused.get(doc_id, 0.0) + bm25_weight / (rrf_k + rank)
    out = sorted(fused.items(), key=lambda x: (-x[1], x[0]))
    return [(d, round(s, 6)) for d, s in out[:top_n]]


def compute_ocr_token_overlap(query_vi: str, ocr_text: str) -> float:
    """Fraction of unique Vietnamese query content tokens present in candidate OCR text."""
    q_toks = [t for t in tokenize_vi(query_vi) if len(t) >= 2]
    if not q_toks:
        return 0.0
    doc_toks = set(tokenize_vi(ocr_text))
    return round(sum(1 for t in set(q_toks) if t in doc_toks) / len(set(q_toks)), 4)


def is_multi_image_query_cue(query_vi: str) -> bool:
    """GT-free lexical heuristic detecting comparative / multi-source Vietnamese questions."""
    q = _norm_vi(query_vi)
    cues = (
        "so sánh",
        "các ảnh",
        "những ảnh",
        "cả hai",
        "hai ảnh",
        "ba ảnh",
        "mỗi",
        "tổng cộng",
        "chênh lệch",
        "hơn hay kém",
        "tăng hay giảm",
        "tất cả",
        "và ",
    )
    return any(c in q for c in cues)


def select_evidence_adaptive(
    candidate_ids: list[str],
    candidate_scores: list[float],
    *,
    query_vi: str,
    embeddings_by_id: dict[str, np.ndarray] | None = None,
    ocr_by_id: dict[str, str] | None = None,
    min_images: int = 1,
    max_images: int = 4,
    score_ratio_threshold: float = 0.85,
    redundancy_cosine_threshold: float = 0.96,
    max_ocr_tokens: int = 600,
    total_pixel_budget: int = 1_200_000,
    per_image_min_pixels: int = 200_704,
) -> dict[str, Any]:
    """GT-free adaptive evidence selector (R4) respecting image count, pixel, token, and redundancy caps."""
    if not candidate_ids:
        return {"selected_ids": [], "selected_scores": [], "dropped_redundant": [], "ocr_tokens_used": 0, "effective_k_cap": 0}

    # Cap by pixel feasibility so every chosen image keeps at least per_image_min_pixels.
    pixel_cap = max(1, total_pixel_budget // max(per_image_min_pixels, 1))
    effective_max = min(max_images, pixel_cap, len(candidate_ids))
    # Give comparative queries room up to effective_max; otherwise still allow score-driven expansion.
    target_min = max(1, min(min_images, effective_max))
    if is_multi_image_query_cue(query_vi):
        target_min = max(target_min, min(2, effective_max))

    top_score = float(candidate_scores[0]) if candidate_scores else 0.0
    selected_ids: list[str] = []
    selected_scores: list[float] = []
    dropped_redundant: list[str] = []
    ocr_tokens_used = 0

    for cid, sc in zip(candidate_ids, candidate_scores):
        if len(selected_ids) >= effective_max:
            break
        fsc = float(sc)
        if len(selected_ids) >= target_min and top_score > 0.0 and fsc < top_score * score_ratio_threshold:
            break
        # Drop near-duplicate redundant images when embedding vectors are provided.
        if embeddings_by_id is not None and cid in embeddings_by_id and selected_ids:
            v_cur = embeddings_by_id[cid]
            max_sim = max(
                float(np.dot(v_cur, embeddings_by_id[sid]))
                for sid in selected_ids
                if sid in embeddings_by_id
            )
            if max_sim >= redundancy_cosine_threshold and len(selected_ids) >= target_min:
                dropped_redundant.append(cid)
                continue
        if ocr_by_id is not None and cid in ocr_by_id:
            tok_n = len(tokenize_vi(ocr_by_id[cid]))
            if selected_ids and ocr_tokens_used + tok_n > max_ocr_tokens and len(selected_ids) >= target_min:
                break
            ocr_tokens_used += tok_n
        selected_ids.append(cid)
        selected_scores.append(round(fsc, 6))

    return {
        "selected_ids": selected_ids,
        "selected_scores": selected_scores,
        "dropped_redundant": dropped_redundant,
        "ocr_tokens_used": ocr_tokens_used,
        "effective_k_cap": effective_max,
    }


def build_sufficiency_prompt(question_vi: str, ocr_snippets: list[str] | None = None) -> str:
    """Prompt for A1: decide whether supplied images actually contain enough evidence to answer."""
    ocr_line = ""
    if ocr_snippets:
        joined = " || ".join(s[:220] for s in ocr_snippets if s.strip())
        if joined:
            ocr_line = f"\nTrích đoạn OCR tham khảo: {joined[:600]}"
    return (
        "Hãy kiểm tra xem các hình ảnh được cung cấp có ĐỦ bằng chứng trực tiếp để trả lời câu hỏi hay không.\n"
        "Không đoán nếu ảnh nói về chủ đề khác hoặc thiếu con số/thông tin cần thiết.\n"
        "Chỉ trả lời DUY NHẤT một từ: SUFFICIENT hoặc INSUFFICIENT.\n"
        f"Câu hỏi: {question_vi}{ocr_line}"
    )


def build_answer_verification_prompt(question_vi: str, candidate_answer: str) -> str:
    """Prompt for A2: classify candidate answer against supplied images."""
    return (
        "Kiểm tra câu trả lời dự kiến so với các hình ảnh được cung cấp.\n"
        "Chỉ trả lời DUY NHẤT một nhãn:\n"
        "- SUPPORTED (hình ảnh xác nhận trực tiếp câu trả lời)\n"
        "- CONTRADICTED (hình ảnh mâu thuẫn với câu trả lời)\n"
        "- INSUFFICIENT (hình ảnh không đủ thông tin để xác nhận)\n"
        f"Câu hỏi: {question_vi}\n"
        f"Câu trả lời dự kiến: {candidate_answer}"
    )


def build_rerank_prompt(question_vi: str) -> str:
    """Prompt for R3: single-image relevance score 0-5 via base instruction model."""
    return (
        "Đánh giá mức độ hữu ích của hình ảnh này để trả lời câu hỏi bên dưới trên thang 0 đến 5 "
        "(0 = hoàn toàn không liên quan, 5 = chứa trực tiếp đáp án).\n"
        "Chỉ trả lời DUY NHẤT một chữ số từ 0 đến 5.\n"
        f"Câu hỏi: {question_vi}"
    )


def parse_sufficiency_label(raw_text: str) -> str:
    t = _norm_vi(raw_text)
    if re.search(r"\binsufficient\b", t) or any(k in t for k in _NO_TOKENS):
        return "insufficient"
    if re.search(r"\bsufficient\b", t) or any(k in t for k in _YES_TOKENS):
        return "sufficient"
    return "unknown"


def parse_verification_label(raw_text: str) -> str:
    t = _norm_vi(raw_text)
    if re.search(r"\bcontradicted\b", t) or any(k in t for k in _CONTRA_TOKENS):
        return "contradicted"
    if re.search(r"\binsufficient\b", t) or any(k in t for k in _NO_TOKENS):
        return "insufficient"
    if re.search(r"\bsupported\b", t) or any(k in t for k in _SUPP_TOKENS):
        return "supported"
    return "unknown"


def parse_rerank_score(raw_text: str) -> float:
    m = re.search(r"([0-5](?:\.\d+)?)", str(raw_text or ""))
    if not m:
        return 0.0
    return min(5.0, max(0.0, float(m.group(1))))


@dataclass(frozen=True)
class SelectiveAnswerPolicy:
    """Calibrated selective answering gate (A3) combining retrieval, sufficiency, and verification."""

    weights: dict[str, float] = field(default_factory=dict)
    bias: float = 0.0
    threshold: float = 0.5

    @staticmethod
    def featurize(signal: dict[str, Any]) -> dict[str, float]:
        suff = str(signal.get("sufficiency_label", "unknown"))
        ver = str(signal.get("verification_label", "unknown"))
        return {
            "top1_visual": float(signal.get("top1_visual", 0.0)),
            "visual_margin": float(signal.get("visual_margin", 0.0)),
            "ocr_overlap": float(signal.get("ocr_overlap", 0.0)),
            "bm25_top1_norm": min(1.0, float(signal.get("bm25_top1", 0.0)) / 10.0),
            "is_sufficient": 1.0 if suff == "sufficient" else 0.0,
            "is_insufficient": 1.0 if suff == "insufficient" else 0.0,
            "is_supported": 1.0 if ver == "supported" else 0.0,
            "is_contradicted": 1.0 if ver == "contradicted" else 0.0,
            "is_ver_insufficient": 1.0 if ver == "insufficient" else 0.0,
        }

    def score(self, signal: dict[str, Any]) -> float:
        feats = self.featurize(signal)
        z = self.bias + sum(self.weights.get(k, 0.0) * v for k, v in feats.items())
        z = max(-30.0, min(30.0, z))
        return round(1.0 / (1.0 + math.exp(-z)), 6)

    def should_answer(self, signal: dict[str, Any]) -> tuple[bool, float]:
        p = self.score(signal)
        return p >= self.threshold, p

    @classmethod
    def fit_logistic_calibrated(
        cls,
        signals: list[dict[str, Any]],
        labels: list[int],
        *,
        l2: float = 1.0,
        lr: float = 0.25,
        steps: int = 300,
        min_coverage: float = 0.85,
        target_refusal_rate: float = 0.90,
    ) -> "SelectiveAnswerPolicy":
        """Fit L2-regularized logistic scorer strictly on calibration split (pure NumPy, deterministic)."""
        if len(signals) != len(labels) or not signals:
            raise ValueError("signals and labels must be non-empty and same length")
        keys = list(cls.featurize(signals[0]).keys())
        x = np.array([[cls.featurize(s)[k] for k in keys] for s in signals], dtype=np.float64)
        y = np.array(labels, dtype=np.float64)
        w = np.zeros(len(keys), dtype=np.float64)
        b = 0.0
        n = float(len(labels))
        for _ in range(steps):
            z = np.clip(x @ w + b, -30.0, 30.0)
            p = 1.0 / (1.0 + np.exp(-z))
            err = p - y
            w -= lr * ((x.T @ err) / n + (l2 / n) * w)
            b -= lr * float(err.mean())
        probs = 1.0 / (1.0 + np.exp(-np.clip(x @ w + b, -30.0, 30.0)))
        # Choose threshold on calibration split prioritizing refusal >= target with coverage >= min_coverage.
        best_thr = 0.5
        best_score = -1.0
        pos_mask = y == 1.0
        neg_mask = y == 0.0
        for thr in np.linspace(0.05, 0.95, 91):
            pred_ans = probs >= thr
            cov = float(pred_ans[pos_mask].mean()) if pos_mask.any() else 1.0
            ref = float((~pred_ans[neg_mask]).mean()) if neg_mask.any() else 1.0
            feasible = (cov >= min_coverage) and (ref >= target_refusal_rate)
            # Score prefers feasible points with highest balanced accuracy; fallback maximizes cov+ref.
            obj = (2.0 if feasible else 0.0) + 0.5 * (cov + ref)
            if obj > best_score:
                best_score = obj
                best_thr = float(round(thr, 4))
        return cls(weights={k: round(float(val), 6) for k, val in zip(keys, w)}, bias=round(b, 6), threshold=best_thr)


def compute_risk_coverage(confidences: list[float], errors: list[float]) -> dict[str, Any]:
    """Compute risk-coverage curve points and AURC (Area Under Risk-Coverage curve)."""
    if len(confidences) != len(errors) or not confidences:
        return {"aurc": 0.0, "points": []}
    order = sorted(range(len(confidences)), key=lambda i: -confidences[i])
    cum_err = 0.0
    points: list[dict[str, float]] = []
    risks: list[float] = []
    n = len(order)
    for k, idx in enumerate(order, start=1):
        cum_err += float(errors[idx])
        risk = cum_err / k
        risks.append(risk)
        if k == n or k % max(1, n // 10) == 0:
            points.append({"coverage": round(k / n, 4), "risk": round(risk, 4), "threshold": round(confidences[idx], 4)})
    return {"aurc": round(sum(risks) / n, 4), "points": points}
