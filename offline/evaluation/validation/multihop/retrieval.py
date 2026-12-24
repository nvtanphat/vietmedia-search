"""Offline GT-free R1 (query decomposition) and R2 (evidence-aware retrieval) helpers.

Kept strictly outside production `src/vietmedia/` for offline ablation reproducibility.
"""

from __future__ import annotations

import json
import re
import unicodedata
from typing import Any

import numpy as np

from src.vietmedia.qa.rag import hybrid_retrieve_rrf
from src.vietmedia.retrieval.hybrid import VietnameseBM25Index, tokenize_vi

DIGIT_RE = re.compile(r"\d+(?:[.,]\d+)?")
_YEAR_RE = re.compile(r"\b(?:19|20)\d{2}\b")
_DATE_RE = re.compile(r"\b\d{1,2}/\d{1,2}(?:/\d{2,4})?\b")
_STOP_VI = frozenset(
    {
        "là",
        "gì",
        "của",
        "trong",
        "và",
        "các",
        "những",
        "có",
        "được",
        "cho",
        "về",
        "theo",
        "từ",
        "đến",
        "ở",
        "tại",
        "nào",
        "bao",
        "nhiêu",
        "một",
        "hai",
        "ba",
        "này",
        "đó",
        "hình",
        "ảnh",
        "với",
        "trên",
        "dưới",
        "khi",
    }
)
_DECOMP_CUES = (
    " và ",
    "so sánh",
    "chênh lệch",
    "tổng số",
    "tổng cộng",
    "tổng chiều",
    "tổng lượng",
    "cả hai",
    "hai bản tin",
    "các ngày",
    "lần lượt",
    "hơn hay kém",
    "tăng hay giảm",
    "từng ảnh",
    "mỗi ảnh",
    "những ảnh",
    "các ảnh",
)


def norm_vi(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", str(text or "")).lower().split())


def canonical_num_set(text: str) -> set[str]:
    out: set[str] = set()
    for m in DIGIT_RE.findall(str(text or "")):
        norm = (
            m.replace(".", "").replace(",", ".")
            if m.count(".") >= 1 and m.count(",") == 0 and len(m.split(".")[-1]) == 3
            else m.replace(",", ".")
        )
        out.add(norm.lstrip("0") or "0")
        out.add(m.replace(",", "."))
        out.add(m)
    return out


def _content_tokens(text: str) -> set[str]:
    return {t for t in tokenize_vi(text) if len(t) >= 2 and t not in _STOP_VI}


def needs_decomposition(question_vi: str) -> bool:
    """GT-free detector identifying compound, comparative, or multi-entity Vietnamese queries."""
    q = f" {norm_vi(question_vi)} "
    if any(cue in q for cue in _DECOMP_CUES):
        return True
    if len(set(_YEAR_RE.findall(q))) >= 2 or len(set(_DATE_RE.findall(q))) >= 2:
        return True
    return q.count(";") >= 1


def build_decomposition_prompt(question_vi: str) -> str:
    """Prompt for base Qwen3-VL (text-only, zero images) to decompose compound queries."""
    return (
        "Hãy phân rã câu hỏi phức tạp sau thành 2 đến 3 truy vấn con ngắn gọn tiếng Việt, "
        "mỗi truy vấn tìm MỘT thực thể/mốc thời gian/chỉ số riêng biệt.\n"
        "YÊU CẦU:\n"
        "- Giữ NGUYÊN thực thể, con số, ngày tháng và đơn vị từ câu hỏi gốc.\n"
        "- TUYỆT ĐỐI không bịa thêm số liệu hay sự kiện không có trong câu hỏi.\n"
        '- Chỉ trả về JSON array các chuỗi, ví dụ: ["truy vấn 1", "truy vấn 2"].\n'
        f"Câu hỏi: {question_vi}"
    )


def _deterministic_clause_split(question_vi: str) -> list[str]:
    """Conservative rule-based fallback splitting only on explicit conjunctions/semicolons."""
    q = " ".join(str(question_vi or "").split())
    parts = [
        p.strip(" ,;?.") for p in re.split(r"\s+(?:và|so với|hay)\s+|;", q, flags=re.IGNORECASE) if len(p.strip()) >= 8
    ]
    return parts[:2] if len(parts) >= 2 else []


def _parse_json_candidates(raw_text: str) -> tuple[list[str], bool]:
    match = re.search(r"\[[\s\S]*?\]", str(raw_text or ""))
    if not match:
        return [], False
    try:
        obj = json.loads(match.group(0))
        if isinstance(obj, list):
            return [" ".join(str(x).split()) for x in obj if str(x).strip()], True
    except Exception:
        pass
    return [], False


def _classify_subquery(cand: str, orig_toks: set[str], orig_nums: set[str], seen_norm: set[str]) -> str:
    cn = norm_vi(cand)
    if not cn or cn in seen_norm or not 5 <= len(cand) <= 260:
        return "skip"
    if any(m not in orig_nums and m.replace(",", ".") not in orig_nums for m in DIGIT_RE.findall(cand)):
        return "num"
    if orig_toks and not (_content_tokens(cand) & orig_toks):
        return "drift"
    return "keep"


def _filter_subqueries(candidates: list[str], orig: str, max_subqueries: int) -> tuple[list[str], int, int]:
    orig_toks, orig_nums = _content_tokens(orig), canonical_num_set(orig)
    kept, seen_norm = [orig], {norm_vi(orig)}
    dropped_drift = dropped_num = 0
    for cand in candidates:
        if len(kept) >= 1 + max_subqueries:
            break
        verdict = _classify_subquery(cand, orig_toks, orig_nums, seen_norm)
        if verdict == "num":
            dropped_num += 1
        elif verdict == "drift":
            dropped_drift += 1
        elif verdict == "keep":
            kept.append(cand)
            seen_norm.add(norm_vi(cand))
    return kept, dropped_drift, dropped_num


def parse_subqueries(
    raw_text: str, original_question: str, *, max_subqueries: int = 3
) -> tuple[list[str], dict[str, Any]]:
    """Validate LLM sub-queries against drift and fabricated numbers; always keep original first."""
    orig = " ".join(str(original_question or "").split())
    parsed_candidates, parse_ok = _parse_json_candidates(raw_text)
    used_fallback = False
    if not parsed_candidates:
        parsed_candidates = _deterministic_clause_split(orig)
        used_fallback = bool(parsed_candidates)
    kept, dropped_drift, dropped_num = _filter_subqueries(parsed_candidates, orig, max_subqueries)
    return kept, {
        "parse_ok": parse_ok,
        "used_fallback": used_fallback,
        "num_subqueries": len(kept) - 1,
        "dropped_drift": dropped_drift,
        "dropped_invented_number": dropped_num,
    }


def _score_subqueries(
    qs: list[str],
    visual_ranked_by_query: dict[str, list[str]],
    bm25_index: VietnameseBM25Index | None,
    *,
    use_visual: bool,
    rrf_k: int,
    bm25_top_k: int,
    top_n: int,
) -> tuple[dict[str, float], list[set[str]]]:
    q0 = qs[0]
    per_q_scores, per_q_top_docs, all_docs = [], [], set()
    vis_w, bm_w = float(use_visual), float(bm25_index is not None)
    for q in qs:
        vis_ids = visual_ranked_by_query.get(q, visual_ranked_by_query.get(q0, [])) if use_visual else []
        ranked = hybrid_retrieve_rrf(
            q,
            vis_ids,
            bm25_index if bm_w > 0 else None,
            rrf_k=rrf_k,
            top_n=max(top_n, 20),
            bm25_top_k=bm25_top_k,
            visual_weight=vis_w,
            bm25_weight=bm_w,
        )
        smap = {d: float(s) for d, s in ranked}
        per_q_scores.append(smap)
        per_q_top_docs.append({d for d, _ in ranked[:3]})
        all_docs.update(smap)
    has_subqs = len(qs) > 1
    base_rel = {
        d: (0.65 * per_q_scores[0].get(d, 0.0) + 0.35 * max((m.get(d, 0.0) for m in per_q_scores[1:]), default=0.0))
        if has_subqs
        else per_q_scores[0].get(d, 0.0)
        for d in all_docs
    }
    return base_rel, per_q_top_docs


def _is_redundant_doc(
    doc_id: str, selected_ids: list[str], embeddings_by_id: dict[str, np.ndarray] | None, threshold: float
) -> bool:
    if embeddings_by_id is None or doc_id not in embeddings_by_id or not selected_ids:
        return False
    v_cur = embeddings_by_id[doc_id]
    sims = [float(np.dot(v_cur, embeddings_by_id[sid])) for sid in selected_ids if sid in embeddings_by_id]
    return bool(sims) and max(sims) >= threshold


def _pick_next_candidate(
    remaining: list[str],
    base_rel: dict[str, float],
    per_q_top_docs: list[set[str]],
    subq_indices: list[int],
    covered_qs: set[int],
    coverage_bonus: float,
) -> tuple[str | None, float]:
    best_doc, best_util, best_rel = None, -1.0, 0.0
    for d in remaining:
        rel = base_rel[d]
        new_cov = sum(1 for qi in subq_indices if qi not in covered_qs and d in per_q_top_docs[qi])
        util = rel * (1.0 + coverage_bonus * new_cov)
        if util > best_util or (abs(util - best_util) < 1e-9 and rel > best_rel):
            best_util, best_doc, best_rel = util, d, rel
    return best_doc, best_rel


def _prune_candidate_action(
    best_doc: str,
    best_rel: float,
    selected_ids: list[str],
    per_q_top_docs: list[set[str]],
    subq_indices: list[int],
    covered_qs: set[int],
    embeddings_by_id: dict[str, np.ndarray] | None,
    *,
    target_min: int,
    top1_rel: float,
    margin_ratio: float,
    redundancy_cosine_threshold: float,
    enable_distractor_suppression: bool,
) -> str:
    if len(selected_ids) < target_min:
        return "keep"
    covers_new = any(qi not in covered_qs and best_doc in per_q_top_docs[qi] for qi in subq_indices)
    if enable_distractor_suppression and top1_rel > 0.0 and best_rel < top1_rel * margin_ratio and not covers_new:
        return "drop"
    if _is_redundant_doc(best_doc, selected_ids, embeddings_by_id, redundancy_cosine_threshold):
        return "redundant"
    return "keep"


def _record_kept_doc(
    best_doc: str,
    best_rel: float,
    subq_indices: list[int],
    per_q_top_docs: list[set[str]],
    selected_ids: list[str],
    selected_scores: list[float],
    covered_qs: set[int],
) -> None:
    selected_ids.append(best_doc)
    selected_scores.append(round(best_rel, 6))
    for qi in subq_indices:
        if best_doc in per_q_top_docs[qi]:
            covered_qs.add(qi)


from .retrieval_select import retrieve_evidence_aware  # noqa: E402,F401
