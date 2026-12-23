"""Offline GT-free R1 (query decomposition) and R2 (evidence-aware retrieval) helpers.

Kept strictly outside production `src/vietmedia/` for offline ablation reproducibility.
"""

from __future__ import annotations

import json
import re
import unicodedata
from typing import Any

import numpy as np

from src.vietmedia.qa.rag import hybrid_retrieve_rrf, is_multi_image_query_cue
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


def parse_subqueries(
    raw_text: str,
    original_question: str,
    *,
    max_subqueries: int = 3,
) -> tuple[list[str], dict[str, Any]]:
    """Validate LLM sub-queries against drift and fabricated numbers; always keep original first."""
    orig = " ".join(str(original_question or "").split())
    orig_toks = _content_tokens(orig)
    orig_nums = canonical_num_set(orig)

    parsed_candidates: list[str] = []
    parse_ok = False
    match = re.search(r"\[[\s\S]*?\]", str(raw_text or ""))
    if match:
        try:
            obj = json.loads(match.group(0))
            if isinstance(obj, list):
                parsed_candidates = [" ".join(str(x).split()) for x in obj if str(x).strip()]
                parse_ok = True
        except Exception:
            parse_ok = False

    used_fallback = False
    if not parsed_candidates:
        parsed_candidates = _deterministic_clause_split(orig)
        used_fallback = bool(parsed_candidates)

    kept: list[str] = [orig]
    seen_norm = {norm_vi(orig)}
    dropped_drift = 0
    dropped_num = 0
    for cand in parsed_candidates:
        if len(kept) >= 1 + max_subqueries:
            break
        cn = norm_vi(cand)
        if not cn or cn in seen_norm or len(cand) < 5 or len(cand) > 260:
            continue
        cand_nums = set(DIGIT_RE.findall(cand))
        if any(m not in orig_nums and m.replace(",", ".") not in orig_nums for m in cand_nums):
            dropped_num += 1
            continue
        if orig_toks and not (_content_tokens(cand) & orig_toks):
            dropped_drift += 1
            continue
        kept.append(cand)
        seen_norm.add(cn)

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
    per_q_scores: list[dict[str, float]] = []
    per_q_top_docs: list[set[str]] = []
    all_docs: set[str] = set()
    vis_w = 1.0 if use_visual else 0.0
    bm_w = 1.0 if bm25_index is not None else 0.0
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
    base_rel: dict[str, float] = {}
    for d in all_docs:
        s0 = per_q_scores[0].get(d, 0.0)
        if has_subqs:
            sub_max = max((m.get(d, 0.0) for m in per_q_scores[1:]), default=0.0)
            base_rel[d] = 0.65 * s0 + 0.35 * sub_max
        else:
            base_rel[d] = s0
    return base_rel, per_q_top_docs


def _is_redundant_doc(
    doc_id: str,
    selected_ids: list[str],
    embeddings_by_id: dict[str, np.ndarray] | None,
    threshold: float,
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
    best_doc: str | None = None
    best_util = -1.0
    best_rel = 0.0
    for d in remaining:
        rel = base_rel[d]
        new_cov = sum(1 for qi in subq_indices if qi not in covered_qs and d in per_q_top_docs[qi])
        util = rel * (1.0 + coverage_bonus * new_cov)
        if util > best_util or (abs(util - best_util) < 1e-9 and rel > best_rel):
            best_util, best_doc, best_rel = util, d, rel
    return best_doc, best_rel


def retrieve_evidence_aware(
    query_vi: str,
    subqueries: list[str] | None,
    visual_ranked_by_query: dict[str, list[str]],
    bm25_index: VietnameseBM25Index | None,
    *,
    embeddings_by_id: dict[str, np.ndarray] | None = None,
    ocr_by_id: dict[str, str] | None = None,
    use_visual: bool = True,
    rrf_k: int = 60,
    bm25_top_k: int = 25,
    top_n: int = 10,
    min_images: int = 1,
    max_images: int = 4,
    single_margin_ratio: float = 0.80,
    multi_margin_ratio: float = 0.72,
    coverage_bonus: float = 0.35,
    redundancy_cosine_threshold: float = 0.96,
    enable_distractor_suppression: bool = True,
    total_pixel_budget: int = 1_200_000,
    per_image_min_pixels: int = 200_704,
) -> dict[str, Any]:
    """Multi-subquery hybrid retrieval with greedy coverage selection & sharp-margin pruning."""
    del ocr_by_id
    qs = list(dict.fromkeys(q for q in (subqueries or [query_vi]) if q and q.strip())) or [query_vi]
    has_subqs = len(qs) > 1
    is_multi_cue = has_subqs or is_multi_image_query_cue(qs[0])
    base_rel, per_q_top_docs = _score_subqueries(
        qs,
        visual_ranked_by_query,
        bm25_index,
        use_visual=use_visual,
        rrf_k=rrf_k,
        bm25_top_k=bm25_top_k,
        top_n=top_n,
    )
    ranked_pool = sorted(base_rel.items(), key=lambda x: (-x[1], x[0]))
    top1_rel = ranked_pool[0][1] if ranked_pool else 0.0
    pixel_cap = max(1, total_pixel_budget // max(per_image_min_pixels, 1))
    effective_max = min(max_images, pixel_cap, len(ranked_pool))
    target_min = max(1, min(min_images, effective_max))
    if is_multi_cue:
        target_min = max(target_min, min(2, effective_max))

    selected_ids: list[str] = []
    selected_scores: list[float] = []
    dropped_redundant: list[str] = []
    covered_qs: set[int] = set()
    remaining = [d for d, _ in ranked_pool]
    subq_indices = list(range(1, len(qs))) if has_subqs else [0]
    margin_ratio = multi_margin_ratio if is_multi_cue else single_margin_ratio

    while remaining and len(selected_ids) < effective_max:
        best_doc, best_rel = _pick_next_candidate(
            remaining, base_rel, per_q_top_docs, subq_indices, covered_qs, coverage_bonus
        )
        if best_doc is None:
            break
        remaining.remove(best_doc)
        if enable_distractor_suppression and len(selected_ids) >= target_min and top1_rel > 0.0:
            covers_new = any(qi not in covered_qs and best_doc in per_q_top_docs[qi] for qi in subq_indices)
            if best_rel < top1_rel * margin_ratio and not covers_new:
                continue
        if len(selected_ids) >= target_min and _is_redundant_doc(
            best_doc, selected_ids, embeddings_by_id, redundancy_cosine_threshold
        ):
            dropped_redundant.append(best_doc)
            continue
        selected_ids.append(best_doc)
        selected_scores.append(round(best_rel, 6))
        covered_qs.update(qi for qi in subq_indices if best_doc in per_q_top_docs[qi])

    if not selected_ids and ranked_pool:
        selected_ids.append(ranked_pool[0][0])
        selected_scores.append(round(ranked_pool[0][1], 6))

    return {
        "ranked": [(d, round(s, 6)) for d, s in ranked_pool[:top_n]],
        "selected_ids": selected_ids,
        "selected_scores": selected_scores,
        "dropped_redundant": dropped_redundant,
        "covered_subqueries": sorted(covered_qs),
        "is_multi_cue": is_multi_cue,
        "effective_k": len(selected_ids),
    }
