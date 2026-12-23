"""Offline GT-free multi-hop Multimodal RAG ablation components (R1, R2, R3).

Used strictly by offline ablation benchmarks (`offline/evaluation/validation/multihop_rag.py`)
and unit tests. Kept outside production `src/vietmedia/` because none of R1/R2/R3 were
promoted over the locked `E0 + R1_ocr_bm25 (fixed_k3)` baseline (`ae553209df8448dd`).

- R1: Selective Query Decomposition with strict anti-drift & no-invented-number checks.
- R2: Evidence-Aware Retrieval combining SigLIP-2 + cached Vietnamese OCR-BM25 across
      sub-queries with greedy coverage gain, near-duplicate pruning, and sharp-margin
      distractor suppression (`k_eff in [1, 4]`, zero GT leakage).
- R3: Evidence-Conditioned Reasoning using at most ONE joint extraction pass across
      multi-image/arithmetic candidates to drop irrelevant distractors and verify explicit
      arithmetic via a restricted AST evaluator, while preserving `FullCorpus_final`'s
      exact concise `option_c_direct_wrapper` answer format.
"""
from __future__ import annotations

import ast
import json
import operator
import re
import unicodedata
from typing import Any

import numpy as np

from src.vietmedia.retrieval.hybrid import VietnameseBM25Index, tokenize_vi

from src.vietmedia.qa.rag import hybrid_retrieve_rrf, is_multi_image_query_cue

_DIGIT_RE = re.compile(r"\d+(?:[.,]\d+)?")
_YEAR_RE = re.compile(r"\b(?:19|20)\d{2}\b")
_DATE_RE = re.compile(r"\b\d{1,2}/\d{1,2}(?:/\d{2,4})?\b")
_STOP_VI = frozenset({
    "là", "gì", "của", "trong", "và", "các", "những", "có", "được", "cho",
    "về", "theo", "từ", "đến", "ở", "tại", "nào", "bao", "nhiêu", "một",
    "hai", "ba", "này", "đó", "hình", "ảnh", "với", "trên", "dưới", "khi",
})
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
_REASON_ARITH_CUES = (
    "tổng ",
    "chênh lệch",
    "nhiều hơn",
    "ít hơn",
    "gấp mấy",
    "cao hơn",
    "thấp hơn",
    "hơn hay kém",
    "tăng bao nhiêu",
    "giảm bao nhiêu",
    "trung bình",
    "hiệu số",
)
_SAFE_BINOPS: dict[type[ast.operator], Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}
_SAFE_UNARYOPS: dict[type[ast.unaryop], Any] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def _norm_vi(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", str(text or "")).lower().split())


def _content_tokens(text: str) -> set[str]:
    return {t for t in tokenize_vi(text) if len(t) >= 2 and t not in _STOP_VI}


def _canonical_num_set(text: str) -> set[str]:
    out: set[str] = set()
    for m in _DIGIT_RE.findall(str(text or "")):
        norm = m.replace(".", "").replace(",", ".") if m.count(".") >= 1 and m.count(",") == 0 and len(m.split(".")[-1]) == 3 else m.replace(",", ".")
        out.add(norm.lstrip("0") or "0")
        out.add(m.replace(",", "."))
        out.add(m)
    return out


# ---------------------------------------------------------------------------
# R1: Selective Query Decomposition (anti-drift, zero invented numbers)
# ---------------------------------------------------------------------------


def needs_decomposition(question_vi: str) -> bool:
    """GT-free detector identifying compound, comparative, or multi-entity Vietnamese queries."""
    q = f" {_norm_vi(question_vi)} "
    if any(cue in q for cue in _DECOMP_CUES):
        return True
    if len(set(_YEAR_RE.findall(q))) >= 2 or len(set(_DATE_RE.findall(q))) >= 2:
        return True
    if q.count(";") >= 1:
        return True
    return False


def build_decomposition_prompt(question_vi: str) -> str:
    """Prompt for single-loaded Qwen3-VL (text-only, zero images) to decompose compound queries."""
    return (
        "Hãy phân rã câu hỏi phức tạp sau thành 2 đến 3 truy vấn con ngắn gọn tiếng Việt, "
        "mỗi truy vấn tìm MỘT thực thể/mốc thời gian/chỉ số riêng biệt.\n"
        "YÊU CẦU:\n"
        "- Giữ NGUYÊN thực thể, con số, ngày tháng và đơn vị từ câu hỏi gốc.\n"
        "- TUYỆT ĐỐI không bịa thêm số liệu hay sự kiện không có trong câu hỏi.\n"
        "- Chỉ trả về JSON array các chuỗi, ví dụ: [\"truy vấn 1\", \"truy vấn 2\"].\n"
        f"Câu hỏi: {question_vi}"
    )


def _deterministic_clause_split(question_vi: str) -> list[str]:
    """Conservative rule-based fallback splitting only on explicit conjunctions/semicolons."""
    q = " ".join(str(question_vi or "").split())
    parts = [p.strip(" ,;?.") for p in re.split(r"\s+(?:và|so với|hay)\s+|;", q, flags=re.IGNORECASE) if len(p.strip()) >= 8]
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
    orig_nums = _canonical_num_set(orig)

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
    seen_norm = {_norm_vi(orig)}
    dropped_drift = 0
    dropped_num = 0
    for cand in parsed_candidates:
        if len(kept) >= 1 + max_subqueries:
            break
        cn = _norm_vi(cand)
        if not cn or cn in seen_norm or len(cand) < 5 or len(cand) > 260:
            continue
        cand_nums = {m for m in _DIGIT_RE.findall(cand)}
        # Reject any sub-query that introduces a number not present in the original question.
        if any(m not in orig_nums and m.replace(",", ".") not in orig_nums for m in cand_nums):
            dropped_num += 1
            continue
        # Require at least one content-token anchor overlap with the original question.
        if orig_toks and not (_content_tokens(cand) & orig_toks):
            dropped_drift += 1
            continue
        kept.append(cand)
        seen_norm.add(cn)

    meta = {
        "parse_ok": parse_ok,
        "used_fallback": used_fallback,
        "num_subqueries": len(kept) - 1,
        "dropped_drift": dropped_drift,
        "dropped_invented_number": dropped_num,
    }
    return kept, meta


# ---------------------------------------------------------------------------
# R2: Evidence-Aware Retrieval (sub-query coverage + distractor suppression)
# ---------------------------------------------------------------------------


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
    """Multi-subquery hybrid retrieval with greedy coverage selection & sharp-margin pruning.

    Zero ground-truth leakage: uses ONLY query cues, sub-query rankings, visual/BM25 scores,
    and cosine redundancy between candidates.
    """
    qs = list(dict.fromkeys([q for q in (subqueries or [query_vi]) if q and q.strip()]))
    if not qs:
        qs = [query_vi]
    q0 = qs[0]
    has_subqs = len(qs) > 1
    is_multi_cue = has_subqs or is_multi_image_query_cue(q0)

    # 1. Per-query ranking lists (supports pure BM25 mode or hybrid E0 SigLIP-2 + BM25).
    per_q_scores: list[dict[str, float]] = []
    per_q_top_docs: list[set[str]] = []
    all_docs: set[str] = set()
    for q in qs:
        vis_ids = visual_ranked_by_query.get(q, visual_ranked_by_query.get(q0, [])) if use_visual else []
        vis_w = 1.0 if use_visual else 0.0
        bm_w = 1.0 if bm25_index is not None else 0.0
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
        all_docs.update(smap.keys())

    # Normalize original-query vs sub-query relevance blend.
    base_rel: dict[str, float] = {}
    for d in all_docs:
        s0 = per_q_scores[0].get(d, 0.0)
        if has_subqs:
            sub_max = max((m.get(d, 0.0) for m in per_q_scores[1:]), default=0.0)
            base_rel[d] = 0.65 * s0 + 0.35 * sub_max
        else:
            base_rel[d] = s0

    ranked_pool = sorted(base_rel.items(), key=lambda x: (-x[1], x[0]))
    top1_rel = ranked_pool[0][1] if ranked_pool else 0.0

    # 2. Greedy coverage-aware selection with distractor suppression & duplicate pruning.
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
        best_doc = None
        best_util = -1.0
        best_rel = 0.0
        for d in remaining:
            rel = base_rel[d]
            new_cov = sum(1 for qi in subq_indices if qi not in covered_qs and d in per_q_top_docs[qi])
            util = rel * (1.0 + coverage_bonus * new_cov)
            if util > best_util or (abs(util - best_util) < 1e-9 and rel > best_rel):
                best_util = util
                best_doc = d
                best_rel = rel
        if best_doc is None:
            break
        remaining.remove(best_doc)

        # Sharp-margin distractor suppression (never drops below target_min).
        if enable_distractor_suppression and len(selected_ids) >= target_min and top1_rel > 0.0:
            covers_new_subq = any(qi not in covered_qs and best_doc in per_q_top_docs[qi] for qi in subq_indices)
            if best_rel < top1_rel * margin_ratio and not covers_new_subq:
                continue

        # Near-duplicate cosine pruning.
        if embeddings_by_id is not None and best_doc in embeddings_by_id and selected_ids:
            v_cur = embeddings_by_id[best_doc]
            max_sim = max(
                float(np.dot(v_cur, embeddings_by_id[sid]))
                for sid in selected_ids
                if sid in embeddings_by_id
            )
            if max_sim >= redundancy_cosine_threshold and len(selected_ids) >= target_min:
                dropped_redundant.append(best_doc)
                continue

        selected_ids.append(best_doc)
        selected_scores.append(round(best_rel, 6))
        for qi in subq_indices:
            if best_doc in per_q_top_docs[qi]:
                covered_qs.add(qi)

    # Fallback guarantee: never return empty when pool is non-empty.
    if not selected_ids and ranked_pool:
        selected_ids.append(ranked_pool[0][0])
        selected_scores.append(round(ranked_pool[0][1], 6))

    ranked_topn = [(d, round(s, 6)) for d, s in ranked_pool[:top_n]]
    return {
        "ranked": ranked_topn,
        "selected_ids": selected_ids,
        "selected_scores": selected_scores,
        "dropped_redundant": dropped_redundant,
        "covered_subqueries": sorted(covered_qs),
        "is_multi_cue": is_multi_cue,
        "effective_k": len(selected_ids),
    }


# ---------------------------------------------------------------------------
# R3: Evidence-Conditioned Reasoning (joint extraction + safe AST math)
# ---------------------------------------------------------------------------


def needs_evidence_conditioning(question_vi: str, num_images: int) -> bool:
    """Trigger joint extraction/filtering only for multi-image or arithmetic/comparative cases."""
    if num_images >= 2:
        return True
    q = f" {_norm_vi(question_vi)} "
    return any(cue in q for cue in _REASON_ARITH_CUES)


def build_evidence_extract_prompt(question_vi: str, evidence_ids: list[str]) -> str:
    """Single joint VLM extraction prompt across all supplied images (NOT k separate calls!)."""
    tags = ", ".join(evidence_ids)
    return (
        f"Bạn được cung cấp {len(evidence_ids)} hình ảnh theo thứ tự: {tags}.\n"
        "Với MỖI ảnh, ghi đúng 1 dòng ngắn gọn trích số liệu/thông tin trực tiếp trả lời câu hỏi, "
        "hoặc ghi `KHÔNG CÓ` nếu ảnh không liên quan.\n"
        "Nếu cần tính toán số học, thêm dòng cuối: `EXPR: <biểu thức chỉ gồm số và + - * / ()>`.\n"
        "Không bịa số. Định dạng:\n"
        + "\n".join(f"[{eid}]: ..." for eid in evidence_ids)
        + f"\nCâu hỏi: {question_vi}"
    )


def parse_evidence_extraction(raw_text: str, evidence_ids: list[str]) -> dict[str, Any]:
    """Parse joint per-image notes, classify relevant vs distractor IDs, and extract optional EXPR."""
    valid_set = set(evidence_ids)
    notes: dict[str, str] = {}
    expr: str | None = None
    for line in str(raw_text or "").splitlines():
        s = line.strip()
        if not s:
            continue
        m_expr = re.match(r"^(?:EXPR|BIỂU THỨC)\s*:\s*(.+)$", s, flags=re.IGNORECASE)
        if m_expr:
            expr = m_expr.group(1).strip().strip("`")
            continue
        m_ev = re.match(r"^\[?(ev_\d+)\]?\s*:\s*(.+)$", s, flags=re.IGNORECASE)
        if m_ev and m_ev.group(1).lower() in valid_set:
            notes[m_ev.group(1).lower()] = m_ev.group(2).strip()

    absent_tokens = ("không có", "khong co", "không liên quan", "n/a", "none")
    relevant_ids: list[str] = []
    dropped_distractors: list[str] = []
    for eid in evidence_ids:
        note = notes.get(eid)
        if note is None:
            # Conservative: unmentioned image stays kept unless explicitly marked absent.
            relevant_ids.append(eid)
            continue
        nlow = _norm_vi(note)
        if nlow in absent_tokens or nlow.startswith("không có"):
            dropped_distractors.append(eid)
        else:
            relevant_ids.append(eid)

    all_absent = bool(evidence_ids) and len(dropped_distractors) == len(evidence_ids)
    return {
        "notes": notes,
        "relevant_ids": relevant_ids,
        "dropped_distractors": dropped_distractors,
        "all_absent": all_absent,
        "expr": expr,
        "parsed_count": len(notes),
    }


def _eval_ast_node(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_ast_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_UNARYOPS:
        return float(_SAFE_UNARYOPS[type(node.op)](_eval_ast_node(node.operand)))
    if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_BINOPS:
        left = _eval_ast_node(node.left)
        right = _eval_ast_node(node.right)
        if isinstance(node.op, ast.Div) and abs(right) < 1e-12:
            raise ZeroDivisionError("division by zero")
        return float(_SAFE_BINOPS[type(node.op)](left, right))
    raise ValueError(f"Disallowed AST node: {type(node).__name__}")


def safe_eval_arithmetic(expr: str, source_text: str) -> str | None:
    """Safely evaluate simple arithmetic ONLY when every operand appears in extracted observations."""
    if not expr or len(expr) > 80:
        return None
    # Normalize Vietnamese decimal commas only inside number tokens (`12,5 -> 12.5`).
    clean = re.sub(r"(\d),(\d)", r"\1.\2", expr.strip())
    clean = clean.replace("×", "*").replace("÷", "/").replace("−", "-")
    if not re.fullmatch(r"[0-9+\-*/().\s]+", clean):
        return None
    operands = _DIGIT_RE.findall(clean)
    if len(operands) < 2:
        return None
    # Grounding guard: every operand must be backed by the extracted observation text.
    src_nums = _canonical_num_set(source_text)
    if any(op not in src_nums and (op.lstrip("0") or "0") not in src_nums for op in operands):
        return None
    try:
        tree = ast.parse(clean, mode="eval")
        val = _eval_ast_node(tree)
    except (SyntaxError, ValueError, ZeroDivisionError, OverflowError):
        return None
    if not np.isfinite(val):
        return None
    return str(int(round(val))) if abs(val - round(val)) < 1e-9 else f"{val:.4f}".rstrip("0").rstrip(".")


def build_conditioned_qa_question(
    question_vi: str,
    notes: dict[str, str],
    kept_ids: list[str],
    calc_result: str | None = None,
) -> str:
    """Augment question lightly with verified source-linked facts while keeping option_c_direct_wrapper."""
    lines = [f"- [{eid}]: {notes[eid][:180]}" for eid in kept_ids if eid in notes]
    if calc_result is not None:
        lines.append(f"- [kiểm chứng phép tính]: {calc_result}")
    if not lines:
        return question_vi
    return f"{question_vi}\n(Bằng chứng liên quan:\n" + "\n".join(lines) + ")"
