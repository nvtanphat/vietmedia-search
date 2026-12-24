"""Policy writing, OCR cache loading, negative pairs, and cached RAG parity scoring."""

from __future__ import annotations

import gc
import json
from pathlib import Path
from typing import Any

from PIL import Image

from offline.evaluation import load_ocr_cache_texts, score_qa_prediction, summarize_qa_predictions, write_json
from src.vietmedia.grounding import EvidenceItem
from src.vietmedia.perception import VietnameseOCRAdapter, format_ocr_context
from src.vietmedia.qa import (
    hybrid_retrieve_rrf,
)
from src.vietmedia.retrieval import normalize_query_vi
from src.vietmedia.serving.runtime import AIRuntime

from ..common import sha256_file

# Canonical train_e2 artifact SHA-256 (model.save_pretrained with metadata={'format':'pt'}).
# Note: eval_final b6dae225 re-saved via save_file() without header metadata -> d16fff30...;
# all 434 tensors (31,997,952 bytes) are bit-identical (raw_data_sha256=ae7e9a9dc896c2d64933fe03a82ba8bf4aa5735e49c57c4578628d3a38ffb1c7).
E2_EXPECTED_SHA256 = "88334f528d63a55069abb0e3ac2e256c4b712cb7c307ea6729dd18a582b11ee7"
FULL_SELECTIVE_KEYS = [
    "top1_visual",
    "visual_margin",
    "ocr_overlap",
    "bm25_top1_norm",
    "mean_logprob",
    "source_coverage",
    "evidence_agreement",
    "is_sufficient",
    "is_insufficient",
    "is_supported",
    "is_contradicted",
    "is_ver_insufficient",
]


def write_candidate_policy(
    base_policy_raw: dict[str, Any],
    dest: Path,
    *,
    policy_id: str,
    adapter_path: Path,
    adapter_sha256: str,
    generation_tag: str,
    strategy: str = "r1_ocr_bm25",
    mode: str = "bm25",
) -> Path:
    raw = json.loads(json.dumps(base_policy_raw))
    raw["policy_id"] = policy_id
    raw["retrieval"] = {
        **raw["retrieval"],
        "strategy": strategy,
        "mode": mode,
        "effective_adapter_path": str(adapter_path),
        "effective_adapter_sha256": adapter_sha256,
        "embedding_generation_tag": generation_tag,
    }
    write_json(dest, raw)
    return dest


def find_e2_adapter_weights() -> Path:
    cands = sorted(Path("/kaggle/input").rglob("adapter_model.safetensors"))
    for p in cands:
        if "e2" in str(p).lower() and "vms-info-candidates-private" in str(p).lower():
            return p
    for p in cands:
        if sha256_file(p) == E2_EXPECTED_SHA256:
            return p
    raise FileNotFoundError(f"Could not locate E2 candidate adapter ({E2_EXPECTED_SHA256[:12]}...) under /kaggle/input")


def load_or_extract_ocr(
    img_ids: list[str], root: Path, backend: str, min_conf: float, max_chars: int
) -> dict[str, str]:
    ocr_map = load_ocr_cache_texts(Path("/kaggle/input"), allowed_ids=set(img_ids), skip_empty=True)
    missing = [gid for gid in img_ids if gid not in ocr_map]
    if missing:
        ad = VietnameseOCRAdapter(lang="vi", backend=backend, max_side=1280)
        ad.load()
        for gid in missing:
            spans = ad.extract_text(root / gid)
            ocr_map[gid] = format_ocr_context(spans, source_image_id=None, min_confidence=min_conf, max_chars=max_chars)
        del ad
        gc.collect()
    return {gid: ocr_map.get(gid, "") for gid in img_ids}


def build_verified_neg_pairs(
    items: list[dict[str, Any]], gal_ids: list[str], ocr_by_id: dict[str, str], bm25: Any, limit: int = 16
) -> list[dict[str, Any]]:
    """Construct verified cross-topic negatives with zero GT overlap and zero BM25 top-15 hit."""
    out: list[dict[str, Any]] = []
    for it in items:
        if len(out) >= limit:
            break
        gt = set(it["image_paths"])
        bm_top = {d for d, _ in bm25.search(it["question"], top_k=15)}
        picked: list[str] = []
        q_toks = set(normalize_query_vi(it["question"]).split())
        for gid in reversed(gal_ids):
            if gid in gt or gid in bm_top:
                continue
            d_toks = set(normalize_query_vi(ocr_by_id.get(gid, "")).split())
            if len(q_toks & d_toks) <= 1:
                picked.append(gid)
                if len(picked) == 2:
                    break
        if len(picked) == 2:
            out.append(
                {
                    "question_id": f"neg_{it['question_id']}",
                    "question": it["question"],
                    "image_paths": picked,
                    "is_negative": True,
                }
            )
    return out


def _build_top3_strategies(
    items: list[dict[str, Any]],
    bm25: Any,
    pq_e0: list[dict[str, Any]],
    pq_e2: list[dict[str, Any]],
) -> dict[str, list[list[str]]]:
    return {
        "oracle": [list(it["image_paths"]) for it in items],
        "R1_ocr_bm25_k3": [[d for d, _ in bm25.search(it["question"], top_k=20)][:3] for it in items],
        "R0_visual_E0_k3": [r["top_k_docs"][:3] for r in pq_e0],
        "R0_visual_E2_k3": [r["top_k_docs"][:3] for r in pq_e2],
        "R2_rrf_E0_k3": [
            [d for d, _ in hybrid_retrieve_rrf(it["question"], r["top_k_docs"][:20], bm25, rrf_k=60, top_n=10)][:3]
            for it, r in zip(items, pq_e0)
        ],
        "R2_rrf_E2_k3": [
            [d for d, _ in hybrid_retrieve_rrf(it["question"], r["top_k_docs"][:20], bm25, rrf_k=60, top_n=10)][:3]
            for it, r in zip(items, pq_e2)
        ],
    }


def _eval_cached_item(
    rt: AIRuntime,
    split_name: str,
    stag: str,
    it: dict[str, Any],
    chosen: list[str],
    root: Path,
    ocr_m: dict[str, str],
    gen_cache: dict[tuple[str, tuple[str, ...]], tuple[Any, float]],
) -> dict[str, Any]:
    ck = (str(it["question_id"]), tuple(chosen))
    if ck not in gen_cache:
        imgs = [Image.open(root / rel).convert("RGB") for rel in chosen]
        ev = [EvidenceItem(f"ev_{k}", rel, "image", ocr_text=ocr_m.get(rel) or None) for k, rel in enumerate(chosen)]
        resp = rt.answer_qa(
            question_vi=it["question"],
            images=imgs,
            evidence=ev,
            qa_mode="QA-S" if stag == "oracle" else "QA-C0",
            return_logprobs=True,
        )
        gen_cache[ck] = (resp, float(resp.latency_ms))
    resp, lt = gen_cache[ck]
    aud = resp.grounding_audit
    sc = score_qa_prediction(
        it,
        pred_answer=resp.answer_vi,
        status=resp.status,
        latency_ms=lt,
        validation_error=resp.validation_error,
        citation_reference_valid=bool(aud.citation_reference_valid) if aud else False,
        citation_complete=bool(aud.citation_complete) if aud else False,
        semantic_claim_support_status="unannotated_not_evaluated",
    )
    sc["suite_group"] = f"{split_name}:{stag}"
    sc["supplied_images"] = chosen
    sc["mean_logprob"] = resp.mean_logprob
    return sc


def eval_split_rag_cached(
    rt: AIRuntime,
    split_name: str,
    items: list[dict[str, Any]],
    root: Path,
    ocr_m: dict[str, str],
    bm25: Any,
    pq_e0: list[dict[str, Any]],
    pq_e2: list[dict[str, Any]],
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    """Evaluate all 6 RAG/Oracle strategies through AIRuntime with deterministic generation cache."""
    top3_by_strat = _build_top3_strategies(items, bm25, pq_e0, pq_e2)
    gen_cache: dict[tuple[str, tuple[str, ...]], tuple[Any, float]] = {}
    out_metrics: dict[str, Any] = {}
    all_preds: list[dict[str, Any]] = []
    by_strat_preds: dict[str, list[dict[str, Any]]] = {}
    for stag, lists in top3_by_strat.items():
        rows = [
            _eval_cached_item(rt, split_name, stag, it, chosen, root, ocr_m, gen_cache)
            for it, chosen in zip(items, lists)
        ]
        by_strat_preds[stag] = rows
        all_preds.extend(rows)
        out_metrics[stag] = summarize_qa_predictions(rows)["overall"]
    return out_metrics, all_preds, by_strat_preds


def build_activation_summary(
    e0: dict[str, Any], e2_ret: dict[str, Any], base_probe_t: Any, mean_cos: Any, min_cos: Any
) -> dict[str, Any]:
    """Summarize E0 vs E2 adapter activation and cosine distances."""
    return {
        "e0_loaded_sha": e0["meta"]["loaded_retrieval_adapter_sha256"],
        "e0_effective_sha": e0["meta"]["effective_retrieval_adapter_sha256"],
        "e0_adapter_active": e0["meta"]["retrieval_adapter_active"],
        "e2_loaded_sha": e2_ret["e2_meta"]["loaded_retrieval_adapter_sha256"],
        "e2_effective_sha": e2_ret["e2_meta"]["effective_retrieval_adapter_sha256"],
        "e2_adapter_active": e2_ret["e2_meta"]["retrieval_adapter_active"],
        "base_vs_e0_text_mean_cos": round(mean_cos(base_probe_t, e0["probe_t"]), 6),
        "base_vs_e2_text_mean_cos": round(mean_cos(base_probe_t, e2_ret["e2_probe_t"]), 6),
        "e0_vs_e2_text_mean_cos": round(mean_cos(e0["probe_t"], e2_ret["e2_probe_t"]), 6),
        "e0_vs_e2_image_min_cos": round(min_cos(e0["probe_i"], e2_ret["e2_probe_i"]), 6),
        "airuntime_vs_direct_e2_text_min_cos": round(e2_ret["rt_vs_direct_min_cos"], 6),
        "e0_active_generation": e0["gen"],
        "e2_active_generation": e2_ret["e2_gen"],
        "cache_isolated": e2_ret["cache_isolated"],
        "e0_cache_first_hit": e0["cache_first_hit"],
    }


def collect_parity_gates(
    build_fn: Any,
    ctx: dict[str, Any],
    activation: dict[str, Any],
    qa: dict[str, Any],
    e2_ret: dict[str, Any],
    api_contract: dict[str, Any],
    peak_res_ratio: float,
    cleanup: dict[str, float],
) -> list[dict[str, Any]]:
    """Invoke parity gate builder with unpacked context."""
    return build_fn(
        ctx["fail_closed"],
        ctx["cg"],
        ctx["ic"],
        activation,
        ctx["e0_sha"],
        ctx["e2_sha"],
        qa["e2_meta"],
        ctx["lock"],
        e2_ret["rt_vs_direct_min_cos"],
        e2_ret["cache_isolated"],
        api_contract,
        e2_ret["e2_gen"],
        e2_ret["ov_t2i_e2"],
        e2_ret["ov_i2t_e2"],
        e2_ret["ms_t2v_e2"],
        qa["f50_rag"],
        e2_ret["f50_m_e2"],
        peak_res_ratio,
        cleanup,
    )
