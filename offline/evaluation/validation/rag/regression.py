"""Zero-tuning RAG regression suite against the locked RuntimePolicy on observed frozen_50."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from offline.evaluation import normalize_qa_items, summarize_qa_predictions
from src.vietmedia.config import OCRPolicyConfig, ReleaseLock, RetrievalPolicyConfig, RuntimePolicy
from src.vietmedia.grounding import EvidenceCandidate
from src.vietmedia.serving.runtime import AIRuntime

from ..common import compute_paired_bootstrap_ci, find_input_file, sha256_file
from .candidates import _evaluate_candidate_rankings, enrich_answer_sources_from_raw, select_candidates_by_policy
from .gallery_prep import _prepare_gallery_and_rankings
from .regression_ops import _build_frozen_gates, _build_frozen_section, _score_frozen_selective
from .scoring import _eval_v0_qa


def _build_oracle_candidates(items: list[dict[str, Any]], ocr_by_id: dict[str, str]) -> list[list[EvidenceCandidate]]:
    return [
        [
            EvidenceCandidate(
                evidence_id=p,
                source_id=p,
                score=1.0,
                rank=r,
                modality="oracle",
                parent_id=p,
                text_snippet=ocr_by_id.get(p, "")[:200],
            )
            for r, p in enumerate(it["image_paths"], start=1)
        ]
        for it in items
    ]


def _run_frozen_qa_plans(
    rt: AIRuntime,
    items: list[dict[str, Any]],
    prep: dict[str, Any],
    frozen_root: Path,
    ret_cfg: RetrievalPolicyConfig,
    active_feed: list[list[EvidenceCandidate]],
) -> tuple[Any, ...]:
    oracle_preds, oracle_meta = _eval_v0_qa(
        rt,
        items,
        _build_oracle_candidates(items, prep["ocr_by_id"]),
        prep["path_by_rel"],
        frozen_root,
        group_name="oracle_qa_s",
        qa_mode="QA-S",
    )
    oracle_by_qid = {r["question_id"]: r["anls"] for r in oracle_preds}
    v0_r0_preds, v0_r0_meta = _eval_v0_qa(
        rt,
        items,
        [c[:3] for c in prep["r0_cands"]],
        prep["path_by_rel"],
        frozen_root,
        group_name="v0_r0_global_k3",
        qa_mode="QA-C0",
        oracle_by_qid=oracle_by_qid,
    )
    active_preds, active_meta = _eval_v0_qa(
        rt,
        items,
        active_feed,
        prep["path_by_rel"],
        frozen_root,
        group_name=f"v0_frozen_{ret_cfg.strategy}_{ret_cfg.selection_policy}",
        qa_mode="QA-C1",
        oracle_by_qid=oracle_by_qid,
    )
    return oracle_preds, oracle_meta, v0_r0_preds, v0_r0_meta, active_preds, active_meta


def _select_frozen_active_feed(
    prep: dict[str, Any], items: list[dict[str, Any]], ret_cfg: RetrievalPolicyConfig
) -> tuple[Any, list[list[EvidenceCandidate]]]:
    ranked_map = {
        "r0_global_visual": prep["r0_cands"],
        "r1_ocr_bm25": prep["r1_cands"],
        "r2_rrf": prep["r2_cands"],
        "r2_rrf_hybrid": prep["r2_cands"],
    }
    chosen_ranked = ranked_map.get(ret_cfg.strategy, prep["r2_cands"])
    active_feed = [
        select_candidates_by_policy(
            c,
            it["question"],
            policy=ret_cfg.selection_policy,
            top_k=ret_cfg.top_k,
            ocr_by_id=prep["ocr_by_id"],
            score_ratio_threshold=ret_cfg.score_ratio_threshold,
        )
        for c, it in zip(chosen_ranked, items)
    ]
    return chosen_ranked, active_feed


def _load_frozen_prep_and_feed(rt: AIRuntime, work_dir: Path) -> tuple[Any, ...]:
    frozen_qa = find_input_file("frozen_qa.json", "vms-viinfographic-test")
    items = enrich_answer_sources_from_raw(
        normalize_qa_items(json.loads(frozen_qa.read_text(encoding="utf-8"))), frozen_qa.parent
    )
    rp: RuntimePolicy | None = rt.runtime_policy
    ret_cfg, ocr_cfg = (
        rp.retrieval if rp is not None else RetrievalPolicyConfig(),
        rp.ocr if rp is not None else OCRPolicyConfig(),
    )
    prep = _prepare_gallery_and_rankings(
        rt,
        items,
        frozen_qa.parent,
        work_dir / f"ocr_cache_v3_frozen_50_{ocr_cfg.backend}.json",
        ocr_backend=ocr_cfg.backend,
        max_gallery_images=250,
        gallery_seed=42,
        rrf_k=ret_cfg.rrf_k,
        bm25_top_k=ret_cfg.bm25_top_k,
        visual_weight=ret_cfg.visual_weight,
        bm25_weight=ret_cfg.bm25_weight,
    )
    chosen_ranked, active_feed = _select_frozen_active_feed(prep, items, ret_cfg)
    return frozen_qa, items, rp, ret_cfg, ocr_cfg, prep, chosen_ranked, active_feed


def _build_frozen_outputs(
    rt: AIRuntime,
    rp: RuntimePolicy | None,
    ret_cfg: RetrievalPolicyConfig,
    ocr_cfg: OCRPolicyConfig,
    prep: dict[str, Any],
    items: list[dict[str, Any]],
    chosen_ranked: Any,
    active_feed: list[list[EvidenceCandidate]],
    qa_plans: tuple[Any, ...],
    sel_out: tuple[Any, ...],
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    op, om, rp0, rm0, ap, am = qa_plans
    sel_report, cov, comb_ref, neg_preds = sel_out
    osum, r0sum, asum = summarize_qa_predictions(op), summarize_qa_predictions(rp0), summarize_qa_predictions(ap)
    ret_act = _evaluate_candidate_rankings(items, chosen_ranked, active_feed)
    pvr0 = compute_paired_bootstrap_ci([r["anls"] for r in ap], [r["anls"] for r in rp0], seed=42)
    gates = _build_frozen_gates(
        ret_cfg.strategy, ret_cfg.selection_policy, ret_act, asum, r0sum, osum, pvr0, comb_ref, cov
    )
    section, perf = _build_frozen_section(
        rt,
        rp,
        ret_cfg,
        ocr_cfg,
        prep=prep,
        ret_active=ret_act,
        oracle_sum=osum,
        r0_sum=r0sum,
        active_sum=asum,
        active_meta=am,
        v0_r0_meta=rm0,
        oracle_meta=om,
        paired_vs_r0=pvr0,
        active_preds=ap,
        sel_report=sel_report,
    )
    return {"section": section, "gates": gates}, perf, op + rp0 + ap + neg_preds


def run_rag_regression_suite(
    rt: AIRuntime, torch_mod: Any, lock: ReleaseLock, work_dir: Path
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]], dict[str, str]]:
    """Run strictly zero-tuning regression on frozen_50 using the locked RuntimePolicy."""
    del torch_mod, lock
    frozen_qa, items, rp, ret_cfg, ocr_cfg, prep, chosen_ranked, active_feed = _load_frozen_prep_and_feed(rt, work_dir)
    qa_plans = _run_frozen_qa_plans(rt, items, prep, frozen_qa.parent, ret_cfg, active_feed)
    sel_out = _score_frozen_selective(rt, rp, items, active_feed, qa_plans[4], prep, frozen_qa.parent)
    body, perf, preds = _build_frozen_outputs(
        rt, rp, ret_cfg, ocr_cfg, prep, items, chosen_ranked, active_feed, qa_plans, sel_out
    )
    return body, perf, preds, {"frozen_50_json": sha256_file(frozen_qa)}
