"""RAG parity ablation suite on dev_60 (OCR head-to-head, same-V0 R0/R1/R2, counterfactuals, A0-A3)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from offline.evaluation import normalize_qa_items
from src.vietmedia.config import ReleaseLock
from src.vietmedia.grounding import EvidenceCandidate
from src.vietmedia.serving.runtime import AIRuntime

from ..common import find_input_file, sha256_file
from ..counterfactual import attribute_counterfactual_gaps, run_ocr_backend_benchmark
from .ablation_reports import build_ablation_section
from .ablation_stages import run_counterfactual_stage, run_selective_stage, select_dev_winner
from .candidates import _evaluate_candidate_rankings, enrich_answer_sources_from_raw
from .gallery_prep import _prepare_gallery_and_rankings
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


def _run_v0_strategy_baselines(
    rt: AIRuntime, items: list[dict[str, Any]], prep: dict[str, Any], data_root: Path, oracle_by_qid: dict[str, float]
) -> tuple[Any, ...]:
    r0_k3, r1_k3, r2_k3 = (
        [c[:3] for c in prep["r0_cands"]],
        [c[:3] for c in prep["r1_cands"]],
        [c[:3] for c in prep["r2_cands"]],
    )
    path_by_rel = prep["path_by_rel"]
    kw = {"path_by_rel": path_by_rel, "qa_root": data_root, "oracle_by_qid": oracle_by_qid}
    v0_r0 = _eval_v0_qa(rt, items, r0_k3, **kw, group_name="v0_r0_global_k3", qa_mode="QA-C0")
    v0_r1 = _eval_v0_qa(rt, items, r1_k3, **kw, group_name="v0_r1_bm25_k3", qa_mode="QA-C1")
    v0_r2 = _eval_v0_qa(rt, items, r2_k3, **kw, group_name="v0_r2_rrf_k3", qa_mode="QA-C1")
    ret_ablation = {
        "R0_global_visual_k3": _evaluate_candidate_rankings(items, prep["r0_cands"], r0_k3),
        "R1_ocr_bm25_k3": _evaluate_candidate_rankings(items, prep["r1_cands"], r1_k3),
        "R2_rrf_hybrid_k3": _evaluate_candidate_rankings(items, prep["r2_cands"], r2_k3),
    }
    return r0_k3, r1_k3, r2_k3, v0_r0, v0_r1, v0_r2, ret_ablation


def _collect_all_ablation_preds(
    oracle_preds: list[dict[str, Any]],
    v0_r0: Any,
    v0_r1: Any,
    active_preds: list[dict[str, Any]],
    rel_only_preds: list[dict[str, Any]],
    res_low_preds: list[dict[str, Any]],
    res_high_preds: list[dict[str, Any]],
    neg_preds: list[dict[str, Any]],
    sel_policies: dict[str, Any],
    winner_sel_pol: str,
) -> list[dict[str, Any]]:
    all_preds = (
        oracle_preds + v0_r0[0] + v0_r1[0] + active_preds + rel_only_preds + res_low_preds + res_high_preds + neg_preds
    )
    for pol, (_f, p_rows, _m) in sel_policies.items():
        if pol != winner_sel_pol:
            all_preds.extend(p_rows)
    return all_preds


def _run_ablation_post_selection(
    rt: AIRuntime,
    lock: ReleaseLock,
    items: list[dict[str, Any]],
    prep: dict[str, Any],
    data_root: Path,
    work_dir: Path,
    oracle_preds: list[dict[str, Any]],
    oracle_by_qid: dict[str, float],
    wt: tuple[Any, ...],
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]], tuple[Any, ...]]:
    path_by_rel = prep["path_by_rel"]
    rel_only_preds, res_low_preds, res_low_meta, res_high_preds, res_high_meta = run_counterfactual_stage(
        rt, items, wt[4], wt[5], oracle_preds, oracle_by_qid, path_by_rel, data_root
    )
    sel = run_selective_stage(rt, lock, items, wt[4], wt[5], prep, path_by_rel, data_root, work_dir)
    cf_report = attribute_counterfactual_gaps(
        items,
        oracle_preds=oracle_preds,
        rag_preds=wt[5],
        rel_only_preds=rel_only_preds,
        res_low_preds=res_low_preds,
        res_high_preds=res_high_preds,
        selective_flags=sel["sel_flags_all"],
        cands_by_q=wt[4],
    )
    return cf_report, sel, rel_only_preds, (res_low_preds, res_low_meta, res_high_preds, res_high_meta)


def _load_dev60_and_ocr(
    rt: AIRuntime, dataset_substr: str, split_filename: str, work_dir: Path
) -> tuple[Path, list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    data_file = find_input_file(split_filename, dataset_substr)
    raw_rows = [json.loads(ln) for ln in data_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    items = enrich_answer_sources_from_raw(normalize_qa_items(raw_rows), data_file.parent)
    ocr_cache_p = work_dir / "ocr_cache_v3_dev_60_easyocr.json"
    prep = _prepare_gallery_and_rankings(
        rt, items, data_file.parent, ocr_cache_p, ocr_backend="easyocr", max_gallery_images=250, gallery_seed=42
    )
    path_by_rel, ocr_by_id = prep["path_by_rel"], prep["ocr_by_id"]
    gt_union = sorted({p for it in items for p in it["image_paths"] if p in path_by_rel})
    ocr_lats = prep["ocr_lats_ms"][: len(gt_union)] if prep["ocr_lats_ms"] else []
    ocr_bench = run_ocr_backend_benchmark(
        gt_union, path_by_rel, items, work_dir, easyocr_texts=ocr_by_id, easyocr_lats_ms=ocr_lats, easyocr_device="cuda"
    )
    return data_file, items, prep, ocr_bench


def _build_ablation_sec_kw(
    prep: dict[str, Any],
    ocr_bench: dict[str, Any],
    baselines: tuple[Any, ...],
    wt: tuple[Any, ...],
    post: tuple[Any, ...],
) -> dict[str, Any]:
    r0_k3, r1_k3, r2_k3, v0_r0, v0_r1, v0_r2, ret_ablation = baselines
    cf_report, sel, rel_only_preds, (res_low_preds, res_low_meta, res_high_preds, res_high_meta) = post
    return {
        "prep": prep,
        "ocr_bench": ocr_bench,
        "ret_ablation": ret_ablation,
        "v0_r0": v0_r0,
        "v0_r1": v0_r1,
        "v0_r2": v0_r2,
        "selection_table": wt[7],
        "winner": wt[:7],
        "res_low": (res_low_preds, res_low_meta),
        "res_high": (res_high_preds, res_high_meta),
        "rel_only_preds": rel_only_preds,
        "cf_report": cf_report,
        "sel": sel,
    }


def _eval_ablation_oracle_and_baselines(
    rt: AIRuntime, items: list[dict[str, Any]], prep: dict[str, Any], data_dir: Path
) -> tuple[list[dict[str, Any]], dict[str, Any], tuple[Any, ...], tuple[Any, ...]]:
    path_by_rel, ocr_by_id = prep["path_by_rel"], prep["ocr_by_id"]
    oracle_preds, _ = _eval_v0_qa(
        rt,
        items,
        _build_oracle_candidates(items, ocr_by_id),
        path_by_rel,
        data_dir,
        group_name="oracle_qa_s",
        qa_mode="QA-S",
    )
    oracle_by_qid = {r["question_id"]: r["anls"] for r in oracle_preds}
    baselines = _run_v0_strategy_baselines(rt, items, prep, data_dir, oracle_by_qid)
    r0_k3, r1_k3, r2_k3, v0_r0, v0_r1, v0_r2, ret_ablation = baselines
    wt = select_dev_winner(
        items,
        r0_k3,
        r1_k3,
        r2_k3,
        prep["r2_cands"],
        v0_r0,
        v0_r1,
        v0_r2,
        ret_ablation,
        rt,
        path_by_rel,
        data_dir,
        ocr_by_id,
        oracle_by_qid,
    )
    return oracle_preds, oracle_by_qid, baselines, wt


def run_rag_ablation_suite(
    rt: AIRuntime,
    torch_mod: Any,
    lock: ReleaseLock,
    work_dir: Path,
    *,
    dataset_substr: str = "vms-qlora-corpus-v2",
    split_filename: str = "dev_60.jsonl",
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]], dict[str, str]]:
    """Run Task 1 + Task 2 (OCR) + Task 3 counterfactuals strictly on dev_60."""
    del torch_mod
    data_file, items, prep, ocr_bench = _load_dev60_and_ocr(rt, dataset_substr, split_filename, work_dir)
    oracle_preds, oracle_by_qid, baselines, wt = _eval_ablation_oracle_and_baselines(rt, items, prep, data_file.parent)
    post = _run_ablation_post_selection(
        rt, lock, items, prep, data_file.parent, work_dir, oracle_preds, oracle_by_qid, wt
    )
    sec_kw = {**_build_ablation_sec_kw(prep, ocr_bench, baselines, wt, post), "oracle_preds": oracle_preds}
    section, perf, gates = build_ablation_section(rt, **sec_kw)
    all_preds = _collect_all_ablation_preds(
        oracle_preds,
        baselines[3],
        baselines[4],
        wt[5],
        post[2],
        post[3][0],
        post[3][2],
        post[1]["neg_preds"],
        wt[8],
        wt[2],
    )
    return {"section": section, "gates": gates}, perf, all_preds, {"dev_60_jsonl": sha256_file(data_file)}
