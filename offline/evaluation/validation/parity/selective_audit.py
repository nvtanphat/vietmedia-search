"""Selective-answering parity audit and serving API contract checks."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from src.vietmedia.grounding import EvidenceItem
from src.vietmedia.qa import SelectiveAnswerPolicy, build_selective_signal, compute_ece_and_brier, compute_risk_coverage
from src.vietmedia.serving.app import create_serving_app
from src.vietmedia.serving.client import RemoteAIRuntime
from src.vietmedia.serving.runtime import AIRuntime, ServingSettings


def _verify_or_cached_labels(
    rt: AIRuntime,
    root: Path,
    chosen: list[str],
    question: str,
    ans: str,
    o_snips: list[str],
    qid: str,
    ver_cache: dict[tuple[str, tuple[str, ...], str], tuple[str, str]],
) -> tuple[str, str]:
    ck = (qid, tuple(chosen), ans)
    if ck not in ver_cache:
        imgs = [Image.open(root / rel).convert("RGB") for rel in chosen]
        s_lbl, v_lbl, _, _ = rt.verify_evidence_labels(
            question_vi=question, candidate_answer=ans, images=imgs, ocr_snippets=o_snips
        )
        ver_cache[ck] = (s_lbl, v_lbl)
    return ver_cache[ck]


def _append_ver_signal(
    sigs: list[dict[str, Any]],
    question: str,
    o_snips: list[str],
    sim_row: np.ndarray,
    bm_top1: float,
    source_count: int,
    mean_logprob: float | None,
    s_lbl: str,
    v_lbl: str,
) -> None:
    row_s = np.sort(sim_row)[::-1]
    rsig = {
        "top1_visual": float(row_s[0]) if row_s.size else 0.0,
        "visual_margin": float(row_s[0] - row_s[1]) if row_s.size > 1 else 0.0,
        "bm25_top1": bm_top1,
    }
    sigs.append(
        build_selective_signal(
            question_vi=question,
            ocr_snippets=o_snips,
            retrieval_signals=rsig,
            source_count=source_count,
            mean_logprob=mean_logprob,
            sufficiency_label=s_lbl,
            verification_label=v_lbl,
        )
    )


def _collect_pos_selective_signals(
    rt: AIRuntime,
    items: list[dict[str, Any]],
    root: Path,
    ocr_m: dict[str, str],
    bm25: Any,
    sim_e0: np.ndarray,
    sim_e2: np.ndarray,
    rag_preds: list[dict[str, Any]],
) -> tuple[dict[str, list[dict[str, Any]]], list[float], list[int]]:
    ver_cache: dict[tuple[str, tuple[str, ...], str], tuple[str, str]] = {}
    sigs_by_ver: dict[str, list[dict[str, Any]]] = {"E0": [], "E2": []}
    losses, labels = [], []
    for idx, (it, pr) in enumerate(zip(items, rag_preds)):
        chosen = pr["supplied_images"]
        o_snips = [ocr_m.get(rel, "") for rel in chosen]
        ans = str(pr.get("pred_answer") or "")
        s_lbl, v_lbl = _verify_or_cached_labels(
            rt, root, chosen, it["question"], ans, o_snips, str(it["question_id"]), ver_cache
        )
        bm_hits = bm25.search(it["question"], top_k=3)
        bm_top1 = float(bm_hits[0][1]) if bm_hits else 0.0
        for ver, sim_m in (("E0", sim_e0), ("E2", sim_e2)):
            _append_ver_signal(
                sigs_by_ver[ver],
                it["question"],
                o_snips,
                sim_m[idx],
                bm_top1,
                len(chosen),
                pr.get("mean_logprob"),
                s_lbl,
                v_lbl,
            )
        anls = float(pr.get("anls", 0.0))
        losses.append(1.0 if anls < 0.5 else 0.0)
        labels.append(1 if anls >= 0.5 else 0)
    return sigs_by_ver, losses, labels


def _collect_neg_selective_signals(
    rt: AIRuntime, neg_items: list[dict[str, Any]], root: Path, ocr_m: dict[str, str]
) -> dict[str, list[dict[str, Any]]]:
    neg_sigs: dict[str, list[dict[str, Any]]] = {"E0": [], "E2": []}
    for neg in neg_items:
        chosen = neg["image_paths"]
        imgs = [Image.open(root / rel).convert("RGB") for rel in chosen]
        o_snips = [ocr_m.get(rel, "") for rel in chosen]
        resp_n = rt.answer_qa(
            question_vi=neg["question"],
            images=imgs,
            evidence=[EvidenceItem(f"ev_{k}", r, "image") for k, r in enumerate(chosen)],
            qa_mode="QA-C0",
            return_logprobs=True,
        )
        s_lbl, v_lbl, _, _ = rt.verify_evidence_labels(
            question_vi=neg["question"], candidate_answer=resp_n.answer_vi, images=imgs, ocr_snippets=o_snips
        )
        sig_n = build_selective_signal(
            question_vi=neg["question"],
            ocr_snippets=o_snips,
            retrieval_signals={"top1_visual": 0.12, "visual_margin": 0.01, "bm25_top1": 0.0},
            source_count=len(chosen),
            mean_logprob=resp_n.mean_logprob,
            sufficiency_label=s_lbl,
            verification_label=v_lbl,
        )
        neg_sigs["E0"].append(sig_n)
        neg_sigs["E2"].append(sig_n)
    return neg_sigs


def _score_selective_policy(
    pol: SelectiveAnswerPolicy,
    pos_s: list[dict[str, Any]],
    neg_s: list[dict[str, Any]],
    losses: list[float],
    labels: list[int],
) -> dict[str, Any]:
    pos_p = [pol.score(s) for s in pos_s]
    neg_p = [pol.score(s) for s in neg_s]
    cov = sum(1 for p in pos_p if p >= pol.threshold) / max(len(pos_p), 1)
    ref = sum(1 for p in neg_p if p < pol.threshold) / max(len(neg_p), 1)
    rc = compute_risk_coverage(pos_p + neg_p, losses + [1.0] * len(neg_p))
    cal = compute_ece_and_brier(pos_p + neg_p, labels + [0] * len(neg_p))
    return {
        "threshold": pol.threshold,
        "answerable_coverage": round(cov, 4),
        "verified_neg_refusal": round(ref, 4),
        "aurc": rc["aurc"],
        "ece": cal["ece"],
        "brier": cal["brier"],
        "n_pos": len(pos_p),
        "n_neg": len(neg_p),
    }


def audit_selective_e0_vs_e2(
    rt: AIRuntime,
    items: list[dict[str, Any]],
    root: Path,
    ocr_m: dict[str, str],
    bm25: Any,
    sim_e0: np.ndarray,
    sim_e2: np.ndarray,
    rag_preds: list[dict[str, Any]],
    neg_items: list[dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Audit frozen A2_full on E0 vs E2 signals reusing production verify_evidence_labels & build_selective_signal."""
    sigs_by_ver, losses, labels = _collect_pos_selective_signals(
        rt, items, root, ocr_m, bm25, sim_e0, sim_e2, rag_preds
    )
    neg_sigs = _collect_neg_selective_signals(rt, neg_items, root, ocr_m)
    frozen_pol = rt.selective_policy
    summary = {
        "frozen_a2_on_E0": _score_selective_policy(frozen_pol, sigs_by_ver["E0"], neg_sigs["E0"], losses, labels),
        "frozen_a2_on_E2": _score_selective_policy(frozen_pol, sigs_by_ver["E2"], neg_sigs["E2"], losses, labels),
    }
    return {"pos": sigs_by_ver, "neg": neg_sigs, "losses": losses, "labels": labels}, summary


def _probe_remote_contract(
    remote: RemoteAIRuntime,
    probe_text: str,
    probe_image_path: Path,
    sample_item: dict[str, Any],
    sample_root: Path,
    sample_ocr: str,
) -> dict[str, Any]:
    ready_ok, ready_body = remote.ready()
    meta_api = remote.metadata()
    emb_t, _ = remote.encode_query_text(probe_text)
    emb_i = remote.encode_pil_images([Image.open(probe_image_path).convert("RGB")])
    s_img = Image.open(sample_root / sample_item["image_paths"][0]).convert("RGB")
    ev = [EvidenceItem("ev_0", sample_item["image_paths"][0], "image")]
    qa_api = remote.answer_qa(
        question_vi=sample_item["question"], images=[s_img], evidence=ev, qa_mode="QA-S", return_logprobs=True
    )
    rsig = {"top1_visual": 0.5, "visual_margin": 0.05, "bm25_top1": 4.0}
    sel_api = remote.evaluate_selective_gate(
        question_vi=sample_item["question"],
        candidate_answer=qa_api.answer_vi,
        images=[s_img],
        ocr_snippets=[sample_ocr],
        retrieval_signals=rsig,
        mean_logprob=qa_api.mean_logprob,
    )
    return {
        "ready_ok": ready_ok,
        "ready_active_generation": ready_body.get("active_generation"),
        "ready_loaded_retrieval_sha": ready_body.get("loaded_retrieval_adapter_sha256"),
        "ready_retrieval_active": ready_body.get("retrieval_adapter_active"),
        "ready_loaded_qa_sha": ready_body.get("loaded_qa_adapter_sha256"),
        "ready_qa_active": ready_body.get("qa_adapter_active"),
        "meta_active_generation": meta_api.get("active_generation"),
        "embed_text_dim": int(emb_t.shape[0]),
        "embed_image_dim": int(emb_i.shape[-1]),
        "qa_status": qa_api.status,
        "qa_mean_logprob_present": qa_api.mean_logprob is not None,
        "selective_enabled": bool(sel_api.get("enabled")),
    }


def check_serving_api_contract(rt: AIRuntime, **kw: Any) -> dict[str, Any]:
    """Verify full internal HTTP contract via create_serving_app + RemoteAIRuntime."""
    from fastapi.testclient import TestClient

    api_cfg = ServingSettings(
        release_lock_path=kw["lock_path"],
        runtime_policy_path=kw["policy_path"],
        release_base_dir=kw["base_dir"],
        ai_service_url="http://testserver",
        ai_verify_adapter_files=False,
        ai_enable_local_load=False,
    )
    with TestClient(create_serving_app(api_cfg, runtime=rt)) as client:
        remote = RemoteAIRuntime(api_cfg, http_client=client)
        return _probe_remote_contract(
            remote, kw["probe_text"], kw["probe_image_path"], kw["sample_item"], kw["sample_root"], kw["sample_ocr"]
        )
