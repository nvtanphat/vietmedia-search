"""Shared helpers for E0 vs E2 parity auditing (policy writing, OCR, selective audit, API contract)."""

from __future__ import annotations

import gc
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from offline.evaluation import load_ocr_cache_texts, score_qa_prediction, summarize_qa_predictions, write_json
from src.vietmedia.grounding import EvidenceItem
from src.vietmedia.perception import VietnameseOCRAdapter, format_ocr_context
from src.vietmedia.qa import (
    SelectiveAnswerPolicy,
    build_selective_signal,
    compute_ece_and_brier,
    compute_risk_coverage,
    hybrid_retrieve_rrf,
)
from src.vietmedia.retrieval import normalize_query_vi
from src.vietmedia.serving.app import create_serving_app
from src.vietmedia.serving.client import RemoteAIRuntime
from src.vietmedia.serving.runtime import AIRuntime, ServingSettings

from .common import sha256_file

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
    top3_by_strat = {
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
    gen_cache: dict[tuple[str, tuple[str, ...]], tuple[Any, float]] = {}
    out_metrics: dict[str, Any] = {}
    all_preds: list[dict[str, Any]] = []
    by_strat_preds: dict[str, list[dict[str, Any]]] = {}
    for stag, lists in top3_by_strat.items():
        rows = []
        for it, chosen in zip(items, lists):
            ck = (str(it["question_id"]), tuple(chosen))
            if ck not in gen_cache:
                imgs = [Image.open(root / rel).convert("RGB") for rel in chosen]
                ev = [
                    EvidenceItem(f"ev_{k}", rel, "image", ocr_text=ocr_m.get(rel) or None)
                    for k, rel in enumerate(chosen)
                ]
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
            rows.append(sc)
        by_strat_preds[stag] = rows
        all_preds.extend(rows)
        out_metrics[stag] = summarize_qa_predictions(rows)["overall"]
    return out_metrics, all_preds, by_strat_preds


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
    ver_cache: dict[tuple[str, tuple[str, ...], str], tuple[str, str]] = {}
    sigs_by_ver: dict[str, list[dict[str, Any]]] = {"E0": [], "E2": []}
    losses: list[float] = []
    labels: list[int] = []
    for idx, (it, pr) in enumerate(zip(items, rag_preds)):
        chosen = pr["supplied_images"]
        ans = str(pr.get("pred_answer") or "")
        o_snips = [ocr_m.get(rel, "") for rel in chosen]
        ck = (str(it["question_id"]), tuple(chosen), ans)
        if ck not in ver_cache:
            imgs = [Image.open(root / rel).convert("RGB") for rel in chosen]
            s_lbl, v_lbl, _, _ = rt.verify_evidence_labels(
                question_vi=it["question"], candidate_answer=ans, images=imgs, ocr_snippets=o_snips
            )
            ver_cache[ck] = (s_lbl, v_lbl)
        s_lbl, v_lbl = ver_cache[ck]
        bm_hits = bm25.search(it["question"], top_k=3)
        bm_top1 = float(bm_hits[0][1]) if bm_hits else 0.0
        for ver, sim_m in (("E0", sim_e0), ("E2", sim_e2)):
            row_s = np.sort(sim_m[idx])[::-1]
            rsig = {
                "top1_visual": float(row_s[0]) if row_s.size else 0.0,
                "visual_margin": float(row_s[0] - row_s[1]) if row_s.size > 1 else 0.0,
                "bm25_top1": bm_top1,
            }
            sigs_by_ver[ver].append(
                build_selective_signal(
                    question_vi=it["question"],
                    ocr_snippets=o_snips,
                    retrieval_signals=rsig,
                    source_count=len(chosen),
                    mean_logprob=pr.get("mean_logprob"),
                    sufficiency_label=s_lbl,
                    verification_label=v_lbl,
                )
            )
        anls = float(pr.get("anls", 0.0))
        losses.append(1.0 if anls < 0.5 else 0.0)
        labels.append(1 if anls >= 0.5 else 0)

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
        for ver in ("E0", "E2"):
            neg_sigs[ver].append(sig_n)

    def _score_pol(
        pol: SelectiveAnswerPolicy, pos_s: list[dict[str, Any]], neg_s: list[dict[str, Any]]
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

    frozen_pol = rt.selective_policy
    summary = {
        "frozen_a2_on_E0": _score_pol(frozen_pol, sigs_by_ver["E0"], neg_sigs["E0"]),
        "frozen_a2_on_E2": _score_pol(frozen_pol, sigs_by_ver["E2"], neg_sigs["E2"]),
    }
    return {"pos": sigs_by_ver, "neg": neg_sigs, "losses": losses, "labels": labels}, summary


def check_serving_api_contract(
    rt: AIRuntime,
    *,
    lock_path: Path,
    policy_path: Path,
    base_dir: Path,
    probe_text: str,
    probe_image_path: Path,
    sample_item: dict[str, Any],
    sample_root: Path,
    sample_ocr: str,
) -> dict[str, Any]:
    """Verify full internal HTTP contract via create_serving_app + RemoteAIRuntime."""
    from fastapi.testclient import TestClient

    api_cfg = ServingSettings(
        release_lock_path=lock_path,
        runtime_policy_path=policy_path,
        release_base_dir=base_dir,
        ai_service_url="http://testserver",
        ai_verify_adapter_files=False,
        ai_enable_local_load=False,
    )
    with TestClient(create_serving_app(api_cfg, runtime=rt)) as client:
        remote = RemoteAIRuntime(api_cfg, http_client=client)
        ready_ok, ready_body = remote.ready()
        meta_api = remote.metadata()
        emb_t, _ = remote.encode_query_text(probe_text)
        emb_i = remote.encode_pil_images([Image.open(probe_image_path).convert("RGB")])
        s_img = Image.open(sample_root / sample_item["image_paths"][0]).convert("RGB")
        qa_api = remote.answer_qa(
            question_vi=sample_item["question"],
            images=[s_img],
            evidence=[EvidenceItem("ev_0", sample_item["image_paths"][0], "image")],
            qa_mode="QA-S",
            return_logprobs=True,
        )
        sel_api = remote.evaluate_selective_gate(
            question_vi=sample_item["question"],
            candidate_answer=qa_api.answer_vi,
            images=[s_img],
            ocr_snippets=[sample_ocr],
            retrieval_signals={"top1_visual": 0.5, "visual_margin": 0.05, "bm25_top1": 4.0},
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
