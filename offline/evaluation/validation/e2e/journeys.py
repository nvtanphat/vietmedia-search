"""HTTP user-journey runners (J2-J9) for live native E2E validation."""

from __future__ import annotations

import time
from typing import Any

from ..common import gate
from .fixtures import journey_auth, load_e2e_fixtures, upload_and_complete, wait_job
from .lifecycle_journeys import journey_lifecycle_and_isolation
from .native_gates import upload_media_batch


def _build_ingest_gates(
    pg_eng: Any, dup_ok: bool, uploaded: list[tuple[str, str, str]], jobs: list[tuple[str, str]], ready_jobs: int
) -> list[dict[str, Any]]:
    from sqlalchemy import text

    with pg_eng.connect() as conn:
        dup_sql = "SELECT segment_id, generation, COUNT(*) c FROM embedding_refs GROUP BY segment_id, generation HAVING COUNT(*) > 1"
        dup_vecs = conn.execute(text(dup_sql)).fetchall()
        ocr_count = conn.execute(text("SELECT COUNT(*) FROM artifacts WHERE modality='ocr'")).fetchone()[0]
    return [
        gate(
            "j2_upload_checksum_and_dedup",
            dup_ok and len(uploaded) == len(jobs),
            {"uploaded": len(uploaded), "dup_replay_ok": dup_ok},
            True,
        ),
        gate(
            "j3_async_ingest_lifecycle", ready_jobs == len(jobs), {"ready": ready_jobs, "total": len(jobs)}, len(jobs)
        ),
        gate(
            "zero_duplicate_vectors_and_ocr_persisted",
            len(dup_vecs) == 0 and ocr_count > 0,
            {"dup_refs": len(dup_vecs), "ocr_rows": int(ocr_count)},
            "0 dup, >0 ocr",
        ),
    ]


def _journey_upload_and_ingest(
    api: Any, hdr_a: dict[str, str], ws_a: str, pg_eng: Any, fx: dict[str, Any]
) -> tuple[list[tuple[str, str, str]], dict[str, str], list[dict[str, Any]]]:
    uploaded: list[tuple[str, str, str]] = []
    jobs: list[tuple[str, str]] = []
    img_specs = [("image", fp, "image/jpeg", f"ov-{i}-{fp.name}", "") for i, fp in enumerate(fx["all_ov_paths"][:8])]
    upload_media_batch(api, hdr_a, ws_a, img_specs, uploaded, jobs, upload_and_complete)
    dup_aid, _, dup_intent = upload_and_complete(
        api, hdr_a, ws_a, fx["all_ov_paths"][0], "image/jpeg", f"ov-0-{fx['all_ov_paths'][0].name}"
    )
    dup_ok = bool(dup_intent["idempotent_replay"]) and dup_aid == uploaded[0][1]
    vid_specs = [("video", fp, "video/mp4", f"ms-{i}-{fp.name}", "") for i, fp in enumerate(fx["ms_files"])]
    upload_media_batch(api, hdr_a, ws_a, vid_specs, uploaded, jobs, upload_and_complete)
    info_specs = [
        (
            "infographic",
            fx["f50_root"] / rel,
            "image/png" if rel.lower().endswith(".png") else "image/jpeg",
            f"vi-{i}-{(fx['f50_root'] / rel).name}",
            rel,
        )
        for i, rel in enumerate(fx["info_rels_all"])
    ]
    rel_to_aid = upload_media_batch(api, hdr_a, ws_a, info_specs, uploaded, jobs, upload_and_complete)
    ready_jobs = sum(wait_job(api, hdr_a, ws_a, jid, timeout_s=600.0)["state"] == "READY" for _, jid in jobs)
    return uploaded, rel_to_aid, _build_ingest_gates(pg_eng, dup_ok, uploaded, jobs, ready_jobs)


def _probe_warm_search(api: Any, hdr_a: dict[str, str], ws_a: str, ov_q0: str) -> list[float]:
    search_warm_ms: list[float] = []
    for _ in range(20):
        ts = time.perf_counter()
        resp = api.post(
            "/v1/search",
            headers=hdr_a,
            json={"workspace_id": ws_a, "query": ov_q0, "target_kind": "image", "top_k": 5, "mode": "hybrid"},
        )
        if resp.status_code == 200:
            search_warm_ms.append((time.perf_counter() - ts) * 1000.0)
    return search_warm_ms


def _run_qa_s_batch(
    api: Any, hdr_a: dict[str, str], ws_a: str, sel_qa: list[dict[str, Any]], rel_to_aid: dict[str, str]
) -> tuple[list[dict[str, Any]], list[float], int, int]:
    qa_c1_ms: list[float] = []
    preds: list[dict[str, Any]] = []
    qa_valid = qa_cite_valid = 0
    for it in sel_qa:
        tq = time.perf_counter()
        rq = api.post(
            "/v1/qa",
            headers=hdr_a,
            json={
                "workspace_id": ws_a,
                "question": it["question"],
                "asset_ids": [rel_to_aid[p] for p in it["image_paths"]],
            },
        )
        dt = (time.perf_counter() - tq) * 1000.0
        qa_c1_ms.append(dt)
        body = rq.json() if rq.status_code == 200 else {}
        qa_valid += int(rq.status_code == 200 and bool(body.get("schema_valid")))
        qa_cite_valid += int(body.get("status") != "answered" or bool(body.get("citations")))
        preds.append(
            {
                "suite": "e2e_qa_s",
                "question_id": it["question_id"],
                "kind": it["kind"],
                "status": body.get("status"),
                "answer_vi": body.get("answer_vi"),
                "citations": len(body.get("citations", [])),
                "latency_ms": round(dt, 1),
            }
        )
    return preds, qa_c1_ms, qa_valid, qa_cite_valid


def _run_rag_c0_batch(
    api: Any, hdr_a: dict[str, str], ws_a: str, items: list[dict[str, Any]], preds: list[dict[str, Any]]
) -> int:
    rag_ok = 0
    for it in items:
        rq = api.post("/v1/qa", headers=hdr_a, json={"workspace_id": ws_a, "question": it["question"]})
        body = rq.json() if rq.status_code == 200 else {}
        rag_ok += int(rq.status_code == 200 and bool(body.get("schema_valid")))
        preds.append(
            {
                "suite": "e2e_rag_c0",
                "question_id": it["question_id"],
                "kind": it["kind"],
                "status": body.get("status"),
                "answer_vi": body.get("answer_vi"),
                "citations": len(body.get("citations", [])),
                "latency_ms": body.get("latency_ms"),
            }
        )
    return rag_ok


def _build_search_qa_gates(
    r_s_img: Any, r_s_vid: Any, active_gen: str, qa_valid: int, total_qa: int, rag_ok: int, refuse_ok: bool
) -> list[dict[str, Any]]:
    search_ok = (
        r_s_img.status_code == 200
        and bool(r_s_img.json()["results"])
        and r_s_vid.status_code == 200
        and bool(r_s_vid.json()["results"])
        and r_s_img.json()["index_generation"] == active_gen
    )
    img_hits = len(r_s_img.json().get("results", []))
    vid_hits = len(r_s_vid.json().get("results", []))
    return [
        gate("j4_vi_image_and_video_search", search_ok, {"img_hits": img_hits, "vid_hits": vid_hits}, True),
        gate(
            "j5_j6_qa_rag_multi_and_refusal",
            qa_valid == total_qa and rag_ok == 5 and refuse_ok,
            {"qa_s_valid": qa_valid, "rag_valid": rag_ok, "empty_ws_refused": refuse_ok},
            True,
        ),
    ]


def _journey_search_and_qa(
    api: Any,
    hdr_a: dict[str, str],
    ws_a: str,
    hdr_b: dict[str, str],
    ws_b: str,
    active_gen: str,
    fx: dict[str, Any],
    rel_to_aid: dict[str, str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[float], list[float], int, int]:
    ov_q0, ms_q0 = fx["ov_qtexts"][0], fx["ms_qtexts"][0]
    r_s_img = api.post(
        "/v1/search",
        headers=hdr_a,
        json={"workspace_id": ws_a, "query": ov_q0, "target_kind": "image", "top_k": 5, "mode": "hybrid"},
    )
    r_s_vid = api.post(
        "/v1/search",
        headers=hdr_a,
        json={"workspace_id": ws_a, "query": ms_q0, "target_kind": "video", "top_k": 4, "mode": "hybrid"},
    )
    search_warm_ms = _probe_warm_search(api, hdr_a, ws_a, ov_q0)
    preds, qa_c1_ms, qa_valid, qa_cite_valid = _run_qa_s_batch(api, hdr_a, ws_a, fx["sel_qa"], rel_to_aid)
    rag_ok = _run_rag_c0_batch(api, hdr_a, ws_a, fx["sel_qa"][:5], preds)
    r_ref = api.post(
        "/v1/qa", headers=hdr_b, json={"workspace_id": ws_b, "question": "Doanh thu quý 3 năm 2024 là bao nhiêu?"}
    )
    refuse_ok = (
        r_ref.status_code == 200
        and r_ref.json().get("status") == "insufficient_evidence"
        and not r_ref.json().get("citations")
    )
    gates = _build_search_qa_gates(r_s_img, r_s_vid, active_gen, qa_valid, len(fx["sel_qa"]), rag_ok, refuse_ok)
    return gates, preds, search_warm_ms, qa_c1_ms, qa_valid, qa_cite_valid


def _adapter_parity_gate(ai_meta_loaded: dict[str, Any], ai_meta_qa: dict[str, Any]) -> dict[str, Any]:
    ret_ok = ai_meta_loaded["loaded_retrieval_adapter_sha256"] == ai_meta_loaded[
        "effective_retrieval_adapter_sha256"
    ] and bool(ai_meta_loaded["retrieval_adapter_active"])
    qa_ok = ai_meta_qa["loaded_qa_adapter_sha256"] == ai_meta_qa["effective_qa_adapter_sha256"] and bool(
        ai_meta_qa["qa_adapter_active"]
    )
    detail = {
        "ret_active": ret_ok,
        "qa_active": qa_ok,
        "loaded_ret_sha": ai_meta_qa["loaded_retrieval_adapter_sha256"],
        "loaded_qa_sha": ai_meta_qa["loaded_qa_adapter_sha256"],
    }
    return gate("adapter_integrity_and_parity", ret_ok and qa_ok, detail, True)


def _pack_core_results(
    api: Any,
    func_gates: list[dict[str, Any]],
    sec_gates: list[dict[str, Any]],
    preds: list[dict[str, Any]],
    ai_meta_loaded: dict[str, Any],
    ai_meta_qa: dict[str, Any],
    ws_a: str,
    hdr_a: dict[str, str],
    fx: dict[str, Any],
    search_warm_ms: list[float],
    qa_c1_ms: list[float],
    qa_valid: int,
    qa_cite_valid: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    core = {
        "func_gates": func_gates,
        "sec_gates": sec_gates,
        "preds": preds,
        "details": {"ai_meta_after_ingest": ai_meta_loaded, "ai_meta_after_qa": ai_meta_qa},
        "api": api,
    }
    ctx = {
        "ws_a": ws_a,
        "hdr_a": hdr_a,
        "all_ov_paths": fx["all_ov_paths"],
        "ov_qtexts": fx["ov_qtexts"],
        "sel_qa": fx["sel_qa"],
        "search_warm_ms": search_warm_ms,
        "qa_c1_ms": qa_c1_ms,
        "qa_valid": qa_valid,
        "qa_cite_valid": qa_cite_valid,
    }
    return core, ctx


def run_core_journeys(
    api: Any, ai_cli: Any, qd: Any, pg_eng: Any, stack: Any, *, active_gen: str
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run user journeys J1-J9 over live HTTP against real PG, Qdrant, MinIO, Redis, Celery, ai-service."""
    hdr_a, ws_a, hdr_b, ws_b, func_gates, sec_gates = journey_auth(api)
    fx = load_e2e_fixtures()
    uploaded, rel_to_aid, ing_gates = _journey_upload_and_ingest(api, hdr_a, ws_a, pg_eng, fx)
    ai_meta_loaded = ai_cli.get("/internal/meta").json()
    qa_gates, preds, search_warm_ms, qa_c1_ms, qa_valid, qa_cite_valid = _journey_search_and_qa(
        api, hdr_a, ws_a, hdr_b, ws_b, active_gen, fx, rel_to_aid
    )
    ai_meta_qa = ai_cli.get("/internal/meta").json()
    func_gates.extend([*ing_gates, *qa_gates, _adapter_parity_gate(ai_meta_loaded, ai_meta_qa)])
    life_kw = {
        "hdr_a": hdr_a,
        "ws_a": ws_a,
        "hdr_b": hdr_b,
        "ws_b": ws_b,
        "active_gen": active_gen,
        "uploaded": uploaded,
        "ov_q0": fx["ov_qtexts"][0],
    }
    api, life_gates, iso_gates = journey_lifecycle_and_isolation(api, qd, pg_eng, stack, **life_kw)
    func_gates.extend(life_gates)
    sec_gates.extend(iso_gates)
    return _pack_core_results(
        api,
        func_gates,
        sec_gates,
        preds,
        ai_meta_loaded,
        ai_meta_qa,
        ws_a,
        hdr_a,
        fx,
        search_warm_ms,
        qa_c1_ms,
        qa_valid,
        qa_cite_valid,
    )
