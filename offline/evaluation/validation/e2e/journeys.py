"""HTTP user-journey runners (J2-J9) for live native E2E validation."""

from __future__ import annotations

import time
from typing import Any

from ..common import gate
from .fixtures import journey_auth, load_e2e_fixtures, upload_and_complete, wait_job


def _journey_upload_and_ingest(
    api: Any, hdr_a: dict[str, str], ws_a: str, pg_eng: Any, fx: dict[str, Any]
) -> tuple[list[tuple[str, str, str]], dict[str, str], list[dict[str, Any]]]:
    from sqlalchemy import text

    uploaded: list[tuple[str, str, str]] = []
    jobs: list[tuple[str, str]] = []
    rel_to_aid: dict[str, str] = {}
    for i, fp in enumerate(fx["all_ov_paths"][:8]):
        aid, jid, _ = upload_and_complete(api, hdr_a, ws_a, fp, "image/jpeg", f"ov-{i}-{fp.name}")
        uploaded.append(("image", aid, fp.name))
        jobs.append((aid, jid))
    dup_aid, _, dup_intent = upload_and_complete(
        api, hdr_a, ws_a, fx["all_ov_paths"][0], "image/jpeg", f"ov-0-{fx['all_ov_paths'][0].name}"
    )
    dup_ok = bool(dup_intent["idempotent_replay"]) and dup_aid == uploaded[0][1]
    for i, fp in enumerate(fx["ms_files"]):
        aid, jid, _ = upload_and_complete(api, hdr_a, ws_a, fp, "video/mp4", f"ms-{i}-{fp.name}")
        uploaded.append(("video", aid, fp.name))
        jobs.append((aid, jid))
    for i, rel in enumerate(fx["info_rels_all"]):
        fp = fx["f50_root"] / rel
        aid, jid, _ = upload_and_complete(
            api, hdr_a, ws_a, fp, "image/png" if fp.suffix.lower() == ".png" else "image/jpeg", f"vi-{i}-{fp.name}"
        )
        uploaded.append(("infographic", aid, rel))
        jobs.append((aid, jid))
        rel_to_aid[rel] = aid

    ready_jobs = sum(1 for _, jid in jobs if wait_job(api, hdr_a, ws_a, jid, timeout_s=600.0)["state"] == "READY")
    with pg_eng.connect() as conn:
        dup_vecs = conn.execute(
            text(
                "SELECT segment_id, generation, COUNT(*) c FROM embedding_refs GROUP BY segment_id, generation HAVING COUNT(*) > 1"
            )
        ).fetchall()
        ocr_count = conn.execute(text("SELECT COUNT(*) FROM artifacts WHERE modality='ocr'")).fetchone()[0]
    gates = [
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
    return uploaded, rel_to_aid, gates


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
    search_warm_ms: list[float] = []
    for _ in range(20):
        ts = time.perf_counter()
        if (
            api.post(
                "/v1/search",
                headers=hdr_a,
                json={"workspace_id": ws_a, "query": ov_q0, "target_kind": "image", "top_k": 5, "mode": "hybrid"},
            ).status_code
            == 200
        ):
            search_warm_ms.append((time.perf_counter() - ts) * 1000.0)

    qa_c1_ms: list[float] = []
    preds: list[dict[str, Any]] = []
    qa_valid = qa_cite_valid = 0
    for it in fx["sel_qa"]:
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
    rag_ok = 0
    for it in fx["sel_qa"][:5]:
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
    r_refuse = api.post(
        "/v1/qa", headers=hdr_b, json={"workspace_id": ws_b, "question": "Doanh thu quý 3 năm 2024 là bao nhiêu?"}
    )
    refuse_ok = (
        r_refuse.status_code == 200
        and r_refuse.json().get("status") == "insufficient_evidence"
        and not r_refuse.json().get("citations")
    )

    gates = [
        gate(
            "j4_vi_image_and_video_search",
            r_s_img.status_code == 200
            and bool(r_s_img.json()["results"])
            and r_s_vid.status_code == 200
            and bool(r_s_vid.json()["results"])
            and r_s_img.json()["index_generation"] == active_gen,
            {"img_hits": len(r_s_img.json().get("results", [])), "vid_hits": len(r_s_vid.json().get("results", []))},
            True,
        ),
        gate(
            "j5_j6_qa_rag_multi_and_refusal",
            qa_valid == len(fx["sel_qa"]) and rag_ok == 5 and refuse_ok,
            {"qa_s_valid": qa_valid, "rag_valid": rag_ok, "empty_ws_refused": refuse_ok},
            True,
        ),
    ]
    return gates, preds, search_warm_ms, qa_c1_ms, qa_valid, qa_cite_valid


def _journey_lifecycle_and_isolation(
    api: Any,
    qd: Any,
    pg_eng: Any,
    stack: Any,
    *,
    hdr_a: dict[str, str],
    ws_a: str,
    hdr_b: dict[str, str],
    ws_b: str,
    active_gen: str,
    uploaded: list[tuple[str, str, str]],
    ov_q0: str,
) -> tuple[Any, list[dict[str, Any]], list[dict[str, Any]]]:
    import httpx
    from qdrant_client import models as qm
    from sqlalchemy import text

    re_aid = uploaded[0][1]
    re_job = wait_job(
        api,
        hdr_a,
        ws_a,
        api.post(f"/v1/assets/{re_aid}/reindex", params={"workspace_id": ws_a}, headers=hdr_a).json()["id"],
        timeout_s=180.0,
    )
    with pg_eng.begin() as conn:
        conn.execute(
            text(
                "UPDATE jobs SET state='FAILED_RETRYABLE', retryable=true, last_error='simulated_e2e_transient' WHERE id=:jid"
            ),
            {"jid": re_job["id"]},
        )
    r_ret = api.post(f"/v1/jobs/{re_job['id']}/retry", params={"workspace_id": ws_a}, headers=hdr_a)
    ret_job = (
        wait_job(api, hdr_a, ws_a, re_job["id"], timeout_s=180.0)
        if r_ret.status_code == 202
        else {"state": f"HTTP_{r_ret.status_code}"}
    )
    api_restart_ok = stack.restart_api()
    if api_restart_ok:
        api.close()
        api = httpx.Client(base_url="http://127.0.0.1:8000", timeout=90.0)
    r_after = (
        api.post("/v1/search", headers=hdr_a, json={"workspace_id": ws_a, "query": ov_q0, "top_k": 5})
        if api_restart_ok
        else None
    )

    del_aid = uploaded[1][1]
    del_job = wait_job(
        api,
        hdr_a,
        ws_a,
        api.delete(f"/v1/assets/{del_aid}", params={"workspace_id": ws_a}, headers=hdr_a).json()["id"],
        timeout_s=120.0,
    )
    coll_name = f"vietmedia_{active_gen.replace('/', '_').replace(':', '_')}"
    orphans = qd.scroll(
        collection_name=coll_name,
        scroll_filter=qm.Filter(must=[qm.FieldCondition(key="asset_id", match=qm.MatchValue(value=del_aid))]),
        limit=10,
    )[0]
    with pg_eng.connect() as conn:
        pg_orphans = conn.execute(
            text(
                "SELECT COUNT(*) FROM embedding_refs er JOIN segments s ON s.id = er.segment_id JOIN asset_versions av ON av.id = s.asset_version_id WHERE av.asset_id = :aid"
            ),
            {"aid": del_aid},
        ).fetchone()[0]

    cw_codes = {
        "get_asset": api.get(f"/v1/assets/{re_aid}", params={"workspace_id": ws_a}, headers=hdr_b).status_code,
        "search": api.post("/v1/search", headers=hdr_b, json={"workspace_id": ws_a, "query": ov_q0}).status_code,
        "qa": api.post("/v1/qa", headers=hdr_b, json={"workspace_id": ws_a, "question": "giá bao nhiêu"}).status_code,
        "delete": api.delete(f"/v1/assets/{re_aid}", params={"workspace_id": ws_a}, headers=hdr_b).status_code,
    }
    cw_checks = {
        **{f"{k}_denied": code in (403, 404) for k, code in cw_codes.items()},
        "ws_b_search_empty": not api.post("/v1/search", headers=hdr_b, json={"workspace_id": ws_b, "query": ov_q0})
        .json()
        .get("results"),
    }
    func_gates = [
        gate(
            "j7_reindex_retry_and_restart",
            re_job["state"] == "READY"
            and ret_job["state"] == "READY"
            and api_restart_ok
            and r_after is not None
            and r_after.status_code == 200,
            {"reindex": re_job["state"], "retry": ret_job["state"], "restart_ok": api_restart_ok},
            "READY",
        ),
        gate(
            "j8_delete_purge_zero_orphans",
            del_job["state"] == "READY" and not orphans and int(pg_orphans) == 0,
            {"del_state": del_job["state"], "qdrant_orphans": len(orphans), "pg_orphan_refs": int(pg_orphans)},
            0,
        ),
    ]
    sec_gates = [gate("j9_cross_workspace_isolation", all(cw_checks.values()), {"codes": cw_codes, **cw_checks}, True)]
    return api, func_gates, sec_gates


def run_core_journeys(
    api: Any,
    ai_cli: Any,
    qd: Any,
    pg_eng: Any,
    stack: Any,
    *,
    active_gen: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run user journeys J1-J9 over live HTTP against real PG, Qdrant, MinIO, Redis, Celery, ai-service."""
    hdr_a, ws_a, hdr_b, ws_b, func_gates, sec_gates = journey_auth(api)
    fx = load_e2e_fixtures()
    uploaded, rel_to_aid, ing_gates = _journey_upload_and_ingest(api, hdr_a, ws_a, pg_eng, fx)
    func_gates.extend(ing_gates)

    ai_meta_loaded = ai_cli.get("/internal/meta").json()
    ret_ok = ai_meta_loaded["loaded_retrieval_adapter_sha256"] == ai_meta_loaded[
        "effective_retrieval_adapter_sha256"
    ] and bool(ai_meta_loaded["retrieval_adapter_active"])

    qa_gates, preds, search_warm_ms, qa_c1_ms, qa_valid, qa_cite_valid = _journey_search_and_qa(
        api, hdr_a, ws_a, hdr_b, ws_b, active_gen, fx, rel_to_aid
    )
    func_gates.extend(qa_gates)

    ai_meta_qa = ai_cli.get("/internal/meta").json()
    qa_ok = ai_meta_qa["loaded_qa_adapter_sha256"] == ai_meta_qa["effective_qa_adapter_sha256"] and bool(
        ai_meta_qa["qa_adapter_active"]
    )
    func_gates.append(
        gate(
            "adapter_integrity_and_parity",
            ret_ok and qa_ok,
            {
                "ret_active": ret_ok,
                "qa_active": qa_ok,
                "loaded_ret_sha": ai_meta_qa["loaded_retrieval_adapter_sha256"],
                "loaded_qa_sha": ai_meta_qa["loaded_qa_adapter_sha256"],
            },
            True,
        )
    )

    api, life_gates, iso_gates = _journey_lifecycle_and_isolation(
        api,
        qd,
        pg_eng,
        stack,
        hdr_a=hdr_a,
        ws_a=ws_a,
        hdr_b=hdr_b,
        ws_b=ws_b,
        active_gen=active_gen,
        uploaded=uploaded,
        ov_q0=fx["ov_qtexts"][0],
    )
    func_gates.extend(life_gates)
    sec_gates.extend(iso_gates)
    return (
        {
            "func_gates": func_gates,
            "sec_gates": sec_gates,
            "preds": preds,
            "details": {"ai_meta_after_ingest": ai_meta_loaded, "ai_meta_after_qa": ai_meta_qa},
            "api": api,
        },
        {
            "ws_a": ws_a,
            "hdr_a": hdr_a,
            "all_ov_paths": fx["all_ov_paths"],
            "ov_qtexts": fx["ov_qtexts"],
            "sel_qa": fx["sel_qa"],
            "search_warm_ms": search_warm_ms,
            "qa_c1_ms": qa_c1_ms,
            "qa_valid": qa_valid,
            "qa_cite_valid": qa_cite_valid,
        },
    )
