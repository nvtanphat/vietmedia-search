"""HTTP user-journey, live Qdrant ANN, and mixed-stress helpers for native E2E."""

from __future__ import annotations

import base64
import concurrent.futures
import io
import json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np

from offline.evaluation import load_msvd_queries, load_openviic_split, normalize_qa_items, sha256_file

from .common import find_input_file, gate, latency_stats
from .native_services import nvidia_smi_mb


def _upload_and_complete(
    api: Any, hdr: dict[str, str], ws_id: str, path: Path, mime: str, idem: str
) -> tuple[str, str, dict[str, Any]]:
    import httpx

    raw = path.read_bytes()
    r_int = api.post(
        "/v1/assets/uploads",
        headers=hdr,
        json={
            "workspace_id": ws_id,
            "filename": path.name,
            "mime": mime,
            "size_bytes": len(raw),
            "sha256": sha256_file(path),
            "idempotency_key": idem,
        },
    )
    r_int.raise_for_status()
    intent = r_int.json()
    if not intent["idempotent_replay"]:
        r_put = httpx.put(intent["upload_url"], content=raw, headers={"Content-Type": mime}, timeout=30.0)
        r_put.raise_for_status()
    r_cmp = api.post(f"/v1/assets/{intent['asset_id']}/complete", params={"workspace_id": ws_id}, headers=hdr)
    r_cmp.raise_for_status()
    return intent["asset_id"], r_cmp.json()["id"], intent


def _wait_job(api: Any, hdr: dict[str, str], ws_id: str, job_id: str, timeout_s: float = 240.0) -> dict[str, Any]:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        r = api.get(f"/v1/jobs/{job_id}", params={"workspace_id": ws_id}, headers=hdr)
        r.raise_for_status()
        j = r.json()
        if j["state"] in ("READY", "FAILED_TERMINAL"):
            return j
        time.sleep(1.5)
    raise TimeoutError(f"Job {job_id} did not settle within {timeout_s}s")


def _journey_auth(
    api: Any,
) -> tuple[dict[str, str], str, dict[str, str], str, list[dict[str, Any]], list[dict[str, Any]]]:
    r_reg_a = api.post(
        "/v1/auth/register",
        json={
            "email": "alice@vms.local",
            "password": "StrongPassword123!",
            "display_name": "Alice",
            "workspace_name": "WS Alpha",
        },
    )
    r_bad_pw = api.post("/v1/auth/login", json={"email": "alice@vms.local", "password": "WrongPassword!"})
    r_login_a = api.post("/v1/auth/login", json={"email": "alice@vms.local", "password": "StrongPassword123!"})
    hdr_a = {"Authorization": f"Bearer {r_login_a.json()['access_token']}"}
    ws_a = r_login_a.json()["workspaces"][0]["id"]
    r_me = api.get("/v1/auth/me", headers=hdr_a)
    r_ws2 = api.post("/v1/workspaces", headers=hdr_a, json={"name": "WS Alpha 2"})
    r_reg_b = api.post(
        "/v1/auth/register",
        json={
            "email": "bob@vms.local",
            "password": "StrongPassword456!",
            "display_name": "Bob",
            "workspace_name": "WS Beta",
        },
    )
    hdr_b = {"Authorization": f"Bearer {r_reg_b.json()['access_token']}"}
    ws_b = r_reg_b.json()["workspaces"][0]["id"]
    func_gates = [
        gate(
            "j1_auth_and_workspaces",
            r_reg_a.status_code == 201
            and r_login_a.status_code == 200
            and r_me.status_code == 200
            and r_ws2.status_code == 201,
            {"reg_a": r_reg_a.status_code, "ws2": r_ws2.status_code},
            "201/200",
        )
    ]
    sec_gates = [gate("auth_bad_password_rejected", r_bad_pw.status_code == 401, r_bad_pw.status_code, 401)]
    return hdr_a, ws_a, hdr_b, ws_b, func_gates, sec_gates


def _load_e2e_fixtures() -> dict[str, Any]:
    ov_json = find_input_file("test.json", "vms-openviic-test")
    _, all_ov_paths, _, ov_qtexts, _, _ = load_openviic_split(ov_json, ov_json.parent / "images")
    ms_json = find_input_file("test_rows.json", "vms-msvd-vi-test")
    ms_ids, _, ms_qtexts, _ = load_msvd_queries(
        json.loads(ms_json.read_text(encoding="utf-8")), max_captions_per_clip=5
    )
    ms_files = [
        ms_json.parent / cid if (ms_json.parent / cid).is_file() else ms_json.parent / "videos" / cid
        for cid in ms_ids[:4]
    ]
    f50_json = find_input_file("frozen_qa.json", "vms-viinfographic-test")
    f50_items = normalize_qa_items(json.loads(f50_json.read_text(encoding="utf-8")))
    f50_root = f50_json.parent
    sel_qa = [x for x in f50_items if x["kind"] == "single"][:6] + [x for x in f50_items if x["kind"] == "multi"][:4]
    info_rels = sorted({p for it in sel_qa for p in it["image_paths"]})
    extra_imgs = sorted(
        p.relative_to(f50_root).as_posix()
        for p in (f50_root / "images").rglob("*.jpg")
        if p.relative_to(f50_root).as_posix() not in info_rels
    )[:4]
    return {
        "all_ov_paths": all_ov_paths,
        "ov_qtexts": ov_qtexts,
        "ms_files": ms_files,
        "ms_qtexts": ms_qtexts,
        "f50_root": f50_root,
        "sel_qa": sel_qa,
        "info_rels_all": info_rels + extra_imgs,
    }


def _journey_upload_and_ingest(
    api: Any, hdr_a: dict[str, str], ws_a: str, pg_eng: Any, fx: dict[str, Any]
) -> tuple[list[tuple[str, str, str]], dict[str, str], list[dict[str, Any]]]:
    from sqlalchemy import text

    uploaded: list[tuple[str, str, str]] = []
    jobs: list[tuple[str, str]] = []
    rel_to_aid: dict[str, str] = {}
    for i, fp in enumerate(fx["all_ov_paths"][:8]):
        aid, jid, _ = _upload_and_complete(api, hdr_a, ws_a, fp, "image/jpeg", f"ov-{i}-{fp.name}")
        uploaded.append(("image", aid, fp.name))
        jobs.append((aid, jid))
    dup_aid, _, dup_intent = _upload_and_complete(
        api, hdr_a, ws_a, fx["all_ov_paths"][0], "image/jpeg", f"ov-0-{fx['all_ov_paths'][0].name}"
    )
    dup_ok = bool(dup_intent["idempotent_replay"]) and dup_aid == uploaded[0][1]
    for i, fp in enumerate(fx["ms_files"]):
        aid, jid, _ = _upload_and_complete(api, hdr_a, ws_a, fp, "video/mp4", f"ms-{i}-{fp.name}")
        uploaded.append(("video", aid, fp.name))
        jobs.append((aid, jid))
    for i, rel in enumerate(fx["info_rels_all"]):
        fp = fx["f50_root"] / rel
        aid, jid, _ = _upload_and_complete(
            api, hdr_a, ws_a, fp, "image/png" if fp.suffix.lower() == ".png" else "image/jpeg", f"vi-{i}-{fp.name}"
        )
        uploaded.append(("infographic", aid, rel))
        jobs.append((aid, jid))
        rel_to_aid[rel] = aid

    ready_jobs = sum(1 for _, jid in jobs if _wait_job(api, hdr_a, ws_a, jid, timeout_s=600.0)["state"] == "READY")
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
    re_job = _wait_job(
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
        _wait_job(api, hdr_a, ws_a, re_job["id"], timeout_s=180.0)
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
    del_job = _wait_job(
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
    hdr_a, ws_a, hdr_b, ws_b, func_gates, sec_gates = _journey_auth(api)
    fx = _load_e2e_fixtures()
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


def run_live_ann_recall(ai_cli: Any, qd: Any, all_ov_paths: list[Path], ov_qtexts: list[str]) -> float:
    """Measure live Qdrant ANN Recall@10 vs exact cosine on full OpenViIC test gallery."""
    from PIL import Image, ImageFile
    from qdrant_client import models as qm

    ImageFile.LOAD_TRUNCATED_IMAGES = True
    ann_coll = "vms_e2e_ann_bench"

    def _b64(p: Path) -> str:
        buf = io.BytesIO()
        Image.open(p).convert("RGB").save(buf, format="JPEG", quality=92)
        return base64.b64encode(buf.getvalue()).decode("ascii")

    gal_vecs: list[list[float]] = []
    for i in range(0, len(all_ov_paths), 16):
        rv = ai_cli.post("/internal/embed/pil-images", json={"images_b64": [_b64(p) for p in all_ov_paths[i : i + 16]]})
        rv.raise_for_status()
        gal_vecs.extend(rv.json()["embeddings"])
    gal_mat = np.asarray(gal_vecs, dtype=np.float32)
    if qd.collection_exists(ann_coll):
        qd.delete_collection(ann_coll)
    qd.create_collection(ann_coll, vectors_config=qm.VectorParams(size=1152, distance=qm.Distance.COSINE))
    for i in range(0, len(gal_vecs), 200):
        qd.upsert(
            ann_coll,
            points=[
                qm.PointStruct(id=i + j, vector=gal_vecs[i + j], payload={"idx": i + j})
                for j in range(len(gal_vecs[i : i + 200]))
            ],
        )
    probe_qs = list(ov_qtexts[:200])
    q_vecs: list[list[float]] = []
    for i in range(0, len(probe_qs), 64):
        rq = ai_cli.post("/internal/embed/text", json={"texts": probe_qs[i : i + 64]})
        rq.raise_for_status()
        q_vecs.extend(rq.json()["embeddings"])
    q_mat = np.asarray(q_vecs, dtype=np.float32)
    sims = q_mat @ gal_mat.T
    recalls = [
        len(
            {int(x) for x in np.argsort(-sims[qi])[:10]}
            & {int(pt.id) for pt in qd.query_points(ann_coll, query=q_mat[qi].tolist(), limit=10).points}
        )
        / 10.0
        for qi in range(len(probe_qs))
    ]
    qd.delete_collection(ann_coll)
    return round(float(sum(recalls) / len(recalls)), 4)


def run_mixed_stress(
    api: Any,
    hdr_a: dict[str, str],
    ws_a: str,
    sel_qa: list[dict[str, Any]],
    probe_qs: list[str],
    *,
    stress_s: float,
    errors: list[dict[str, Any]],
) -> dict[str, Any]:
    """Run batch-synchronized c=4 mixed HTTP stress (80% search, 20% RAG QA) and track GPU memory."""
    rng = random.Random(42)
    stress_end = time.monotonic() + stress_s
    s_lat, q_lat = [], []
    ok_cnt = err_cnt = 0
    warm_start_mb, total_gpu_mb = nvidia_smi_mb()
    peak_used_mb = warm_start_mb

    def _one_req(idx: int) -> tuple[str, bool, float]:
        tr = time.perf_counter()
        try:
            if idx % 5 == 0:
                r = api.post(
                    "/v1/qa", headers=hdr_a, json={"workspace_id": ws_a, "question": rng.choice(sel_qa)["question"]}
                )
                return "qa", r.status_code == 200, (time.perf_counter() - tr) * 1000.0
            r = api.post(
                "/v1/search", headers=hdr_a, json={"workspace_id": ws_a, "query": rng.choice(probe_qs[:20]), "top_k": 5}
            )
            return "search", r.status_code == 200, (time.perf_counter() - tr) * 1000.0
        except Exception as exc:
            errors.append({"kind": "stress_req", "err": str(exc)[:200]})
            return "err", False, (time.perf_counter() - tr) * 1000.0

    req_i = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        while time.monotonic() < stress_end:
            futs = [ex.submit(_one_req, req_i + k) for k in range(4)]
            req_i += 4
            for f in futs:
                kind, good, ms = f.result()
                ok_cnt += int(good)
                err_cnt += int(not good)
                if kind == "search":
                    s_lat.append(ms)
                elif kind == "qa":
                    q_lat.append(ms)
            peak_used_mb = max(peak_used_mb, nvidia_smi_mb()[0])
    end_used_mb, _ = nvidia_smi_mb()
    return {
        "stress_search_ms": latency_stats(s_lat),
        "stress_qa_ms": latency_stats(q_lat),
        "stress_ok": ok_cnt,
        "stress_err": err_cnt,
        "stress_success_rate": round(ok_cnt / max(ok_cnt + err_cnt, 1), 4),
        "gpu_used_warm_mb": warm_start_mb,
        "gpu_peak_used_mb": peak_used_mb,
        "gpu_end_used_mb": end_used_mb,
        "gpu_total_mb": total_gpu_mb,
        "mem_growth_ratio": round(max(0.0, end_used_mb - warm_start_mb) / max(warm_start_mb, 1.0), 4),
        "peak_ratio": round(peak_used_mb / max(total_gpu_mb, 1.0), 4),
    }
