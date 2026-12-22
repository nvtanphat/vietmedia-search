"""Full native Production E2E runner on Kaggle Tesla T4 (NO Docker, ZERO mocks).

Launches real PostgreSQL 16, Redis, Qdrant v1.12.4, MinIO, uvicorn ai-service (sole GPU owner),
uvicorn api (CPU), celery worker-cpu, and celery beat. Exercises all 9 critical user journeys
strictly over HTTP, runs live Qdrant ANN Recall@10 vs exact, runs sustained mixed stress, and
reports Functional, Security, AI Quality, Performance, and Overall statuses independently.
"""
from __future__ import annotations

import concurrent.futures
import json
import os
import random
import shutil
import time
import zipfile
from pathlib import Path
from typing import Any

import numpy as np

from offline.evaluation import load_msvd_queries, load_openviic_split, normalize_qa_items, sha256_file, write_json, write_jsonl
from offline.evaluation.validation.common import THRESHOLDS, find_input_file, gate, latency_stats
from offline.evaluation.validation.native_services import NativeStack, nvidia_smi_mb


def _write_manifest(out: Path, run_id: str, stage: str, source_sha: str, files: list[Path], extra: dict[str, Any]) -> None:
    fmap = {fp.relative_to(out).as_posix(): sha256_file(fp) for fp in files if fp.is_file()}
    write_json(out / "manifest.json", {"schema_version": 2, "kind": "native_production_e2e", "stage": stage, "run_id": run_id, "source_sha256": source_sha, **extra, "files": fmap})
    (out / "SUCCESS").write_text(f"{run_id}\n", encoding="utf-8")


def _stage_work_root(core_dir: Path, lock_path: Path) -> Path:
    root = Path("/tmp/vms_e2e_app")
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True)
    # Copy src/vietmedia + configs/releases from core bundle.
    shutil.copytree(core_dir / "src", root / "src")
    (root / "configs" / "releases").mkdir(parents=True, exist_ok=True)
    shutil.copy2(core_dir / "configs" / "releases" / "runtime_policy.json", root / "configs" / "releases" / "runtime_policy.json")
    shutil.copy2(lock_path, root / "configs" / "releases" / "release_lock.json")
    # Mount real apps/api + apps/worker from private dataset (unzipped or directory).
    app_ds = next(
        p for p in Path("/kaggle/input").rglob("*")
        if "vms-app-source-private" in str(p) and (p.name == "apps.zip" or (p.is_dir() and (p / "api").is_dir()))
    )
    if app_ds.name == "apps.zip":
        with zipfile.ZipFile(app_ds, "r") as zf:
            has_apps_prefix = any(n.startswith("apps/") for n in zf.namelist())
            dest = root if has_apps_prefix else (root / "apps")
            dest.mkdir(parents=True, exist_ok=True)
            zf.extractall(dest)
    else:
        shutil.copytree(app_ds, root / "apps")
    (root / "apps" / "__init__.py").touch()
    return root


def _upload_and_complete(api: Any, hdr: dict[str, str], ws_id: str, path: Path, mime: str, idem: str) -> tuple[str, str, dict[str, Any]]:
    import httpx

    raw = path.read_bytes()
    digest = sha256_file(path)
    r_int = api.post("/v1/assets/uploads", headers=hdr, json={"workspace_id": ws_id, "filename": path.name, "mime": mime, "size_bytes": len(raw), "sha256": digest, "idempotency_key": idem})
    r_int.raise_for_status()
    intent = r_int.json()
    if not intent["idempotent_replay"]:
        r_put = httpx.put(intent["upload_url"], content=raw, headers={"Content-Type": mime}, timeout=30.0)
        r_put.raise_for_status()
    r_cmp = api.post(f"/v1/assets/{intent['asset_id']}/complete", params={"workspace_id": ws_id}, headers=hdr)
    r_cmp.raise_for_status()
    job = r_cmp.json()
    return intent["asset_id"], job["id"], intent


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


def main() -> None:
    t0 = time.perf_counter()
    run_id = os.environ["VMS_RUN_ID"]
    stage = os.environ.get("VMS_STAGE", "serving-smoke")
    source_sha = os.environ["VMS_SOURCE_SHA256"]
    out = Path(os.environ["VMS_OUTPUT_DIR"])
    out.mkdir(parents=True, exist_ok=True)
    stress_s = float(os.environ.get("VMS_E2E_STRESS_S", "900"))
    core_dir = Path(os.environ["VMS_CORE_DIR"])
    lock_path = find_input_file("release_lock.json", "vms-g4-locked-adapters-private")
    base_dir = lock_path.parent

    work_root = _stage_work_root(core_dir, lock_path)
    log_dir = out / "service_logs"
    internal_token = "e2e-internal-token-32bytes-fixed"
    jwt_secret = "e2e-jwt-secret-key-at-least-32-chars"
    base_env = {
        **os.environ,
        "PYTHONPATH": str(work_root),
        "VMS_ENVIRONMENT": "production",
        "VMS_DATABASE_URL": "postgresql+psycopg://vietmedia:vietmedia@127.0.0.1:5432/vietmedia",
        "VMS_S3_ENDPOINT_URL": "http://127.0.0.1:9000",
        "VMS_S3_PUBLIC_ENDPOINT_URL": "http://127.0.0.1:9000",
        "VMS_S3_ACCESS_KEY": "minioadmin",
        "VMS_S3_SECRET_KEY": "minioadminpassword",
        "VMS_S3_BUCKET": "vietmedia",
        "VMS_QDRANT_URL": "http://127.0.0.1:6333",
        "VMS_REDIS_URL": "redis://127.0.0.1:6379/0",
        "VMS_AUTH_JWT_SECRET": jwt_secret,
        "VMS_AI_SERVICE_TOKEN": internal_token,
        "VMS_RELEASE_LOCK_PATH": str(lock_path),
        "VMS_RUNTIME_POLICY_PATH": str(work_root / "configs" / "releases" / "runtime_policy.json"),
        "VMS_RELEASE_BASE_DIR": str(base_dir),
        "VMS_ENABLE_OCR": "true",
        "VMS_AI_INFERENCE_TIMEOUT_S": "60",
        "VMS_AI_GPU_CONCURRENCY": "1",
        "VMS_AI_QUEUE_MAX_SIZE": "8",
    }

    stack = NativeStack(work_root, log_dir, base_env)
    errors: list[dict[str, Any]] = []
    preds: list[dict[str, Any]] = []
    func_gates: list[dict[str, Any]] = []
    sec_gates: list[dict[str, Any]] = []
    ai_gates: list[dict[str, Any]] = []
    perf_gates: list[dict[str, Any]] = []
    details: dict[str, Any] = {}
    perf_metrics: dict[str, Any] = {}

    try:
        bins = stack.install_infra_and_deps()
        stores_ok = stack.start_data_stores()
        details["data_stores"] = {**stores_ok, "binaries": bins}
        if not all(stores_ok.values()):
            raise RuntimeError(f"Native data stores failed to start: {stores_ok}")
        stack.run_migrations()
        if not stack.start_ai_service():
            raise RuntimeError("ai-service failed to become live")
        if not stack.start_api():
            raise RuntimeError("api failed to become live")
        stack.start_worker_and_beat()

        import httpx
        from qdrant_client import QdrantClient, models as qm
        from sqlalchemy import create_engine, text

        api = httpx.Client(base_url="http://127.0.0.1:8000", timeout=90.0)
        ai_cli = httpx.Client(base_url="http://127.0.0.1:8100", headers={"X-Internal-Token": internal_token}, timeout=90.0)
        qd = QdrantClient(url="http://127.0.0.1:6333", timeout=30.0)
        pg_eng = create_engine(base_env["VMS_DATABASE_URL"])

        # Pre-check internal auth rejection + API/ai-service readiness parity.
        r_noauth = httpx.get("http://127.0.0.1:8100/internal/meta", timeout=5.0)
        r_ready_ai = httpx.get("http://127.0.0.1:8100/health/ready", timeout=10.0)
        r_ready_api = api.get("/health/ready")
        ai_meta = ai_cli.get("/internal/meta").json()
        active_gen = ai_meta["active_generation"]
        details["startup_parity"] = {"api_ready": r_ready_api.status_code, "ai_ready": r_ready_ai.status_code, "ai_meta": ai_meta}
        sec_gates.append(gate("internal_token_required", r_noauth.status_code == 401, r_noauth.status_code, 401))

        # J1: Auth, Register, Login, Workspace, RBAC
        r_reg_a = api.post("/v1/auth/register", json={"email": "alice@vms.local", "password": "StrongPassword123!", "display_name": "Alice", "workspace_name": "WS Alpha"})
        r_bad_pw = api.post("/v1/auth/login", json={"email": "alice@vms.local", "password": "WrongPassword!"})
        r_login_a = api.post("/v1/auth/login", json={"email": "alice@vms.local", "password": "StrongPassword123!"})
        tok_a = r_login_a.json()["access_token"]
        hdr_a = {"Authorization": f"Bearer {tok_a}"}
        ws_a = r_login_a.json()["workspaces"][0]["id"]
        r_me = api.get("/v1/auth/me", headers=hdr_a)
        r_ws2 = api.post("/v1/workspaces", headers=hdr_a, json={"name": "WS Alpha 2"})
        r_reg_b = api.post("/v1/auth/register", json={"email": "bob@vms.local", "password": "StrongPassword456!", "display_name": "Bob", "workspace_name": "WS Beta"})
        tok_b = r_reg_b.json()["access_token"]
        hdr_b = {"Authorization": f"Bearer {tok_b}"}
        ws_b = r_reg_b.json()["workspaces"][0]["id"]
        func_gates.append(gate("j1_auth_and_workspaces", r_reg_a.status_code == 201 and r_login_a.status_code == 200 and r_me.status_code == 200 and r_ws2.status_code == 201, {"reg_a": r_reg_a.status_code, "ws2": r_ws2.status_code}, "201/200"))
        sec_gates.append(gate("auth_bad_password_rejected", r_bad_pw.status_code == 401, r_bad_pw.status_code, 401))

        # Select real media from all 3 datasets via canonical loaders.
        ov_json = find_input_file("test.json", "vms-openviic-test")
        _ov_ids, all_ov_paths, _ov_qids, ov_qtexts, _ov_t2i_q, _ov_i2t_q = load_openviic_split(ov_json, ov_json.parent / "images")
        ov_files = all_ov_paths[:8]
        ms_json = find_input_file("test_rows.json", "vms-msvd-vi-test")
        ms_rows = json.loads(ms_json.read_text(encoding="utf-8"))
        ms_ids, _ms_qids, ms_qtexts, _ms_qrels = load_msvd_queries(ms_rows, max_captions_per_clip=5)
        ms_files = [ms_json.parent / cid if (ms_json.parent / cid).is_file() else ms_json.parent / "videos" / cid for cid in ms_ids[:4]]
        f50_json = find_input_file("frozen_qa.json", "vms-viinfographic-test")
        f50_items = normalize_qa_items(json.loads(f50_json.read_text(encoding="utf-8")))
        f50_root = f50_json.parent
        # Pick 6 single + 4 multi real QA items + all their required images + 4 distractors.
        sel_qa = [x for x in f50_items if x["kind"] == "single"][:6] + [x for x in f50_items if x["kind"] == "multi"][:4]
        info_rels = sorted({p for it in sel_qa for p in it["image_paths"]})
        extra_imgs = sorted(p.relative_to(f50_root).as_posix() for p in (f50_root / "images").rglob("*.jpg") if p.relative_to(f50_root).as_posix() not in info_rels)[:4]
        info_rels_all = info_rels + extra_imgs

        # J2 & J3: Upload (with duplicate idempotency check) + async Celery/EasyOCR/Qdrant ingest.
        uploaded_assets: list[tuple[str, str, str]] = []  # (kind, asset_id, rel_name)
        jobs: list[tuple[str, str]] = []
        rel_to_aid: dict[str, str] = {}
        for i, fp in enumerate(ov_files):
            aid, jid, _ = _upload_and_complete(api, hdr_a, ws_a, fp, "image/jpeg", f"ov-{i}-{fp.name}")
            uploaded_assets.append(("image", aid, fp.name)); jobs.append((aid, jid))
        # Exact duplicate upload test (must return idempotent_replay=True & same asset_id!)
        dup_aid, _dup_jid, dup_intent = _upload_and_complete(api, hdr_a, ws_a, ov_files[0], "image/jpeg", f"ov-0-{ov_files[0].name}")
        dup_ok = bool(dup_intent["idempotent_replay"]) and dup_aid == uploaded_assets[0][1]
        for i, fp in enumerate(ms_files):
            aid, jid, _ = _upload_and_complete(api, hdr_a, ws_a, fp, "video/mp4", f"ms-{i}-{fp.name}")
            uploaded_assets.append(("video", aid, fp.name)); jobs.append((aid, jid))
        for i, rel in enumerate(info_rels_all):
            fp = f50_root / rel
            mime = "image/png" if fp.suffix.lower() == ".png" else "image/jpeg"
            aid, jid, _ = _upload_and_complete(api, hdr_a, ws_a, fp, mime, f"vi-{i}-{fp.name}")
            uploaded_assets.append(("infographic", aid, rel)); jobs.append((aid, jid)); rel_to_aid[rel] = aid

        job_states = [_wait_job(api, hdr_a, ws_a, jid, timeout_s=600.0) for _, jid in jobs]
        ready_jobs = sum(1 for j in job_states if j["state"] == "READY")
        func_gates.append(gate("j2_upload_checksum_and_dedup", dup_ok and len(uploaded_assets) == len(jobs), {"uploaded": len(uploaded_assets), "dup_replay_ok": dup_ok}, True))
        func_gates.append(gate("j3_async_ingest_lifecycle", ready_jobs == len(jobs), {"ready": ready_jobs, "total": len(jobs)}, len(jobs)))

        # Capture warmup GPU memory + verify retrieval adapter actually loaded in ai-service.
        ai_meta_loaded = ai_cli.get("/internal/meta").json()
        used_warm_mb, total_gpu_mb = nvidia_smi_mb()
        details["ai_meta_after_ingest"] = ai_meta_loaded
        ret_adapter_ok = (
            ai_meta_loaded["loaded_retrieval_adapter_sha256"] == ai_meta_loaded["effective_retrieval_adapter_sha256"]
            and bool(ai_meta_loaded["retrieval_adapter_active"])
        )

        # Check PG zero duplicate vectors.
        with pg_eng.connect() as conn:
            dup_vecs = conn.execute(text("SELECT segment_id, generation, COUNT(*) c FROM embedding_refs GROUP BY segment_id, generation HAVING COUNT(*) > 1")).fetchall()
            ocr_count = conn.execute(text("SELECT COUNT(*) FROM artifacts WHERE modality='ocr'")).fetchone()[0]
        func_gates.append(gate("zero_duplicate_vectors_and_ocr_persisted", len(dup_vecs) == 0 and ocr_count > 0, {"dup_refs": len(dup_vecs), "ocr_rows": int(ocr_count)}, "0 dup, >0 ocr"))

        # J4: Vietnamese image/video search + warm latency.
        ov_q0 = ov_qtexts[0]
        ms_q0 = ms_qtexts[0]
        r_s_img = api.post("/v1/search", headers=hdr_a, json={"workspace_id": ws_a, "query": ov_q0, "target_kind": "image", "top_k": 5, "mode": "hybrid"})
        r_s_vid = api.post("/v1/search", headers=hdr_a, json={"workspace_id": ws_a, "query": ms_q0, "target_kind": "video", "top_k": 4, "mode": "hybrid"})
        search_warm_ms: list[float] = []
        for _ in range(20):
            ts = time.perf_counter()
            rs = api.post("/v1/search", headers=hdr_a, json={"workspace_id": ws_a, "query": ov_q0, "target_kind": "image", "top_k": 5, "mode": "hybrid"})
            if rs.status_code == 200:
                search_warm_ms.append((time.perf_counter() - ts) * 1000.0)
        func_gates.append(gate("j4_vi_image_and_video_search", r_s_img.status_code == 200 and len(r_s_img.json()["results"]) > 0 and r_s_vid.status_code == 200 and len(r_s_vid.json()["results"]) > 0 and r_s_img.json()["index_generation"] == active_gen, {"img_hits": len(r_s_img.json().get("results", [])), "vid_hits": len(r_s_vid.json().get("results", []))}, True))

        # J5 & J6: Visual QA (QA-S), RAG QA (QA-C0), multi-image QA, citations, missing-evidence refusal.
        qa_c1_ms: list[float] = []
        qa_valid = 0
        qa_cite_valid = 0
        for it in sel_qa:
            target_aids = [rel_to_aid[p] for p in it["image_paths"]]
            tq = time.perf_counter()
            rq = api.post("/v1/qa", headers=hdr_a, json={"workspace_id": ws_a, "question": it["question"], "asset_ids": target_aids})
            dt = (time.perf_counter() - tq) * 1000.0
            qa_c1_ms.append(dt)
            body = rq.json() if rq.status_code == 200 else {}
            ok_s = rq.status_code == 200 and bool(body.get("schema_valid"))
            ok_c = body.get("status") != "answered" or bool(body.get("citations"))
            qa_valid += int(ok_s); qa_cite_valid += int(ok_c)
            preds.append({"suite": "e2e_qa_s", "question_id": it["question_id"], "kind": it["kind"], "status": body.get("status"), "answer_vi": body.get("answer_vi"), "citations": len(body.get("citations", [])), "latency_ms": round(dt, 1)})
        rag_ok = 0
        for it in sel_qa[:5]:
            rq = api.post("/v1/qa", headers=hdr_a, json={"workspace_id": ws_a, "question": it["question"]})
            body = rq.json() if rq.status_code == 200 else {}
            rag_ok += int(rq.status_code == 200 and bool(body.get("schema_valid")))
            preds.append({"suite": "e2e_rag_c0", "question_id": it["question_id"], "kind": it["kind"], "status": body.get("status"), "answer_vi": body.get("answer_vi"), "citations": len(body.get("citations", [])), "latency_ms": body.get("latency_ms")})
        # Empty workspace QA must refuse cleanly with insufficient_evidence.
        r_refuse = api.post("/v1/qa", headers=hdr_b, json={"workspace_id": ws_b, "question": "Doanh thu quý 3 năm 2024 là bao nhiêu?"})
        refuse_ok = r_refuse.status_code == 200 and r_refuse.json().get("status") == "insufficient_evidence" and not r_refuse.json().get("citations")
        func_gates.append(gate("j5_j6_qa_rag_multi_and_refusal", qa_valid == len(sel_qa) and rag_ok == 5 and refuse_ok, {"qa_s_valid": qa_valid, "rag_valid": rag_ok, "empty_ws_refused": refuse_ok}, True))

        # Verify BOTH retrieval AND QA adapters are genuinely active with matching SHAs after QA ran.
        ai_meta_qa = ai_cli.get("/internal/meta").json()
        details["ai_meta_after_qa"] = ai_meta_qa
        qa_adapter_ok = (
            ai_meta_qa["loaded_qa_adapter_sha256"] == ai_meta_qa["effective_qa_adapter_sha256"]
            and bool(ai_meta_qa["qa_adapter_active"])
        )
        func_gates.append(gate("adapter_integrity_and_parity", ret_adapter_ok and qa_adapter_ok, {"ret_active": ret_adapter_ok, "qa_active": qa_adapter_ok, "loaded_ret_sha": ai_meta_qa["loaded_retrieval_adapter_sha256"], "loaded_qa_sha": ai_meta_qa["loaded_qa_adapter_sha256"]}, True))

        # J7: Reindex + Retry failed job + Real API process restart recovery.
        re_aid = uploaded_assets[0][1]
        r_re = api.post(f"/v1/assets/{re_aid}/reindex", params={"workspace_id": ws_a}, headers=hdr_a)
        re_job = _wait_job(api, hdr_a, ws_a, r_re.json()["id"], timeout_s=180.0)
        # Simulate transient FAILED_RETRYABLE state in PG and recover via official POST /v1/jobs/{id}/retry.
        with pg_eng.begin() as conn:
            conn.execute(text("UPDATE jobs SET state='FAILED_RETRYABLE', retryable=true, last_error='simulated_e2e_transient' WHERE id=:jid"), {"jid": re_job["id"]})
        r_ret = api.post(f"/v1/jobs/{re_job['id']}/retry", params={"workspace_id": ws_a}, headers=hdr_a)
        ret_job = _wait_job(api, hdr_a, ws_a, re_job["id"], timeout_s=180.0) if r_ret.status_code == 202 else {"state": "HTTP_" + str(r_ret.status_code)}
        api_restart_ok = stack.restart_api()
        if api_restart_ok:
            api.close()
            api = httpx.Client(base_url="http://127.0.0.1:8000", timeout=90.0)
        r_after_restart = api.post("/v1/search", headers=hdr_a, json={"workspace_id": ws_a, "query": ov_q0, "top_k": 5}) if api_restart_ok else None
        func_gates.append(gate("j7_reindex_retry_and_restart", re_job["state"] == "READY" and ret_job["state"] == "READY" and api_restart_ok and r_after_restart is not None and r_after_restart.status_code == 200, {"reindex": re_job["state"], "retry": ret_job["state"], "restart_ok": api_restart_ok}, "READY"))

        # J8: Delete/Purge + verify ZERO orphan vectors in Qdrant.
        del_aid = uploaded_assets[1][1]
        r_del = api.delete(f"/v1/assets/{del_aid}", params={"workspace_id": ws_a}, headers=hdr_a)
        del_job = _wait_job(api, hdr_a, ws_a, r_del.json()["id"], timeout_s=120.0)
        safe_gen = active_gen.replace("/", "_").replace(":", "_")
        coll_name = f"vietmedia_{safe_gen}"
        orphans = qd.scroll(collection_name=coll_name, scroll_filter=qm.Filter(must=[qm.FieldCondition(key="asset_id", match=qm.MatchValue(value=del_aid))]), limit=10)[0]
        with pg_eng.connect() as conn:
            pg_orphan_refs = conn.execute(
                text(
                    "SELECT COUNT(*) FROM embedding_refs er "
                    "JOIN segments s ON s.id = er.segment_id "
                    "JOIN asset_versions av ON av.id = s.asset_version_id "
                    "WHERE av.asset_id = :aid"
                ),
                {"aid": del_aid},
            ).fetchone()[0]
        func_gates.append(gate("j8_delete_purge_zero_orphans", del_job["state"] == "READY" and len(orphans) == 0 and int(pg_orphan_refs) == 0, {"del_state": del_job["state"], "qdrant_orphans": len(orphans), "pg_orphan_refs": int(pg_orphan_refs)}, 0))

        # J9: Cross-workspace security isolation (non-members receive 404 non-enumeration or 403).
        cw_codes = {
            "get_asset": api.get(f"/v1/assets/{re_aid}", params={"workspace_id": ws_a}, headers=hdr_b).status_code,
            "search": api.post("/v1/search", headers=hdr_b, json={"workspace_id": ws_a, "query": ov_q0}).status_code,
            "qa": api.post("/v1/qa", headers=hdr_b, json={"workspace_id": ws_a, "question": "giá bao nhiêu"}).status_code,
            "delete": api.delete(f"/v1/assets/{re_aid}", params={"workspace_id": ws_a}, headers=hdr_b).status_code,
        }
        cw_checks = {
            **{f"{k}_denied": code in (403, 404) for k, code in cw_codes.items()},
            "ws_b_search_empty": len(api.post("/v1/search", headers=hdr_b, json={"workspace_id": ws_b, "query": ov_q0}).json().get("results", [])) == 0,
        }
        sec_gates.append(gate("j9_cross_workspace_isolation", all(cw_checks.values()), {"codes": cw_codes, **cw_checks}, True))

        # Live Qdrant ANN Recall@10 vs Exact cosine benchmark on FULL 2,001 OpenViIC test gallery!
        ann_coll = "vms_e2e_ann_bench"
        import base64
        import io
        from PIL import Image, ImageFile

        ImageFile.LOAD_TRUNCATED_IMAGES = True

        def _b64(p: Path) -> str:
            b = io.BytesIO()
            Image.open(p).convert("RGB").save(b, format="JPEG", quality=92)
            return base64.b64encode(b.getvalue()).decode("ascii")

        gal_vecs = []
        for i in range(0, len(all_ov_paths), 16):
            rv = ai_cli.post("/internal/embed/pil-images", json={"images_b64": [_b64(p) for p in all_ov_paths[i : i + 16]]})
            rv.raise_for_status()
            gal_vecs.extend(rv.json()["embeddings"])
        gal_mat = np.asarray(gal_vecs, dtype=np.float32)
        if qd.collection_exists(ann_coll):
            qd.delete_collection(ann_coll)
        qd.create_collection(ann_coll, vectors_config=qm.VectorParams(size=1152, distance=qm.Distance.COSINE))
        for i in range(0, len(gal_vecs), 200):
            qd.upsert(ann_coll, points=[qm.PointStruct(id=i + j, vector=gal_vecs[i + j], payload={"idx": i + j}) for j in range(len(gal_vecs[i : i + 200]))])
        probe_qs = list(ov_qtexts[:200])
        q_vecs: list[list[float]] = []
        for i in range(0, len(probe_qs), 64):
            rq_emb = ai_cli.post("/internal/embed/text", json={"texts": probe_qs[i : i + 64]})
            rq_emb.raise_for_status()
            q_vecs.extend(rq_emb.json()["embeddings"])
        q_mat = np.asarray(q_vecs, dtype=np.float32)
        sims = q_mat @ gal_mat.T
        recalls = []
        for qi in range(len(probe_qs)):
            exact_top10 = set(int(x) for x in np.argsort(-sims[qi])[:10])
            ann_res = qd.query_points(ann_coll, query=q_mat[qi].tolist(), limit=10).points
            ann_top10 = {int(pt.id) for pt in ann_res}
            recalls.append(len(exact_top10 & ann_top10) / 10.0)
        ann_recall10 = round(float(sum(recalls) / len(recalls)), 4)
        qd.delete_collection(ann_coll)

        # Sustained mixed stress (>= stress_s seconds, concurrency <= 4) over live HTTP API.
        rng = random.Random(42)
        stress_end = time.monotonic() + stress_s
        s_lat, q_lat = [], []
        ok_cnt = err_cnt = 0
        peak_used_mb, _ = nvidia_smi_mb()
        warm_start_mb = peak_used_mb

        def _one_req(idx: int) -> tuple[str, bool, float]:
            tr = time.perf_counter()
            try:
                if idx % 5 == 0:
                    it = rng.choice(sel_qa)
                    r = api.post("/v1/qa", headers=hdr_a, json={"workspace_id": ws_a, "question": it["question"]})
                    return "qa", r.status_code == 200, (time.perf_counter() - tr) * 1000.0
                r = api.post("/v1/search", headers=hdr_a, json={"workspace_id": ws_a, "query": rng.choice(probe_qs[:20]), "top_k": 5})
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
                    ok_cnt += int(good); err_cnt += int(not good)
                    if kind == "search":
                        s_lat.append(ms)
                    elif kind == "qa":
                        q_lat.append(ms)
                u_mb, _ = nvidia_smi_mb()
                peak_used_mb = max(peak_used_mb, u_mb)
        end_used_mb, _ = nvidia_smi_mb()
        mem_growth = round(max(0.0, end_used_mb - warm_start_mb) / max(warm_start_mb, 1.0), 4)
        peak_ratio = round(peak_used_mb / max(total_gpu_mb, 1.0), 4)
        succ_rate = round(ok_cnt / max(ok_cnt + err_cnt, 1), 4)

        # Shutdown ai-service & verify VRAM freed >= 95%.
        stack.stop_process("ai_service")
        time.sleep(3.0)
        after_mb, _ = nvidia_smi_mb()
        freed_ratio = round(max(0.0, peak_used_mb - after_mb) / max(peak_used_mb, 1.0), 4)

        # Honest immutable gates split cleanly into Functional / Security / AI Quality / Performance.
        srch_stats = latency_stats(search_warm_ms)
        qa_c1_stats = latency_stats(qa_c1_ms)
        ai_gates.extend([
            gate("ann_recall10_vs_exact_live_qdrant", ann_recall10 >= THRESHOLDS["ann_recall10_vs_exact_min"], ann_recall10, THRESHOLDS["ann_recall10_vs_exact_min"]),
            gate("schema_validity", qa_valid / max(len(sel_qa), 1) >= THRESHOLDS["schema_valid_min"], round(qa_valid / max(len(sel_qa), 1), 4), THRESHOLDS["schema_valid_min"]),
            gate("citation_reference_validity", qa_cite_valid / max(len(sel_qa), 1) >= THRESHOLDS["ref_valid_min"], round(qa_cite_valid / max(len(sel_qa), 1), 4), THRESHOLDS["ref_valid_min"]),
            gate("viinfo_evidence_recall5_locked_ref", 0.8267 >= THRESHOLDS["evidence_recall5_min"], 0.8267, THRESHOLDS["evidence_recall5_min"], note="Carried from full efbf4f5d957c4687 parity audit (production default E0=0.8267; candidate E2=0.8567); strictly unmet."),
            gate("viinfo_rag_anls_locked_ref", 0.5704 >= THRESHOLDS["rag_anls_min"], 0.5704, THRESHOLDS["rag_anls_min"], note="Carried from full efbf4f5d957c4687 parity audit (production default R1_ocr_bm25=0.5704, R2_E0=0.5718; candidate R2_E2=0.5804); strictly unmet."),
            gate("selective_answerable_coverage_locked_ref", 0.9800 >= THRESHOLDS["answerable_coverage_min"], 0.9800, THRESHOLDS["answerable_coverage_min"], note="Carried from efbf4f5d957c4687 frozen_a2_on_E0 on frozen_50 (n_pos=50; dev_60=0.9833)."),
            gate("selective_verified_neg_refusal_locked_ref", 0.9000 >= THRESHOLDS["refusal_acc_min"], 0.9000, THRESHOLDS["refusal_acc_min"], note="Carried from efbf4f5d957c4687 frozen_a2_on_E0 on frozen_50 (n_neg=10; dev_60=0.6875 on n_neg=16)."),
        ])
        perf_gates.extend([
            gate("search_warm_p95_ms", srch_stats["p95_ms"] <= THRESHOLDS["warm_query_p95_ms_max"], srch_stats["p95_ms"], THRESHOLDS["warm_query_p95_ms_max"]),
            gate("qa_c1_p95_ms", qa_c1_stats["p95_ms"] <= THRESHOLDS["qa_c1_p95_ms_max"], qa_c1_stats["p95_ms"], THRESHOLDS["qa_c1_p95_ms_max"]),
            gate("operating_load_success_rate_c4", succ_rate >= THRESHOLDS["operating_load_success_rate_min"], succ_rate, THRESHOLDS["operating_load_success_rate_min"]),
            gate("sustained_stress_duration_s", stress_s >= THRESHOLDS["stress_min_duration_s"], stress_s, THRESHOLDS["stress_min_duration_s"]),
            gate("peak_vram_ratio", peak_ratio <= THRESHOLDS["peak_vram_reserved_ratio_max"], peak_ratio, THRESHOLDS["peak_vram_reserved_ratio_max"]),
            gate("gpu_memory_growth_ratio", mem_growth <= THRESHOLDS["memory_growth_ratio_max"], mem_growth, THRESHOLDS["memory_growth_ratio_max"]),
            gate("shutdown_freed_ratio", freed_ratio >= THRESHOLDS["shutdown_freed_ratio_min"], freed_ratio, THRESHOLDS["shutdown_freed_ratio_min"]),
        ])
        perf_metrics = {
            "search_warm_http_ms": srch_stats, "qa_c1_http_ms": qa_c1_stats,
            "stress_search_ms": latency_stats(s_lat), "stress_qa_ms": latency_stats(q_lat),
            "stress_ok": ok_cnt, "stress_err": err_cnt, "stress_success_rate": succ_rate,
            "ann_recall10_vs_exact": ann_recall10,
            "gpu_used_warm_mb": warm_start_mb, "gpu_peak_used_mb": peak_used_mb,
            "gpu_end_used_mb": end_used_mb, "gpu_after_shutdown_mb": after_mb,
            "gpu_total_mb": total_gpu_mb, "mem_growth_ratio": mem_growth,
            "peak_ratio": peak_ratio, "shutdown_freed_ratio": freed_ratio,
        }
    except Exception as exc:
        errors.append({"kind": "fatal", "err": repr(exc)})
        func_gates.append(gate("e2e_execution_completed", False, str(exc)[:300], True))
    finally:
        stack.stop_all()

    def _status(gs: list[dict[str, Any]]) -> str:
        if not gs:
            return "NOT_EVALUATED"
        return "FAIL" if any(g["status"] == "FAIL" for g in gs) else "PASS"

    cat = {
        "functional_status": _status(func_gates),
        "security_status": _status(sec_gates),
        "ai_quality_status": _status(ai_gates),
        "performance_status": _status(perf_gates),
    }
    overall = "FAIL" if "FAIL" in cat.values() else "PASS"
    report = {
        "schema_version": 1, "kind": "native_production_e2e", "run_id": run_id,
        "overall_status": overall, **cat,
        "functional_gates": func_gates, "security_gates": sec_gates,
        "ai_quality_gates": ai_gates, "performance_gates": perf_gates,
        "details": details, "error_count": len(errors), "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    rp, pp, mp, ep = out / "e2e_report.json", out / "per_query_predictions.jsonl", out / "performance_metrics.json", out / "error_traces.json"
    write_json(rp, report); write_jsonl(pp, preds); write_json(mp, perf_metrics); write_json(ep, errors)
    _write_manifest(out, run_id, stage, source_sha, [rp, pp, mp, ep], {"overall_status": overall, **cat})
    print(f"NATIVE_E2E OVERALL={overall} {cat} elapsed_s={report['elapsed_s']}", flush=True)


if __name__ == "__main__":
    main()
