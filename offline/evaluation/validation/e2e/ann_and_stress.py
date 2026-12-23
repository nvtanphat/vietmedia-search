"""Live Qdrant ANN Recall@10 benchmark and mixed HTTP stress runner for native E2E."""

from __future__ import annotations

import base64
import concurrent.futures
import io
import random
import time
from pathlib import Path
from typing import Any

import numpy as np

from ..common import latency_stats
from .native_services import nvidia_smi_mb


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
