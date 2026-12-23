"""NB05 — Thin Kaggle orchestrator for G3 retrieval dev ablations (uses src.vietmedia)."""

from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from offline.evaluation import (
    compute_similarity_matrix,
    evaluate_rankings,
    load_msvd_queries,
    load_openviic_split,
    write_eval_manifest,
)
from src.vietmedia.config import RetrievalConfig
from src.vietmedia.retrieval import SiglipRetrievalEncoder, aggregate_frame_embeddings

MODEL_REVISIONS = {
    "google/siglip2-so400m-patch14-384": "e8e487298228002f3d8a82e0cd5c8ea9c567f57f",
    "google/siglip-so400m-patch14-384": "main",
}


def _rrf_fuse(sim_a: np.ndarray, sim_b: np.ndarray, k: int = 60) -> np.ndarray:
    q, d = sim_a.shape
    fused = np.zeros((q, d), dtype=np.float32)
    for qi in range(q):
        for sim in (sim_a, sim_b):
            order = np.argsort(-sim[qi], kind="mergesort")[:200]
            for rank, di in enumerate(order, start=1):
                fused[qi, di] += 1.0 / (k + rank)
    return fused


def _find_dir(env_key: str, marker: str, sibling: str) -> Path:
    explicit = os.environ.get(env_key)
    if explicit:
        return Path(explicit)
    for cand in Path("/kaggle/input").rglob(marker):
        if (cand.parent / sibling).is_dir():
            return cand.parent
    raise FileNotFoundError(f"Set {env_key} or mount dataset containing {marker}")


def main() -> None:
    run_id = os.environ["VMS_RUN_ID"]
    stage = os.environ.get("VMS_STAGE", "nb05")
    source_sha = os.environ["VMS_SOURCE_SHA256"]
    out = Path(os.environ["VMS_OUTPUT_DIR"])
    out.mkdir(parents=True, exist_ok=True)

    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-q",
            "transformers>=4.49.0",
            "accelerate",
            "sentencepiece",
            "pillow",
            "opencv-python-headless",
        ],
        check=True,
    )
    ov_root = _find_dir("VMS_OPENVIIC_ROOT", "dev.json", "images")
    ms_root = _find_dir("VMS_MSVD_ROOT", "rows.json", "videos")

    ov_ids, ov_paths, ov_qids, ov_texts, ov_qrels, _ = load_openviic_split(ov_root / "dev.json", ov_root / "images")
    ms_rows = json.loads((ms_root / "rows.json").read_text(encoding="utf-8"))
    ms_ids, ms_qids, ms_texts, ms_qrels = load_msvd_queries(ms_rows, max_captions_per_clip=5)

    rows = []
    best_sims: dict[str, dict[str, np.ndarray]] = {"openviic_dev": {}, "msvd_vi_dev": {}}
    models = tuple(MODEL_REVISIONS.keys())

    for model_id in models:
        rev = MODEL_REVISIONS[model_id]
        cfg = RetrievalConfig(model_id=model_id, model_revision=rev, processor_revision=rev)
        enc = SiglipRetrievalEncoder(cfg, device="cuda")
        enc.load()
        ov_img = enc.encode_images(ov_paths)
        ms_f = enc.encode_videos([ms_root / cid for cid in ms_ids], num_frames=4)
        ms_clip = np.stack([aggregate_frame_embeddings(ms_f[i], method="mean") for i in range(len(ms_ids))])

        for pad, lower, label in (
            (True, False, "pad_dynamic_orig"),
            ("max_length", False, "pad_max64_orig"),
            ("max_length", True, "pad_max64_lower"),
        ):
            ov_t = enc.encode_texts(ov_texts, padding=pad, lowercase=lower)
            ov_sim = compute_similarity_matrix(ov_t, ov_img)
            m_ov, _ = evaluate_rankings(ov_sim, ov_qids, ov_ids, ov_qrels)
            rows.append({"dataset": "openviic_dev", "variant": label, "model_id": model_id, **m_ov})
            if label == "pad_max64_lower":
                best_sims["openviic_dev"][model_id] = ov_sim

            ms_t = enc.encode_texts(ms_texts, padding=pad, lowercase=lower)
            ms_sim = compute_similarity_matrix(ms_t, ms_clip)
            m_ms, _ = evaluate_rankings(ms_sim, ms_qids, ms_ids, ms_qrels)
            rows.append({"dataset": "msvd_vi_dev", "variant": label, "model_id": model_id, **m_ms})
            if label == "pad_max64_lower":
                best_sims["msvd_vi_dev"][model_id] = ms_sim

    for ds, qids, dids, qrels in (
        ("openviic_dev", ov_qids, ov_ids, ov_qrels),
        ("msvd_vi_dev", ms_qids, ms_ids, ms_qrels),
    ):
        sa, sb = best_sims[ds][models[0]], best_sims[ds][models[1]]
        for w in (0.5, 0.7):
            m, _ = evaluate_rankings(w * sa + (1.0 - w) * sb, qids, dids, qrels)
            rows.append({"dataset": ds, "variant": f"cos_fusion_w{int(w * 10)}", "model_id": "siglip2+siglip", **m})
        m_rrf, _ = evaluate_rankings(_rrf_fuse(sa, sb), qids, dids, qrels)
        rows.append({"dataset": ds, "variant": "rrf_k60", "model_id": "siglip2+siglip", **m_rrf})

    csv_path = out / "ablation_results.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    write_eval_manifest(
        out,
        kind="g3_nb05_ablation",
        stage=stage,
        run_id=run_id,
        source_sha256=source_sha,
        file_paths=[csv_path],
        extra_meta={"core_sha256": os.environ.get("VMS_CORE_SHA256")},
    )


if __name__ == "__main__":
    main()
