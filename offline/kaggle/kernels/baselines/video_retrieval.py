"""G2 — Thin Kaggle orchestrator for MSVD-Vi video retrieval baseline (uses offline.evaluation)."""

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
    write_eval_manifest,
)
from src.vietmedia.config import RetrievalConfig
from src.vietmedia.retrieval import SiglipRetrievalEncoder, aggregate_frame_embeddings

MODEL_REVISIONS = {
    "google/siglip2-so400m-patch14-384": "e8e487298228002f3d8a82e0cd5c8ea9c567f57f",
    "google/siglip-so400m-patch14-384": "main",
}


def _find_dataset_root() -> Path:
    explicit = os.environ.get("VMS_MSVD_ROOT")
    if explicit:
        return Path(explicit)
    for cand in Path("/kaggle/input").rglob("rows.json"):
        if (cand.parent / "videos").is_dir():
            return cand.parent
    raise FileNotFoundError("Set VMS_MSVD_ROOT or mount MSVD-Vi dev dataset")


def main() -> None:
    run_id = os.environ["VMS_RUN_ID"]
    stage = os.environ.get("VMS_STAGE", "video-baseline")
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
    data_root = _find_dataset_root()
    rows_all = json.loads((data_root / "rows.json").read_text(encoding="utf-8"))
    clip_ids, qids, qtexts, qrels = load_msvd_queries(rows_all, max_captions_per_clip=5)
    video_paths = [data_root / cid for cid in clip_ids]

    results = []
    for model_id, rev in MODEL_REVISIONS.items():
        cfg = RetrievalConfig(model_id=model_id, model_revision=rev, processor_revision=rev, num_video_frames=8)
        enc = SiglipRetrievalEncoder(cfg, device="cuda")
        enc.load()
        f8 = enc.encode_videos(video_paths, num_frames=8)
        txt_mat = enc.encode_texts(qtexts)
        enc.unload()
        for nf, idxs in ((4, [0, 2, 4, 6]), (8, list(range(8)))):
            sub = f8[:, idxs, :]
            for agg in ("mean", "max", "top_m"):
                clip_mat = np.stack(
                    [aggregate_frame_embeddings(sub[i], method=agg, top_m=2) for i in range(len(clip_ids))]
                )
                sim = compute_similarity_matrix(txt_mat, clip_mat)
                metrics, _ = evaluate_rankings(sim, qids, clip_ids, qrels)
                results.append(
                    {"dataset": "msvd_vi_dev", "model_id": model_id, "num_frames": nf, "aggregation": agg, **metrics}
                )

    csv_path = out / "baseline_results.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0].keys()) if results else [])
        w.writeheader()
        w.writerows(results)
    write_eval_manifest(
        out,
        kind="g2_nb03_video_baseline",
        stage=stage,
        run_id=run_id,
        source_sha256=source_sha,
        file_paths=[csv_path],
        extra_meta={"core_sha256": os.environ.get("VMS_CORE_SHA256")},
    )


if __name__ == "__main__":
    main()
