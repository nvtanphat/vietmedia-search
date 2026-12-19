"""NB03 — Thin Kaggle orchestrator for MSVD-Vi dev video baseline (uses src.vietmedia)."""
from __future__ import annotations

import csv
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from src.vietmedia.configuration import RetrievalConfig
from src.vietmedia.eval import aggregate_frame_embeddings, compute_similarity_matrix, evaluate_rankings
from src.vietmedia.retrieval import SiglipRetrievalEncoder, validate_unique_ids


def _sha256_file(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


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
    stage = os.environ.get("VMS_STAGE", "nb03")
    source_sha = os.environ["VMS_SOURCE_SHA256"]
    out = Path(os.environ["VMS_OUTPUT_DIR"])
    out.mkdir(parents=True, exist_ok=True)

    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers>=4.49.0", "accelerate", "sentencepiece", "pillow", "opencv-python-headless"], check=True)
    data_root = _find_dataset_root()
    rows_all = json.loads((data_root / "rows.json").read_text(encoding="utf-8"))
    clip_ids = [r["video"] for r in rows_all]
    validate_unique_ids(clip_ids, "clip_ids")
    video_paths = [data_root / cid for cid in clip_ids]
    queries = []
    for r in rows_all:
        seen = set()
        for raw in r.get("captions", []):
            for line in raw.splitlines():
                txt = " ".join(line.strip().split())
                if txt and txt.lower() not in seen:
                    seen.add(txt.lower())
                    queries.append((f"{r['video']}::q{len(seen)}", r["video"], txt))
                    if len(seen) >= 5:
                        break
            if len(seen) >= 5:
                break

    qids = [q[0] for q in queries]
    qrels = {q[0]: {q[1]} for q in queries}
    results = []
    for model_id in ("google/siglip2-so400m-patch14-384", "google/siglip-so400m-patch14-384"):
        cfg = RetrievalConfig(model_id=model_id, model_revision="main", processor_revision="main", num_video_frames=8)
        enc = SiglipRetrievalEncoder(cfg, device="cuda")
        enc.load()
        f8 = enc.encode_videos(video_paths, num_frames=8)
        txt_mat = enc.encode_texts([q[2] for q in queries])
        for nf, idxs in ((4, [0, 2, 4, 6]), (8, list(range(8)))):
            sub = f8[:, idxs, :]
            for agg in ("mean", "max", "top_m"):
                clip_mat = np.stack([aggregate_frame_embeddings(sub[i], method=agg, top_m=2) for i in range(len(clip_ids))])
                sim = compute_similarity_matrix(txt_mat, clip_mat)
                metrics, _ = evaluate_rankings(sim, qids, clip_ids, qrels)
                results.append({"dataset": "msvd_vi_dev", "model_id": model_id, "num_frames": nf, "aggregation": agg, **metrics})

    csv_path = out / "baseline_results.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if (rows := results) else [])
        w.writeheader()
        w.writerows(results)
    _write_json(
        out / "manifest.json",
        {"schema_version": 1, "kind": "g2_nb03_video_baseline", "stage": stage, "run_id": run_id,
         "core_sha256": os.environ.get("VMS_CORE_SHA256"), "source_sha256": source_sha,
         "files": {"baseline_results.csv": _sha256_file(csv_path)}},
    )
    (out / "SUCCESS").write_text(run_id + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
