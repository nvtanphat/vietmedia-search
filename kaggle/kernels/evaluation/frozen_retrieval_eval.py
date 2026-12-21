"""NB06 — Thin Kaggle orchestrator for LOCKED G4 frozen retrieval evaluation.

ENFORCES release_lock.json with require_locked=True.
Refuses to run against a draft lock or unpinned config.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from src.vietmedia.configuration import ReleaseLock
from src.vietmedia.eval import aggregate_frame_embeddings, compute_similarity_matrix, evaluate_rankings
from src.vietmedia.retrieval import SiglipRetrievalEncoder, validate_unique_ids


def _sha256_file(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main() -> None:
    run_id = os.environ["VMS_RUN_ID"]
    stage = os.environ.get("VMS_STAGE", "frozen-retrieval-eval")
    source_sha = os.environ["VMS_SOURCE_SHA256"]
    out = Path(os.environ["VMS_OUTPUT_DIR"])
    out.mkdir(parents=True, exist_ok=True)

    lock_path = Path(os.environ["VMS_RELEASE_LOCK_PATH"])
    lock = ReleaseLock.from_file(lock_path)
    lock.validate(require_locked=True, verify_adapter_files=True, base_dir=lock_path.parent)

    ov_root = Path(os.environ["VMS_OPENVIIC_TEST_ROOT"])
    ms_root = Path(os.environ["VMS_MSVD_TEST_ROOT"])

    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers>=4.49.0", "peft>=0.14.0", "accelerate", "sentencepiece", "pillow", "opencv-python-headless"], check=True)
    enc = SiglipRetrievalEncoder(lock.retrieval, device="cuda")
    enc.load(base_dir=lock_path.parent)

    # 1. OpenViIC official frozen test
    ov_test = json.loads((ov_root / "test.json").read_text(encoding="utf-8"))
    ov_ids = sorted(ov_test.keys())
    validate_unique_ids(ov_ids, "openviic_test_ids")
    ov_caps = []
    for iid in ov_ids:
        entry = ov_test[iid]
        raw_list = entry["captions"] if isinstance(entry, dict) else entry
        seen = set()
        for idx, raw in enumerate(raw_list):
            for line in raw.splitlines():
                txt = " ".join(line.strip().split())
                if txt and txt.lower() not in seen:
                    seen.add(txt.lower())
                    ov_caps.append((f"{iid}::c{idx}::{len(seen)}", iid, txt))
    ov_img_mat = enc.encode_images([ov_root / "images" / iid for iid in ov_ids])
    ov_txt_mat = enc.encode_texts([c[2] for c in ov_caps])
    ov_sim = compute_similarity_matrix(ov_txt_mat, ov_img_mat)
    ov_qids = [c[0] for c in ov_caps]
    ov_t2i_qrels = {c[0]: {c[1]} for c in ov_caps}
    ov_i2t_qrels: dict[str, set[str]] = {}
    for qid, iid, _ in ov_caps:
        ov_i2t_qrels.setdefault(iid, set()).add(qid)
    ov_t2i, _ = evaluate_rankings(ov_sim, ov_qids, ov_ids, ov_t2i_qrels)
    ov_i2t, _ = evaluate_rankings(ov_sim.T, ov_ids, ov_qids, ov_i2t_qrels)

    # 2. MSVD-Vi frozen test
    ms_rows = json.loads((ms_root / "test_rows.json").read_text(encoding="utf-8"))
    ms_ids = [r["video"] for r in ms_rows]
    validate_unique_ids(ms_ids, "msvd_test_ids")
    ms_queries = []
    for r in ms_rows:
        seen = set()
        for raw in r.get("captions", []):
            for line in raw.splitlines():
                txt = " ".join(line.strip().split())
                if txt and txt.lower() not in seen:
                    seen.add(txt.lower())
                    ms_queries.append((f"{r['video']}::q{len(seen)}", r["video"], txt))
                    if len(seen) >= 5:
                        break
            if len(seen) >= 5:
                break
    ms_frames = enc.encode_videos(
        [ms_root / cid if (ms_root / cid).is_file() else ms_root / "videos" / cid for cid in ms_ids],
        num_frames=lock.retrieval.num_video_frames,
    )
    ms_clip_mat = np.stack([aggregate_frame_embeddings(ms_frames[i], method=lock.retrieval.video_pooling) for i in range(len(ms_ids))])
    ms_txt_mat = enc.encode_texts([q[2] for q in ms_queries])
    ms_sim = compute_similarity_matrix(ms_txt_mat, ms_clip_mat)
    ms_t2v, _ = evaluate_rankings(ms_sim, [q[0] for q in ms_queries], ms_ids, {q[0]: {q[1]} for q in ms_queries})

    rows = [
        {"dataset": "openviic_frozen_test", "task": "text_to_image", "model_id": lock.retrieval.model_id, "adapter_sha256": enc.loaded_adapter_sha256 or "", **ov_t2i},
        {"dataset": "openviic_frozen_test", "task": "image_to_text", "model_id": lock.retrieval.model_id, "adapter_sha256": enc.loaded_adapter_sha256 or "", **ov_i2t},
        {"dataset": "msvd_vi_frozen_test", "task": "text_to_video", "model_id": lock.retrieval.model_id, "adapter_sha256": enc.loaded_adapter_sha256 or "", **ms_t2v},
    ]
    csv_path = out / "frozen_retrieval_results.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    _write_json(
        out / "manifest.json",
        {"schema_version": 2, "kind": "g4_nb06_frozen_retrieval", "stage": stage, "run_id": run_id,
         "release_id": lock.release_id, "config_hash": lock.config_hash(),
         "loaded_adapter_sha256": enc.loaded_adapter_sha256,
         "core_sha256": os.environ.get("VMS_CORE_SHA256"), "source_sha256": source_sha,
         "files": {"frozen_retrieval_results.csv": _sha256_file(csv_path)}},
    )
    (out / "SUCCESS").write_text(run_id + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
