"""NB05 — Thin Kaggle orchestrator for G3 retrieval dev ablations (uses src.vietmedia)."""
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

    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers>=4.49.0", "accelerate", "sentencepiece", "pillow", "opencv-python-headless"], check=True)
    ov_root = _find_dir("VMS_OPENVIIC_ROOT", "dev.json", "images")
    ms_root = _find_dir("VMS_MSVD_ROOT", "rows.json", "videos")

    ov_dev = json.loads((ov_root / "dev.json").read_text(encoding="utf-8"))
    ov_ids = sorted(ov_dev.keys())
    validate_unique_ids(ov_ids, "ov_dev_ids")
    ov_caps = []
    for iid in ov_ids:
        entry = ov_dev[iid]
        raw_list = entry["captions"] if isinstance(entry, dict) else entry
        seen = set()
        for idx, raw in enumerate(raw_list):
            for line in raw.splitlines():
                txt = " ".join(line.strip().split())
                if txt and txt.lower() not in seen:
                    seen.add(txt.lower())
                    ov_caps.append((f"{iid}::c{idx}::{len(seen)}", iid, txt))
    ov_qids = [c[0] for c in ov_caps]
    ov_texts = [c[2] for c in ov_caps]
    ov_qrels = {c[0]: {c[1]} for c in ov_caps}

    ms_rows = json.loads((ms_root / "rows.json").read_text(encoding="utf-8"))
    ms_ids = [r["video"] for r in ms_rows]
    validate_unique_ids(ms_ids, "ms_dev_ids")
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
    ms_qids = [q[0] for q in ms_queries]
    ms_texts = [q[2] for q in ms_queries]
    ms_qrels = {q[0]: {q[1]} for q in ms_queries}

    rows = []
    best_sims: dict[str, dict[str, np.ndarray]] = {"openviic_dev": {}, "msvd_vi_dev": {}}
    models = ("google/siglip2-so400m-patch14-384", "google/siglip-so400m-patch14-384")

    for model_id in models:
        cfg = RetrievalConfig(model_id=model_id, model_revision="main", processor_revision="main")
        enc = SiglipRetrievalEncoder(cfg, device="cuda")
        enc.load()
        ov_img = enc.encode_images([ov_root / "images" / iid for iid in ov_ids])
        ms_f = enc.encode_videos([ms_root / cid for cid in ms_ids], num_frames=4)
        ms_clip = np.stack([aggregate_frame_embeddings(ms_f[i], method="mean") for i in range(len(ms_ids))])

        for pad, lower, label in ((True, False, "pad_dynamic_orig"), ("max_length", False, "pad_max64_orig"), ("max_length", True, "pad_max64_lower")):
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

    for ds, qids, dids, qrels in (("openviic_dev", ov_qids, ov_ids, ov_qrels), ("msvd_vi_dev", ms_qids, ms_ids, ms_qrels)):
        sa, sb = best_sims[ds][models[0]], best_sims[ds][models[1]]
        for w in (0.5, 0.7):
            m, _ = evaluate_rankings(w * sa + (1.0 - w) * sb, qids, dids, qrels)
            rows.append({"dataset": ds, "variant": f"cos_fusion_w{int(w*10)}", "model_id": "siglip2+siglip", **m})
        m_rrf, _ = evaluate_rankings(_rrf_fuse(sa, sb), qids, dids, qrels)
        rows.append({"dataset": ds, "variant": "rrf_k60", "model_id": "siglip2+siglip", **m_rrf})

    csv_path = out / "ablation_results.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    _write_json(
        out / "manifest.json",
        {"schema_version": 1, "kind": "g3_nb05_ablation", "stage": stage, "run_id": run_id,
         "core_sha256": os.environ.get("VMS_CORE_SHA256"), "source_sha256": source_sha,
         "files": {"ablation_results.csv": _sha256_file(csv_path)}},
    )
    (out / "SUCCESS").write_text(run_id + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
