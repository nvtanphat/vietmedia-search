"""NB03 — MSVD-Vi Video Clip Retrieval Baseline on Kaggle NVIDIA T4.

Evaluates approved G1 SigLIP models with deterministic uniform frame sampling
(4 frames & 8 frames) and reuses frame embeddings across mean/max/top_m pooling.
Deterministic source_url-grouped dev split (seed=42, 15% of unique source URLs).
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import platform
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

MODELS = (
    "google/siglip2-so400m-patch14-384",
    "google/siglip-so400m-patch14-384",
)
SEED = 42
BATCH_SIZE = 32


def _sha256_file(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _to_tensor(out: Any) -> Any:
    if hasattr(out, "pooler_output") and out.pooler_output is not None:
        return out.pooler_output
    if hasattr(out, "last_hidden_state") and out.last_hidden_state is not None:
        return out.last_hidden_state[:, 0]
    return out


def _sample_frames(video_path: Path, num_frames: int):
    import cv2
    from PIL import Image

    cap = cv2.VideoCapture(str(video_path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        frames = []
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            frames.append(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
        cap.release()
        if not frames:
            raise RuntimeError(f"Could not decode frames from {video_path}")
        idxs = [min(len(frames) - 1, int(i * len(frames) / num_frames)) for i in range(num_frames)]
        return [frames[i] for i in idxs]

    idxs = [min(total - 1, int((i + 0.5) * total / num_frames)) for i in range(num_frames)]
    out = []
    for idx in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, bgr = cap.read()
        if ok:
            out.append(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
    cap.release()
    if not out:
        raise RuntimeError(f"No readable frames in {video_path}")
    while len(out) < num_frames:
        out.append(out[-1])
    return out[:num_frames]


def _aggregate(frames_np, method: str, top_m: int = 2):
    import numpy as np

    if method == "mean":
        v = frames_np.mean(axis=0)
    elif method == "max":
        v = frames_np.max(axis=0)
    elif method == "top_m":
        centroid = frames_np.mean(axis=0)
        centroid = centroid / max(float(np.linalg.norm(centroid)), 1e-8)
        scores = frames_np @ centroid
        idx = np.argsort(-scores)[: max(1, min(top_m, len(frames_np)))]
        v = frames_np[idx].mean(axis=0)
    else:
        raise ValueError(method)
    return v / max(float(np.linalg.norm(v)), 1e-8)


def _evaluate(sim, qids: list[str], dids: list[str], qrels: dict[str, set[str]], ks=(1, 5, 10)):
    import numpy as np

    rec = {k: 0.0 for k in ks}
    mrr_s = 0.0
    ap_s = 0.0
    ndcg_s = 0.0
    failures = []
    for qi, qid in enumerate(qids):
        rel = qrels[qid]
        order = np.argsort(-sim[qi], kind="mergesort")
        first = None
        hits = 0
        ap = 0.0
        dcg = 0.0
        for r, di in enumerate(order, start=1):
            if dids[di] in rel:
                hits += 1
                if first is None:
                    first = r
                ap += hits / r
                if r <= 10:
                    dcg += 1.0 / math.log2(r + 1)
        idcg = sum(1.0 / math.log2(r + 1) for r in range(1, min(len(rel), 10) + 1))
        ndcg10 = dcg / idcg if idcg > 0 else 0.0
        ap /= len(rel)
        rr = 1.0 / first if first is not None else 0.0
        for k in ks:
            rec[k] += sum(1 for di in order[:k] if dids[di] in rel) / len(rel)
        mrr_s += rr
        ap_s += ap
        ndcg_s += ndcg10
        if first is None or first > 10:
            failures.append({"query_id": qid, "first_relevant_rank": first, "top1_doc": dids[order[0]]})
    n = len(qids)
    return {
        "num_queries": n,
        "num_docs": len(dids),
        "Recall@1": round(rec[1] / n, 6),
        "Recall@5": round(rec[5] / n, 6),
        "Recall@10": round(rec[10] / n, 6),
        "MRR": round(mrr_s / n, 6),
        "mAP": round(ap_s / n, 6),
        "nDCG@10": round(ndcg_s / n, 6),
    }, failures[:30]


def _find_dataset_root() -> Path:
    base = Path("/kaggle/input")
    if base.is_dir():
        for cand in base.rglob("rows.json"):
            if (cand.parent / "videos").is_dir():
                return cand.parent
    local = Path("data/raw/msvd_vi")
    if (local / "rows.json").is_file():
        return local
    raise FileNotFoundError("Could not locate MSVD-Vi rows.json + videos/")


def main() -> None:
    run_id = os.environ["VMS_RUN_ID"]
    stage = os.environ.get("VMS_STAGE", "nb03")
    source_sha = os.environ["VMS_SOURCE_SHA256"]
    out = Path(os.environ["VMS_OUTPUT_DIR"])
    out.mkdir(parents=True, exist_ok=True)

    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers>=4.49.0", "accelerate", "sentencepiece", "pillow", "opencv-python-headless"], check=True)
    import numpy as np
    import torch
    import transformers
    from transformers import AutoModel, AutoProcessor

    if not torch.cuda.is_available():
        raise RuntimeError("NB03 requires CUDA GPU (NVIDIA T4)")

    data_root = _find_dataset_root()
    rows_all = json.loads((data_root / "rows.json").read_text(encoding="utf-8"))
    if len(rows_all) <= 300:
        dev_rows = rows_all
    else:
        urls = sorted({r.get("url") or r["video"] for r in rows_all})
        rng = random.Random(SEED)
        rng.shuffle(urls)
        dev_url_set = set(urls[: max(1, int(len(urls) * 0.15))])
        dev_rows = [r for r in rows_all if (r.get("url") or r["video"]) in dev_url_set]

    clip_ids = [r["video"] for r in dev_rows]
    # Build deterministic query list (up to 5 unique captions per clip for balanced dev baseline)
    queries: list[tuple[str, str, str]] = []
    for r in dev_rows:
        seen = set()
        for raw in r.get("captions", []):
            for line in raw.splitlines():
                txt = " ".join(line.strip().split())
                if not txt or txt.lower() in seen:
                    continue
                seen.add(txt.lower())
                queries.append((f"{r['video']}::q{len(seen)}", r["video"], txt))
                if len(seen) >= 5:
                    break
            if len(seen) >= 5:
                break

    # Extract 8 frames once per clip (reuse subset of 4 for 4-frame config!)
    t_ext0 = time.perf_counter()
    frames_8: list[list[Any]] = []
    for cid in clip_ids:
        frames_8.append(_sample_frames(data_root / cid, 8))
    extract_s = time.perf_counter() - t_ext0

    results_rows = []
    profiles = []
    failures: dict[str, Any] = {}
    qids = [q[0] for q in queries]
    q_texts = [q[2] for q in queries]
    qrels = {q[0]: {q[1]} for q in queries}

    for model_id in MODELS:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        t_l0 = time.perf_counter()
        processor = AutoProcessor.from_pretrained(model_id)
        model = AutoModel.from_pretrained(model_id, torch_dtype=torch.float16).to("cuda")
        model.eval()
        load_s = time.perf_counter() - t_l0

        # Encode all 8 frames per clip once
        t_enc0 = time.perf_counter()
        flat_imgs = [im for fl in frames_8 for im in fl]
        embs = []
        for i in range(0, len(flat_imgs), BATCH_SIZE):
            with torch.inference_mode():
                inp = processor(images=flat_imgs[i : i + BATCH_SIZE], return_tensors="pt").to("cuda")
                feat = _to_tensor(model.get_image_features(**inp)).float()
                feat = feat / feat.norm(dim=-1, keepdim=True)
                embs.append(feat.cpu().numpy())
        all_f8 = np.concatenate(embs, axis=0).reshape(len(clip_ids), 8, -1).astype(np.float32)
        vid_enc_s = time.perf_counter() - t_enc0

        t_txt0 = time.perf_counter()
        q_embs = []
        for i in range(0, len(q_texts), BATCH_SIZE * 2):
            with torch.inference_mode():
                inp = processor(text=q_texts[i : i + BATCH_SIZE * 2], padding=True, truncation=True, return_tensors="pt").to("cuda")
                feat = _to_tensor(model.get_text_features(**inp)).float()
                feat = feat / feat.norm(dim=-1, keepdim=True)
                q_embs.append(feat.cpu().numpy())
        txt_mat = np.concatenate(q_embs, axis=0).astype(np.float32)
        txt_enc_s = time.perf_counter() - t_txt0

        peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
        profiles.append(
            {
                "model_id": model_id,
                "load_time_s": round(load_s, 2),
                "frame_extract_s": round(extract_s, 2),
                "frame_encode_s": round(vid_enc_s, 2),
                "text_encode_s": round(txt_enc_s, 2),
                "peak_vram_mb": peak_vram_mb,
                "embedding_dim": int(all_f8.shape[-1]),
            }
        )

        for nf, idxs in ((4, [0, 2, 4, 6]), (8, list(range(8)))):
            sub_frames = all_f8[:, idxs, :]
            for agg in ("mean", "max", "top_m"):
                clip_mat = np.stack([_aggregate(sub_frames[i], agg, top_m=2) for i in range(len(clip_ids))], axis=0)
                t_s0 = time.perf_counter()
                sim = txt_mat @ clip_mat.T
                search_ms = (time.perf_counter() - t_s0) * 1000.0
                metrics, fails = _evaluate(sim, qids, clip_ids, qrels)
                key = f"{model_id}|{nf}f|{agg}"
                results_rows.append(
                    {
                        "dataset": "msvd_vi_dev",
                        "model_id": model_id,
                        "num_frames": nf,
                        "aggregation": agg,
                        "search_ms": round(search_ms, 2),
                        **metrics,
                    }
                )
                failures[key] = fails[:10]

    csv_path = out / "baseline_results.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results_rows[0].keys()))
        writer.writeheader()
        writer.writerows(results_rows)

    _write_json(out / "model_profiles.json", {"models": profiles})
    _write_json(out / "failure_analysis.json", failures)
    _write_json(out / "embedding_manifest.json", {"schema_version": 1, "dataset": "msvd_vi_dev", "num_clips": len(clip_ids), "num_queries": len(queries)})
    repro = {
        "schema_version": 1,
        "stage": stage,
        "run_id": run_id,
        "seed": SEED,
        "split": "source_url_grouped_dev_15pct",
        "python": platform.python_version(),
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "gpu_name": torch.cuda.get_device_name(0),
        "data_root": str(data_root),
    }
    _write_json(out / "reproducibility_manifest.json", repro)

    md = [
        "# NB03 — MSVD-Vi Dev Video Retrieval Baseline",
        "",
        f"- GPU: `{repro['gpu_name']}` | Dev clips: `{len(clip_ids)}` | Queries: `{len(queries)}`",
        "",
        "| Model | Frames | Agg | R@1 | R@5 | R@10 | MRR | mAP | nDCG@10 |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results_rows:
        md.append(
            f"| {r['model_id']} | {r['num_frames']} | {r['aggregation']} | {r['Recall@1']:.4f} | {r['Recall@5']:.4f} | {r['Recall@10']:.4f} | {r['MRR']:.4f} | {r['mAP']:.4f} | {r['nDCG@10']:.4f} |"
        )
    (out / "benchmark_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    artifacts = [
        "baseline_results.csv",
        "model_profiles.json",
        "failure_analysis.json",
        "embedding_manifest.json",
        "reproducibility_manifest.json",
        "benchmark_report.md",
    ]
    hashes = {rel: _sha256_file(out / rel) for rel in artifacts}
    (out / "SHA256SUMS").write_text("\n".join(f"{h}  {k}" for k, h in sorted(hashes.items())) + "\n", encoding="utf-8")
    hashes["SHA256SUMS"] = _sha256_file(out / "SHA256SUMS")

    manifest = {
        "schema_version": 1,
        "kind": "g2_nb03_video_baseline",
        "stage": stage,
        "run_id": run_id,
        "source_sha256": source_sha,
        "files": hashes,
    }
    _write_json(out / "manifest.json", manifest)
    (out / "SUCCESS").write_text(run_id + "\n", encoding="utf-8")
    print(f"NB03 finished: {len(results_rows)} eval rows")


if __name__ == "__main__":
    main()
