"""NB02 — UIT-OpenViIC Image Retrieval Baseline on Kaggle NVIDIA T4.

Dev split ONLY (never touches frozen test).
Evaluates both G1-approved SigLIP models:
- google/siglip2-so400m-patch14-384
- google/siglip-so400m-patch14-384
Tasks: Text->Image and Image->Text (grouped captions per image).
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

MODELS = (
    "google/siglip2-so400m-patch14-384",
    "google/siglip-so400m-patch14-384",
)
BATCH_SIZE = 32
SEED = 42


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


def _evaluate(sim, qids: list[str], dids: list[str], qrels: dict[str, set[str]], ks=(1, 5, 10)):
    import numpy as np

    recall_sums = {k: 0.0 for k in ks}
    mrr_sum = 0.0
    ap_sum = 0.0
    ndcg_sum = 0.0
    failures = []
    for qi, qid in enumerate(qids):
        rel = qrels[qid]
        scores = sim[qi]
        order = np.argsort(-scores, kind="mergesort")
        first_rank = None
        hits = 0
        ap = 0.0
        dcg = 0.0
        for r, di in enumerate(order, start=1):
            if dids[di] in rel:
                hits += 1
                if first_rank is None:
                    first_rank = r
                ap += hits / r
                if r <= 10:
                    dcg += 1.0 / math.log2(r + 1)
        idcg = sum(1.0 / math.log2(r + 1) for r in range(1, min(len(rel), 10) + 1))
        ndcg10 = dcg / idcg if idcg > 0 else 0.0
        ap /= len(rel)
        rr = 1.0 / first_rank if first_rank is not None else 0.0
        for k in ks:
            hits_k = sum(1 for di in order[:k] if dids[di] in rel)
            recall_sums[k] += hits_k / len(rel)
        mrr_sum += rr
        ap_sum += ap
        ndcg_sum += ndcg10
        if first_rank is None or first_rank > 10:
            failures.append(
                {
                    "query_id": qid,
                    "first_relevant_rank": first_rank,
                    "top1_doc": dids[order[0]],
                    "top1_score": round(float(scores[order[0]]), 5),
                    "relevant_docs": sorted(rel),
                }
            )
    n = len(qids)
    metrics = {
        "num_queries": n,
        "num_docs": len(dids),
        "Recall@1": round(recall_sums[1] / n, 6),
        "Recall@5": round(recall_sums[5] / n, 6),
        "Recall@10": round(recall_sums[10] / n, 6),
        "MRR": round(mrr_sum / n, 6),
        "mAP": round(ap_sum / n, 6),
        "nDCG@10": round(ndcg_sum / n, 6),
    }
    return metrics, failures[:50]


def _find_dataset_root() -> Path:
    base = Path("/kaggle/input")
    if base.is_dir():
        for cand in base.rglob("dev.json"):
            if (cand.parent / "images").is_dir():
                return cand.parent
    local = Path("data/raw/openviic")
    if (local / "dev.json").is_file():
        return local
    raise FileNotFoundError("Could not locate OpenViIC dev.json + images/")


def _run_model(model_id: str, image_ids: list[str], img_paths: list[Path], captions: list[tuple[str, str, str]]):
    import numpy as np
    import torch
    from PIL import Image
    from transformers import AutoModel, AutoProcessor

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    device = "cuda"

    t_load0 = time.perf_counter()
    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModel.from_pretrained(model_id, torch_dtype=torch.float16).to(device)
    model.eval()
    load_s = time.perf_counter() - t_load0

    # Image encoding
    t_img0 = time.perf_counter()
    img_embs = []
    for i in range(0, len(img_paths), BATCH_SIZE):
        batch_imgs = [Image.open(p).convert("RGB") for p in img_paths[i : i + BATCH_SIZE]]
        with torch.inference_mode():
            inp = processor(images=batch_imgs, return_tensors="pt").to(device)
            feat = _to_tensor(model.get_image_features(**inp)).float()
            feat = feat / feat.norm(dim=-1, keepdim=True)
            img_embs.append(feat.cpu().numpy())
    img_mat = np.concatenate(img_embs, axis=0).astype(np.float32)
    img_encode_s = time.perf_counter() - t_img0

    # Text encoding
    qids = [c[0] for c in captions]
    q_texts = [c[2] for c in captions]
    t_txt0 = time.perf_counter()
    txt_embs = []
    for i in range(0, len(q_texts), BATCH_SIZE * 2):
        batch_txt = q_texts[i : i + BATCH_SIZE * 2]
        with torch.inference_mode():
            inp = processor(text=batch_txt, padding=True, truncation=True, return_tensors="pt").to(device)
            feat = _to_tensor(model.get_text_features(**inp)).float()
            feat = feat / feat.norm(dim=-1, keepdim=True)
            txt_embs.append(feat.cpu().numpy())
    txt_mat = np.concatenate(txt_embs, axis=0).astype(np.float32)
    txt_encode_s = time.perf_counter() - t_txt0

    # Exact cosine similarity search
    t_s0 = time.perf_counter()
    sim_t2i = txt_mat @ img_mat.T
    search_t2i_ms = (time.perf_counter() - t_s0) * 1000.0

    t2i_qrels = {c[0]: {c[1]} for c in captions}
    t2i_metrics, t2i_failures = _evaluate(sim_t2i, qids, image_ids, t2i_qrels)

    i2t_qrels: dict[str, set[str]] = {}
    for qid, img_id, _ in captions:
        i2t_qrels.setdefault(img_id, set()).add(qid)
    t_s1 = time.perf_counter()
    sim_i2t = sim_t2i.T
    search_i2t_ms = (time.perf_counter() - t_s1) * 1000.0
    i2t_metrics, i2t_failures = _evaluate(sim_i2t, image_ids, qids, i2t_qrels)

    peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
    dim = int(img_mat.shape[-1])
    profile = {
        "model_id": model_id,
        "batch_size": BATCH_SIZE,
        "load_time_s": round(load_s, 2),
        "embedding_dim": dim,
        "image_encode_s": round(img_encode_s, 2),
        "image_throughput_ips": round(len(img_paths) / max(img_encode_s, 1e-6), 2),
        "text_encode_s": round(txt_encode_s, 2),
        "text_throughput_qps": round(len(q_texts) / max(txt_encode_s, 1e-6), 2),
        "search_t2i_ms": round(search_t2i_ms, 2),
        "search_i2t_ms": round(search_i2t_ms, 2),
        "peak_vram_mb": peak_vram_mb,
        "index_bytes_fp32": int(img_mat.nbytes),
    }
    return t2i_metrics, i2t_metrics, profile, t2i_failures, i2t_failures


def main() -> None:
    run_id = os.environ["VMS_RUN_ID"]
    stage = os.environ.get("VMS_STAGE", "nb02")
    source_sha = os.environ["VMS_SOURCE_SHA256"]
    out = Path(os.environ["VMS_OUTPUT_DIR"])
    out.mkdir(parents=True, exist_ok=True)

    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers>=4.49.0", "accelerate", "sentencepiece", "pillow"], check=True)
    import torch
    import transformers

    if not torch.cuda.is_available():
        raise RuntimeError("NB02 requires CUDA GPU (NVIDIA T4)")

    data_root = _find_dataset_root()
    dev = json.loads((data_root / "dev.json").read_text(encoding="utf-8"))
    image_ids = sorted(dev.keys())
    img_paths = [data_root / "images" / img_id for img_id in image_ids]
    captions: list[tuple[str, str, str]] = []
    for img_id in image_ids:
        entry = dev[img_id]
        raw_caps = entry["captions"] if isinstance(entry, dict) else entry
        seen = set()
        for idx, raw in enumerate(raw_caps):
            for line in raw.splitlines():
                txt = " ".join(line.strip().split())
                if not txt or txt.lower() in seen:
                    continue
                seen.add(txt.lower())
                captions.append((f"{img_id}::c{idx}::{len(seen)}", img_id, txt))

    rows = []
    profiles = []
    failures: dict[str, Any] = {}
    for model_id in MODELS:
        t2i, i2t, prof, f_t2i, f_i2t = _run_model(model_id, image_ids, img_paths, captions)
        rows.append({"dataset": "openviic_dev", "task": "text_to_image", "model_id": model_id, **t2i})
        rows.append({"dataset": "openviic_dev", "task": "image_to_text", "model_id": model_id, **i2t})
        profiles.append(prof)
        failures[model_id] = {"text_to_image_sample": f_t2i[:20], "image_to_text_sample": f_i2t[:20]}

    csv_path = out / "baseline_results.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    _write_json(out / "model_profiles.json", {"models": profiles})
    _write_json(out / "failure_analysis.json", failures)
    _write_json(
        out / "embedding_manifest.json",
        {"schema_version": 1, "dataset": "openviic_dev", "num_images": len(image_ids), "num_queries": len(captions), "models": [m for m in MODELS]},
    )
    repro = {
        "schema_version": 1,
        "stage": stage,
        "run_id": run_id,
        "seed": SEED,
        "split": "dev_only",
        "python": platform.python_version(),
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "gpu_name": torch.cuda.get_device_name(0),
        "data_root": str(data_root),
    }
    _write_json(out / "reproducibility_manifest.json", repro)

    md = [
        "# NB02 — UIT-OpenViIC Dev Image Retrieval Baseline",
        "",
        f"- GPU: `{repro['gpu_name']}` | Torch: `{repro['torch_version']}` | Transformers: `{repro['transformers_version']}`",
        f"- Dev images: `{len(image_ids)}` | Queries: `{len(captions)}`",
        "",
        "| Model | Task | R@1 | R@5 | R@10 | MRR | mAP | nDCG@10 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        md.append(
            f"| {r['model_id']} | {r['task']} | {r['Recall@1']:.4f} | {r['Recall@5']:.4f} | {r['Recall@10']:.4f} | {r['MRR']:.4f} | {r['mAP']:.4f} | {r['nDCG@10']:.4f} |"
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
        "kind": "g2_nb02_image_baseline",
        "stage": stage,
        "run_id": run_id,
        "source_sha256": source_sha,
        "files": hashes,
    }
    _write_json(out / "manifest.json", manifest)
    (out / "SUCCESS").write_text(run_id + "\n", encoding="utf-8")
    print(f"NB02 finished: {len(rows)} eval rows")


if __name__ == "__main__":
    main()
