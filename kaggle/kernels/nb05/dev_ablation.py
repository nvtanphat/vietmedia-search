"""NB05 — G3 Retrieval Dev Ablations on Kaggle NVIDIA T4.

Tests evidence-backed hypotheses from G2 on dev splits ONLY (never touches test):
- H1: padding='max_length', max_length=64 vs padding=True (SigLIP/SigLIP-2 training contract)
- H2: Vietnamese text lowercasing (for uncased/lowercased text towers)
- H3: Weighted cosine fusion & Reciprocal Rank Fusion (RRF) of SigLIP-2 + SigLIP
Runs on MSVD-Vi dev (188 clips, 940 queries) AND UIT-OpenViIC dev (2,006 images, 9,976 queries).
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

    rec = {k: 0.0 for k in ks}
    mrr_s = 0.0
    ndcg_s = 0.0
    for qi, qid in enumerate(qids):
        rel = qrels[qid]
        order = np.argsort(-sim[qi], kind="mergesort")
        first = None
        dcg = 0.0
        for r, di in enumerate(order, start=1):
            if dids[di] in rel:
                if first is None:
                    first = r
                if r <= 10:
                    dcg += 1.0 / math.log2(r + 1)
        idcg = sum(1.0 / math.log2(r + 1) for r in range(1, min(len(rel), 10) + 1))
        ndcg_s += dcg / idcg if idcg > 0 else 0.0
        mrr_s += 1.0 / first if first is not None else 0.0
        for k in ks:
            rec[k] += sum(1 for di in order[:k] if dids[di] in rel) / len(rel)
    n = len(qids)
    return {
        "Recall@1": round(rec[1] / n, 6),
        "Recall@5": round(rec[5] / n, 6),
        "Recall@10": round(rec[10] / n, 6),
        "MRR": round(mrr_s / n, 6),
        "nDCG@10": round(ndcg_s / n, 6),
    }


def _rrf_fuse(sim_a, sim_b, k: int = 60):
    import numpy as np

    q, d = sim_a.shape
    fused = np.zeros((q, d), dtype=np.float32)
    for qi in range(q):
        oa = np.argsort(-sim_a[qi], kind="mergesort")
        ob = np.argsort(-sim_b[qi], kind="mergesort")
        for rank, di in enumerate(oa[:200], start=1):
            fused[qi, di] += 1.0 / (k + rank)
        for rank, di in enumerate(ob[:200], start=1):
            fused[qi, di] += 1.0 / (k + rank)
    return fused


def _encode_texts(model, processor, texts: list[str], padding: Any, lowercase: bool):
    import numpy as np
    import torch

    proc_texts = [t.lower() for t in texts] if lowercase else texts
    chunks = []
    kwargs: dict[str, Any] = {"padding": padding, "truncation": True, "return_tensors": "pt"}
    if padding == "max_length":
        kwargs["max_length"] = 64
    for i in range(0, len(proc_texts), BATCH_SIZE * 2):
        with torch.inference_mode():
            inp = processor(text=proc_texts[i : i + BATCH_SIZE * 2], **kwargs).to("cuda")
            feat = _to_tensor(model.get_text_features(**inp)).float()
            feat = feat / feat.norm(dim=-1, keepdim=True)
            chunks.append(feat.cpu().numpy())
    return np.concatenate(chunks, axis=0).astype(np.float32)


def _find_file(filename: str, sibling_dir: str) -> Path:
    base = Path("/kaggle/input")
    if base.is_dir():
        for cand in base.rglob(filename):
            if (cand.parent / sibling_dir).is_dir():
                return cand.parent
    raise FileNotFoundError(f"Could not find {filename} with {sibling_dir}/ under /kaggle/input")


def _sample_frames(video_path: Path, num_frames: int = 4):
    import cv2
    from PIL import Image

    cap = cv2.VideoCapture(str(video_path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    idxs = [min(max(total - 1, 0), int((i + 0.5) * max(total, 1) / num_frames)) for i in range(num_frames)]
    out = []
    for idx in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, bgr = cap.read()
        if ok:
            out.append(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
    cap.release()
    if not out:
        raise RuntimeError(f"Could not decode {video_path}")
    while len(out) < num_frames:
        out.append(out[-1])
    return out[:num_frames]


def main() -> None:
    run_id = os.environ["VMS_RUN_ID"]
    stage = os.environ.get("VMS_STAGE", "nb05")
    source_sha = os.environ["VMS_SOURCE_SHA256"]
    out = Path(os.environ["VMS_OUTPUT_DIR"])
    out.mkdir(parents=True, exist_ok=True)

    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers>=4.49.0", "accelerate", "sentencepiece", "pillow", "opencv-python-headless"], check=True)
    import numpy as np
    import torch
    import transformers
    from PIL import Image
    from transformers import AutoModel, AutoProcessor

    if not torch.cuda.is_available():
        raise RuntimeError("NB05 requires CUDA GPU")

    ov_root = _find_file("dev.json", "images")
    ms_root = _find_file("rows.json", "videos")

    # Load OpenViIC dev
    ov_dev = json.loads((ov_root / "dev.json").read_text(encoding="utf-8"))
    ov_img_ids = sorted(ov_dev.keys())
    ov_img_paths = [ov_root / "images" / iid for iid in ov_img_ids]
    ov_caps = []
    for iid in ov_img_ids:
        entry = ov_dev[iid]
        raw_list = entry["captions"] if isinstance(entry, dict) else entry
        seen = set()
        for idx, raw in enumerate(raw_list):
            for line in raw.splitlines():
                txt = " ".join(line.strip().split())
                if not txt or txt.lower() in seen:
                    continue
                seen.add(txt.lower())
                ov_caps.append((f"{iid}::c{idx}::{len(seen)}", iid, txt))
    ov_qids = [c[0] for c in ov_caps]
    ov_texts = [c[2] for c in ov_caps]
    ov_qrels = {c[0]: {c[1]} for c in ov_caps}

    # Load MSVD-Vi dev
    ms_rows = json.loads((ms_root / "rows.json").read_text(encoding="utf-8"))
    ms_clip_ids = [r["video"] for r in ms_rows]
    ms_queries = []
    for r in ms_rows:
        seen = set()
        for raw in r.get("captions", []):
            for line in raw.splitlines():
                txt = " ".join(line.strip().split())
                if not txt or txt.lower() in seen:
                    continue
                seen.add(txt.lower())
                ms_queries.append((f"{r['video']}::q{len(seen)}", r["video"], txt))
                if len(seen) >= 5:
                    break
            if len(seen) >= 5:
                break
    ms_qids = [q[0] for q in ms_queries]
    ms_texts = [q[2] for q in ms_queries]
    ms_qrels = {q[0]: {q[1]} for q in ms_queries}
    ms_frames = [_sample_frames(ms_root / cid, 4) for cid in ms_clip_ids]

    rows = []
    best_sims: dict[str, dict[str, Any]] = {"openviic_dev": {}, "msvd_vi_dev": {}}

    for model_id in MODELS:
        torch.cuda.empty_cache()
        processor = AutoProcessor.from_pretrained(model_id)
        model = AutoModel.from_pretrained(model_id, torch_dtype=torch.float16).to("cuda")
        model.eval()

        # Encode OpenViIC images once
        ov_embs = []
        for i in range(0, len(ov_img_paths), BATCH_SIZE):
            imgs = [Image.open(p).convert("RGB") for p in ov_img_paths[i : i + BATCH_SIZE]]
            with torch.inference_mode():
                inp = processor(images=imgs, return_tensors="pt").to("cuda")
                feat = _to_tensor(model.get_image_features(**inp)).float()
                feat = feat / feat.norm(dim=-1, keepdim=True)
                ov_embs.append(feat.cpu().numpy())
        ov_img_mat = np.concatenate(ov_embs, axis=0).astype(np.float32)

        # Encode MSVD-Vi 4 frames once (mean pooling)
        flat = [im for fl in ms_frames for im in fl]
        f_embs = []
        for i in range(0, len(flat), BATCH_SIZE):
            with torch.inference_mode():
                inp = processor(images=flat[i : i + BATCH_SIZE], return_tensors="pt").to("cuda")
                feat = _to_tensor(model.get_image_features(**inp)).float()
                feat = feat / feat.norm(dim=-1, keepdim=True)
                f_embs.append(feat.cpu().numpy())
        ms_mat = np.concatenate(f_embs, axis=0).reshape(len(ms_clip_ids), 4, -1).mean(axis=1)
        ms_mat = (ms_mat / np.maximum(np.linalg.norm(ms_mat, axis=-1, keepdims=True), 1e-8)).astype(np.float32)

        for pad, lower, label in (
            (True, False, "pad_dynamic_orig"),
            ("max_length", False, "pad_max64_orig"),
            ("max_length", True, "pad_max64_lower"),
        ):
            ov_t = _encode_texts(model, processor, ov_texts, padding=pad, lowercase=lower)
            ov_sim = ov_t @ ov_img_mat.T
            ov_m = _evaluate(ov_sim, ov_qids, ov_img_ids, ov_qrels)
            rows.append({"dataset": "openviic_dev", "variant": label, "model_id": model_id, **ov_m})
            if label == "pad_max64_lower":
                best_sims["openviic_dev"][model_id] = ov_sim

            ms_t = _encode_texts(model, processor, ms_texts, padding=pad, lowercase=lower)
            ms_sim = ms_t @ ms_mat.T
            ms_m = _evaluate(ms_sim, ms_qids, ms_clip_ids, ms_qrels)
            rows.append({"dataset": "msvd_vi_dev", "variant": label, "model_id": model_id, **ms_m})
            if label == "pad_max64_lower":
                best_sims["msvd_vi_dev"][model_id] = ms_sim

    # H3: Fusion of SigLIP-2 + SigLIP (pad_max64_lower)
    m_a, m_b = MODELS
    for ds_name, qids, dids, qrels in (
        ("openviic_dev", ov_qids, ov_img_ids, ov_qrels),
        ("msvd_vi_dev", ms_qids, ms_clip_ids, ms_qrels),
    ):
        sa, sb = best_sims[ds_name][m_a], best_sims[ds_name][m_b]
        for w in (0.5, 0.7):
            fus = w * sa + (1.0 - w) * sb
            rows.append({"dataset": ds_name, "variant": f"cos_fusion_w{int(w*10)}", "model_id": "siglip2+siglip", **_evaluate(fus, qids, dids, qrels)})
        rrf = _rrf_fuse(sa, sb)
        rows.append({"dataset": ds_name, "variant": "rrf_k60", "model_id": "siglip2+siglip", **_evaluate(rrf, qids, dids, qrels)})

    csv_path = out / "ablation_results.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    md = [
        "# NB05 — G3 Retrieval Dev Ablations",
        "",
        f"- GPU: `{torch.cuda.get_device_name(0)}` | Transformers: `{transformers.__version__}`",
        "",
        "| Dataset | Variant | Model | R@1 | R@5 | R@10 | MRR | nDCG@10 |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        md.append(
            f"| {r['dataset']} | {r['variant']} | {r['model_id']} | {r['Recall@1']:.4f} | {r['Recall@5']:.4f} | {r['Recall@10']:.4f} | {r['MRR']:.4f} | {r['nDCG@10']:.4f} |"
        )
    (out / "ablation_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    artifacts = ["ablation_results.csv", "ablation_report.md"]
    hashes = {rel: _sha256_file(out / rel) for rel in artifacts}
    manifest = {
        "schema_version": 1,
        "kind": "g3_nb05_ablation",
        "stage": stage,
        "run_id": run_id,
        "source_sha256": source_sha,
        "files": hashes,
    }
    _write_json(out / "manifest.json", manifest)
    (out / "SUCCESS").write_text(run_id + "\n", encoding="utf-8")
    print(f"NB05 finished: {len(rows)} ablation rows")


if __name__ == "__main__":
    main()
