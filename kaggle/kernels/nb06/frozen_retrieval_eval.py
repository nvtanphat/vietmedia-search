"""NB06 — G4 Frozen Test Retrieval Evaluation on Kaggle NVIDIA T4.

LOCKED G3 WINNER (no tuning against test):
- Model: google/siglip2-so400m-patch14-384 (FP16)
- Text preprocessing: padding='max_length', max_length=64, lowercase=True
- Video: 4 uniform frames, mean pooling
Datasets:
- UIT-OpenViIC official frozen test split
- MSVD-Vi deterministic source_url-grouped frozen test split (disjoint from dev)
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

MODEL_ID = "google/siglip2-so400m-patch14-384"
BATCH_SIZE = 32
MAX_LENGTH = 64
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

    rec = {k: 0.0 for k in ks}
    mrr_s = 0.0
    ap_s = 0.0
    ndcg_s = 0.0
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
        ndcg_s += dcg / idcg if idcg > 0 else 0.0
        ap_s += ap / len(rel)
        mrr_s += 1.0 / first if first is not None else 0.0
        for k in ks:
            rec[k] += sum(1 for di in order[:k] if dids[di] in rel) / len(rel)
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
    }


def _find_file(filename: str, sibling_dir: str) -> Path:
    base = Path("/kaggle/input")
    if base.is_dir():
        for cand in base.rglob(filename):
            if (cand.parent / sibling_dir).is_dir():
                return cand.parent
    raise FileNotFoundError(f"Could not find {filename} with {sibling_dir}/ under /kaggle/input")


def _sample_frames(video_path: Path, num_frames: int = 4):
    import cv2
    from PIL import Image, ImageFile
    ImageFile.LOAD_TRUNCATED_IMAGES = True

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
    stage = os.environ.get("VMS_STAGE", "nb06")
    source_sha = os.environ["VMS_SOURCE_SHA256"]
    out = Path(os.environ["VMS_OUTPUT_DIR"])
    out.mkdir(parents=True, exist_ok=True)

    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers>=4.49.0", "accelerate", "sentencepiece", "pillow", "opencv-python-headless"], check=True)
    import numpy as np
    import torch
    import transformers
    from PIL import Image, ImageFile
    ImageFile.LOAD_TRUNCATED_IMAGES = True
    from transformers import AutoModel, AutoProcessor

    if not torch.cuda.is_available():
        raise RuntimeError("NB06 requires CUDA GPU")

    ov_root = _find_file("test.json", "images")
    ms_root = _find_file("test_rows.json", "videos")

    t_l0 = time.perf_counter()
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    model = AutoModel.from_pretrained(MODEL_ID, torch_dtype=torch.float16).to("cuda")
    model.eval()
    load_s = time.perf_counter() - t_l0

    def encode_texts(texts: list[str]):
        proc = [t.lower() for t in texts]
        chunks = []
        for i in range(0, len(proc), BATCH_SIZE * 2):
            with torch.inference_mode():
                inp = processor(
                    text=proc[i : i + BATCH_SIZE * 2],
                    padding="max_length",
                    max_length=MAX_LENGTH,
                    truncation=True,
                    return_tensors="pt",
                ).to("cuda")
                feat = _to_tensor(model.get_text_features(**inp)).float()
                feat = feat / feat.norm(dim=-1, keepdim=True)
                chunks.append(feat.cpu().numpy())
        return np.concatenate(chunks, axis=0).astype(np.float32)

    # 1. UIT-OpenViIC official frozen test
    ov_test = json.loads((ov_root / "test.json").read_text(encoding="utf-8"))
    ov_img_ids = sorted(ov_test.keys())
    ov_img_paths = [ov_root / "images" / iid for iid in ov_img_ids]
    ov_caps = []
    for iid in ov_img_ids:
        entry = ov_test[iid]
        raw_list = entry["captions"] if isinstance(entry, dict) else entry
        seen = set()
        for idx, raw in enumerate(raw_list):
            for line in raw.splitlines():
                txt = " ".join(line.strip().split())
                if not txt or txt.lower() in seen:
                    continue
                seen.add(txt.lower())
                ov_caps.append((f"{iid}::c{idx}::{len(seen)}", iid, txt))

    t0 = time.perf_counter()
    ov_embs = []
    for i in range(0, len(ov_img_paths), BATCH_SIZE):
        imgs = [Image.open(p).convert("RGB") for p in ov_img_paths[i : i + BATCH_SIZE]]
        with torch.inference_mode():
            inp = processor(images=imgs, return_tensors="pt").to("cuda")
            feat = _to_tensor(model.get_image_features(**inp)).float()
            feat = feat / feat.norm(dim=-1, keepdim=True)
            ov_embs.append(feat.cpu().numpy())
    ov_img_mat = np.concatenate(ov_embs, axis=0).astype(np.float32)
    ov_txt_mat = encode_texts([c[2] for c in ov_caps])
    ov_qids = [c[0] for c in ov_caps]
    ov_t2i_qrels = {c[0]: {c[1]} for c in ov_caps}
    ov_i2t_qrels: dict[str, set[str]] = {}
    for qid, iid, _ in ov_caps:
        ov_i2t_qrels.setdefault(iid, set()).add(qid)
    ov_sim = ov_txt_mat @ ov_img_mat.T
    ov_t2i = _evaluate(ov_sim, ov_qids, ov_img_ids, ov_t2i_qrels)
    ov_i2t = _evaluate(ov_sim.T, ov_img_ids, ov_qids, ov_i2t_qrels)
    ov_time_s = round(time.perf_counter() - t0, 2)

    # 2. MSVD-Vi frozen test
    ms_rows = json.loads((ms_root / "test_rows.json").read_text(encoding="utf-8"))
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

    t1 = time.perf_counter()
    ms_frames = [_sample_frames(ms_root / cid, 4) for cid in ms_clip_ids]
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
    ms_txt_mat = encode_texts([q[2] for q in ms_queries])
    ms_sim = ms_txt_mat @ ms_mat.T
    ms_t2v = _evaluate(ms_sim, [q[0] for q in ms_queries], ms_clip_ids, {q[0]: {q[1]} for q in ms_queries})
    ms_time_s = round(time.perf_counter() - t1, 2)

    rows = [
        {"dataset": "openviic_frozen_test", "task": "text_to_image", "model_id": MODEL_ID, **ov_t2i},
        {"dataset": "openviic_frozen_test", "task": "image_to_text", "model_id": MODEL_ID, **ov_i2t},
        {"dataset": "msvd_vi_frozen_test", "task": "text_to_video_4f_mean", "model_id": MODEL_ID, **ms_t2v},
    ]
    with (out / "frozen_retrieval_results.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    md = [
        "# NB06 — G4 Frozen Test Retrieval Evaluation",
        "",
        f"- Locked Model: `{MODEL_ID}` (`padding='max_length'`, `max_length=64`, `lowercase=True`)",
        f"- GPU: `{torch.cuda.get_device_name(0)}` | Torch: `{torch.__version__}` | Transformers: `{transformers.__version__}`",
        f"- Load: `{load_s:.2f}s` | OpenViIC time: `{ov_time_s}s` | MSVD-Vi time: `{ms_time_s}s` | Peak VRAM: `{round(torch.cuda.max_memory_allocated()/1024/1024,1)} MB`",
        "",
        "| Dataset | Task | Queries | Docs | R@1 | R@5 | R@10 | MRR | mAP | nDCG@10 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        md.append(
            f"| {r['dataset']} | {r['task']} | {r['num_queries']} | {r['num_docs']} | {r['Recall@1']:.4f} | {r['Recall@5']:.4f} | {r['Recall@10']:.4f} | {r['MRR']:.4f} | {r['mAP']:.4f} | {r['nDCG@10']:.4f} |"
        )
    (out / "frozen_retrieval_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    artifacts = ["frozen_retrieval_results.csv", "frozen_retrieval_report.md"]
    hashes = {rel: _sha256_file(out / rel) for rel in artifacts}
    manifest = {
        "schema_version": 1,
        "kind": "g4_nb06_frozen_retrieval",
        "stage": stage,
        "run_id": run_id,
        "source_sha256": source_sha,
        "locked_config": {"model_id": MODEL_ID, "padding": "max_length", "max_length": MAX_LENGTH, "lowercase": True},
        "files": hashes,
    }
    _write_json(out / "manifest.json", manifest)
    (out / "SUCCESS").write_text(run_id + "\n", encoding="utf-8")
    print(f"NB06 frozen test finished: {len(rows)} rows")


if __name__ == "__main__":
    main()
