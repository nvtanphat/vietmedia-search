"""One-shot G4 frozen retrieval test evaluation (UIT-OpenViIC test + MSVD-Vi test).

Evaluates pretrained R0 and the single locked SigLIP-2 LoRA adapter on the frozen test
splits of UIT-OpenViIC (T2I + I2T, matching ViCLIP-OT Table 1) and MSVD-Vi (T2V, 4f mean).
Strictly zero hyperparameter tuning or model selection on test data.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from src.vietmedia.eval import aggregate_frame_embeddings, compute_similarity_matrix, evaluate_rankings
from src.vietmedia.retrieval import normalize_query_vi, sample_uniform_frames, unwrap_feature_tensor, validate_unique_ids

MODEL_ID = "google/siglip2-so400m-patch14-384"
MODEL_REV = "e8e487298228002f3d8a82e0cd5c8ea9c567f57f"


def _sha256_file(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _install_deps() -> None:
    pkgs = ["transformers>=4.49.0", "peft>=0.14.0", "huggingface_hub>=0.27.0", "sentencepiece", "pillow", "opencv-python-headless"]
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs], check=True)
    subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"], check=False)


def _find_dir(marker: str, subdir: str) -> Path:
    for p in sorted(Path("/kaggle/input").rglob(marker)):
        if (p.parent / subdir).is_dir():
            return p.parent
    raise FileNotFoundError(f"Could not locate {marker} + {subdir}/ under /kaggle/input")


def _find_adapter_dir() -> Path:
    for p in sorted(Path("/kaggle/input").rglob("adapter_model.safetensors")):
        if "best_lora_adapter" in str(p):
            return p.parent
    raise FileNotFoundError("Could not locate best_lora_adapter/adapter_model.safetensors under /kaggle/input")


def _encode_texts(model: Any, processor: Any, device: str, texts: list[str]) -> np.ndarray:
    import torch

    normed = [normalize_query_vi(t, lowercase=True) for t in texts]
    chunks = []
    for i in range(0, len(normed), 64):
        inp = processor(text=normed[i : i + 64], padding="max_length", max_length=64, truncation=True, return_tensors="pt").to(device)
        with torch.inference_mode():
            feat = unwrap_feature_tensor(model.get_text_features(**inp)).float()
            chunks.append(torch.nn.functional.normalize(feat, p=2, dim=-1).cpu().numpy())
    return np.concatenate(chunks, axis=0)


def _encode_images(model: Any, processor: Any, device: str, images: list[Any]) -> np.ndarray:
    import torch

    chunks = []
    for i in range(0, len(images), 32):
        inp = processor(images=images[i : i + 32], return_tensors="pt").to(device)
        with torch.inference_mode():
            feat = unwrap_feature_tensor(model.get_image_features(**inp)).float()
            chunks.append(torch.nn.functional.normalize(feat, p=2, dim=-1).cpu().numpy())
    return np.concatenate(chunks, axis=0)


def _eval_openviic_i2t(sim_t2i: np.ndarray, qrels_t2i: dict[str, set[str]], qids: list[str], doc_ids: list[str]) -> dict[str, float]:
    """Compute Image-to-Text Recall@K / MRR where any caption of the image is relevant."""
    doc_to_qidxs: dict[str, list[int]] = {d: [] for d in doc_ids}
    for qi, qid in enumerate(qids):
        for d in qrels_t2i[qid]:
            if d in doc_to_qidxs:
                doc_to_qidxs[d].append(qi)
    sim_i2t = sim_t2i.T  # (docs, queries)
    r1 = r5 = r10 = mrr = 0.0
    n = max(len(doc_ids), 1)
    for di, d in enumerate(doc_ids):
        pos = set(doc_to_qidxs[d])
        order = np.argsort(-sim_i2t[di])
        top10 = order[:10]
        if order[0] in pos:
            r1 += 1.0
        if any(idx in pos for idx in order[:5]):
            r5 += 1.0
        if any(idx in pos for idx in top10):
            r10 += 1.0
        for rank_idx, idx in enumerate(order, start=1):
            if idx in pos:
                mrr += 1.0 / rank_idx
                break
    return {
        "Recall@1": round(r1 / n, 6),
        "Recall@5": round(r5 / n, 6),
        "Recall@10": round(r10 / n, 6),
        "MRR": round(mrr / n, 6),
    }


def _eval_both(
    model: Any,
    processor: Any,
    device: str,
    ov_images: list[Any],
    ov_ids: list[str],
    ov_qids: list[str],
    ov_texts: list[str],
    ov_qrels: dict[str, set[str]],
    ms_frames: list[Any],
    ms_ids: list[str],
    ms_qids: list[str],
    ms_texts: list[str],
    ms_qrels: dict[str, set[str]],
) -> dict[str, Any]:
    model.eval()
    ov_t = _encode_texts(model, processor, device, ov_texts)
    ov_v = _encode_images(model, processor, device, ov_images)
    ov_sim = compute_similarity_matrix(ov_t, ov_v)
    ov_t2i, _ = evaluate_rankings(ov_sim, ov_qids, ov_ids, ov_qrels)
    ov_i2t = _eval_openviic_i2t(ov_sim, ov_qrels, ov_qids, ov_ids)

    ms_t = _encode_texts(model, processor, device, ms_texts)
    ms_f = _encode_images(model, processor, device, ms_frames).reshape(len(ms_ids), 4, -1)
    ms_v = np.stack([aggregate_frame_embeddings(ms_f[i], method="mean") for i in range(len(ms_ids))])
    ms_sim = compute_similarity_matrix(ms_t, ms_v)
    ms_t2v, _ = evaluate_rankings(ms_sim, ms_qids, ms_ids, ms_qrels)
    return {"openviic_t2i": ov_t2i, "openviic_i2t": ov_i2t, "msvd_vi_t2v": ms_t2v}


def main() -> None:
    t0 = time.perf_counter()
    run_id = os.environ["VMS_RUN_ID"]
    stage = os.environ.get("VMS_STAGE", "nb06")
    source_sha = os.environ["VMS_SOURCE_SHA256"]
    out = Path(os.environ["VMS_OUTPUT_DIR"])
    out.mkdir(parents=True, exist_ok=True)

    _install_deps()
    import torch
    from peft import PeftModel
    from PIL import Image, ImageFile
    from transformers import AutoModel, AutoProcessor

    ImageFile.LOAD_TRUNCATED_IMAGES = True
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ov_root = _find_dir("test.json", "images")
    ms_root = _find_dir("test_rows.json", "videos")
    adapter_dir = _find_adapter_dir()
    print(f"[G4-ret] ov_root={ov_root} ms_root={ms_root} adapter_dir={adapter_dir}", flush=True)

    ov_raw = json.loads((ov_root / "test.json").read_text(encoding="utf-8"))
    ov_ids: list[str] = []
    ov_images: list[Any] = []
    ov_qids: list[str] = []
    ov_texts: list[str] = []
    ov_qrels: dict[str, set[str]] = {}
    for iid in sorted(ov_raw.keys()):
        p = ov_root / "images" / iid
        if not p.is_file():
            continue
        entry = ov_raw[iid]
        raw_list = entry["captions"] if isinstance(entry, dict) else entry
        ov_ids.append(iid)
        ov_images.append(Image.open(p).convert("RGB"))
        seen: set[str] = set()
        for idx, raw in enumerate(raw_list):
            for line in str(raw).splitlines():
                txt = " ".join(line.strip().split())
                if txt and txt.lower() not in seen:
                    seen.add(txt.lower())
                    qid = f"{iid}::c{idx}::{len(seen)}"
                    ov_qids.append(qid)
                    ov_texts.append(txt)
                    ov_qrels[qid] = {iid}
    validate_unique_ids(ov_ids, "ov_test_ids")

    ms_rows = json.loads((ms_root / "test_rows.json").read_text(encoding="utf-8"))
    ms_ids = [r["video"] for r in ms_rows]
    validate_unique_ids(ms_ids, "ms_test_ids")
    ms_qids: list[str] = []
    ms_texts: list[str] = []
    ms_qrels: dict[str, set[str]] = {}
    for r in ms_rows:
        seen = set()
        for raw in r.get("captions", []):
            for line in str(raw).splitlines():
                txt = " ".join(line.strip().split())
                if txt and txt.lower() not in seen:
                    seen.add(txt.lower())
                    qid = f"{r['video']}::q{len(seen)}"
                    ms_qids.append(qid)
                    ms_texts.append(txt)
                    ms_qrels[qid] = {r["video"]}
                    if len(seen) >= 5:
                        break
            if len(seen) >= 5:
                break
    ms_frames = [
        im
        for r in ms_rows
        for im in sample_uniform_frames(
            ms_root / r["video"] if (ms_root / r["video"]).is_file() else ms_root / "videos" / r["video"],
            num_frames=4,
        )
    ]
    print(f"[G4-ret] ov_test={len(ov_ids)}/{len(ov_qids)} ms_test={len(ms_ids)}/{len(ms_qids)}", flush=True)

    processor = AutoProcessor.from_pretrained(MODEL_ID, revision=MODEL_REV)
    base = AutoModel.from_pretrained(MODEL_ID, revision=MODEL_REV, dtype=torch.float32).to(device)
    model = PeftModel.from_pretrained(base, str(adapter_dir))

    with model.disable_adapter():
        r0_res = _eval_both(model, processor, device, ov_images, ov_ids, ov_qids, ov_texts, ov_qrels, ms_frames, ms_ids, ms_qids, ms_texts, ms_qrels)
    print(f"[G4-ret] R0_TEST={r0_res}", flush=True)

    ft_res = _eval_both(model, processor, device, ov_images, ov_ids, ov_qids, ov_texts, ov_qrels, ms_frames, ms_ids, ms_qids, ms_texts, ms_qrels)
    print(f"[G4-ret] FT_TEST={ft_res}", flush=True)

    report = {
        "schema_version": 2,
        "kind": "g4_frozen_retrieval_test",
        "stage": stage,
        "run_id": run_id,
        "model_id": MODEL_ID,
        "model_revision": MODEL_REV,
        "adapter_sha256": _sha256_file(adapter_dir / "adapter_model.safetensors"),
        "openviic_test_docs": len(ov_ids),
        "openviic_test_queries": len(ov_qids),
        "msvd_vi_test_clips": len(ms_ids),
        "msvd_vi_test_queries": len(ms_qids),
        "r0_pretrained": r0_res,
        "r2_locked_ft": ft_res,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    rp = out / "g4_retrieval_test_report.json"
    _write_json(rp, report)
    _write_json(
        out / "manifest.json",
        {
            "schema_version": 2,
            "kind": "g4_frozen_retrieval_test",
            "stage": stage,
            "run_id": run_id,
            "source_sha256": source_sha,
            "files": {"g4_retrieval_test_report.json": _sha256_file(rp)},
        },
    )
    (out / "SUCCESS").write_text(f"{run_id}\n", encoding="utf-8")


if __name__ == "__main__":
    main()
