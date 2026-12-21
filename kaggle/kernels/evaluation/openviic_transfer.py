"""Cross-dataset transfer evaluation: MSVD-Vi R2_dual_lora adapter vs R0 on UIT-OpenViIC dev.

Measures whether fine-tuning SigLIP-2 on MSVD-Vi improves, preserves, or regresses
Vietnamese image retrieval on the locked UIT-OpenViIC dev gallery (zero extra downloads).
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

from src.vietmedia.eval import compute_similarity_matrix, evaluate_rankings
from src.vietmedia.retrieval import normalize_query_vi, unwrap_feature_tensor, validate_unique_ids

MODEL_ID = "google/siglip2-so400m-patch14-384"
MODEL_REV = "e8e487298228002f3d8a82e0cd5c8ea9c567f57f"


def _sha256_file(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _install_deps() -> None:
    pkgs = ["transformers>=4.49.0", "peft>=0.14.0", "huggingface_hub>=0.27.0", "sentencepiece", "pillow"]
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs], check=True)
    subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"], check=False)


def _find_openviic_root() -> Path:
    for p in sorted(Path("/kaggle/input").rglob("dev.json")):
        if (p.parent / "images").is_dir():
            return p.parent
    raise FileNotFoundError("Could not locate UIT-OpenViIC dev.json + images/ under /kaggle/input")


def _find_adapter_dir() -> Path:
    for p in sorted(Path("/kaggle/input").rglob("adapter_model.safetensors")):
        if "best_lora_adapter" in str(p):
            return p.parent
    raise FileNotFoundError("Could not locate best_lora_adapter/adapter_model.safetensors under /kaggle/input")


def _eval_openviic(
    model: Any,
    processor: Any,
    device: str,
    images: list[Any],
    doc_ids: list[str],
    qids: list[str],
    texts: list[str],
    qrels: dict[str, set[str]],
) -> tuple[dict[str, Any], np.ndarray]:
    import torch

    model.eval()
    normed = [normalize_query_vi(t, lowercase=True) for t in texts]
    t_chunks = []
    for i in range(0, len(normed), 64):
        inp = processor(text=normed[i : i + 64], padding="max_length", max_length=64, truncation=True, return_tensors="pt").to(device)
        with torch.inference_mode():
            feat = unwrap_feature_tensor(model.get_text_features(**inp)).float()
            t_chunks.append(torch.nn.functional.normalize(feat, p=2, dim=-1).cpu().numpy())
    txt_emb = np.concatenate(t_chunks, axis=0)

    v_chunks = []
    for i in range(0, len(images), 32):
        inp = processor(images=images[i : i + 32], return_tensors="pt").to(device)
        with torch.inference_mode():
            feat = unwrap_feature_tensor(model.get_image_features(**inp)).float()
            v_chunks.append(torch.nn.functional.normalize(feat, p=2, dim=-1).cpu().numpy())
    img_emb = np.concatenate(v_chunks, axis=0)

    sim = compute_similarity_matrix(txt_emb, img_emb)
    metrics, _ = evaluate_rankings(sim, qids, doc_ids, qrels)
    return metrics, sim


def main() -> None:
    t0 = time.perf_counter()
    run_id = os.environ["VMS_RUN_ID"]
    stage = os.environ.get("VMS_STAGE", "openviic-transfer-eval")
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
    ov_root = _find_openviic_root()
    adapter_dir = _find_adapter_dir()
    print(f"[transfer] ov_root={ov_root} adapter_dir={adapter_dir}", flush=True)

    ov_dev = json.loads((ov_root / "dev.json").read_text(encoding="utf-8"))
    doc_ids: list[str] = []
    images: list[Any] = []
    qids: list[str] = []
    texts: list[str] = []
    qrels: dict[str, set[str]] = {}
    for iid in sorted(ov_dev.keys()):
        img_path = ov_root / "images" / iid
        if not img_path.is_file():
            continue
        entry = ov_dev[iid]
        raw_list = entry["captions"] if isinstance(entry, dict) else entry
        doc_ids.append(iid)
        images.append(Image.open(img_path).convert("RGB"))
        seen: set[str] = set()
        for idx, raw in enumerate(raw_list):
            for line in str(raw).splitlines():
                txt = " ".join(line.strip().split())
                if txt and txt.lower() not in seen:
                    seen.add(txt.lower())
                    qid = f"{iid}::c{idx}::{len(seen)}"
                    qids.append(qid)
                    texts.append(txt)
                    qrels[qid] = {iid}

    if not doc_ids or not qids:
        raise RuntimeError(f"Empty OpenViIC dev split loaded: docs={len(doc_ids)} queries={len(qids)}")
    validate_unique_ids(doc_ids, "ov_dev_ids")
    print(f"[transfer] loaded openviic dev docs={len(doc_ids)} queries={len(qids)}", flush=True)

    processor = AutoProcessor.from_pretrained(MODEL_ID, revision=MODEL_REV)
    base = AutoModel.from_pretrained(MODEL_ID, revision=MODEL_REV, dtype=torch.float32).to(device)
    model = PeftModel.from_pretrained(base, str(adapter_dir))

    with model.disable_adapter():
        r0_metrics, _ = _eval_openviic(model, processor, device, images, doc_ids, qids, texts, qrels)
    print(f"[transfer] R0_OPENVIIC={r0_metrics}", flush=True)

    r2_metrics, _ = _eval_openviic(model, processor, device, images, doc_ids, qids, texts, qrels)
    print(f"[transfer] R2_MSVD_TRANSFER_OPENVIIC={r2_metrics}", flush=True)

    report = {
        "schema_version": 2,
        "kind": "openviic_transfer_eval",
        "stage": stage,
        "run_id": run_id,
        "model_id": MODEL_ID,
        "model_revision": MODEL_REV,
        "adapter_sha256": _sha256_file(adapter_dir / "adapter_model.safetensors"),
        "docs": len(doc_ids),
        "queries": len(qids),
        "r0_openviic": r0_metrics,
        "r2_msvd_transfer_openviic": r2_metrics,
        "delta_r1": round(float(r2_metrics["Recall@1"]) - float(r0_metrics["Recall@1"]), 6),
        "delta_mrr": round(float(r2_metrics["MRR"]) - float(r0_metrics["MRR"]), 6),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    rp = out / "transfer_report.json"
    _write_json(rp, report)
    _write_json(
        out / "manifest.json",
        {
            "schema_version": 2,
            "kind": "openviic_transfer_eval",
            "stage": stage,
            "run_id": run_id,
            "source_sha256": source_sha,
            "files": {"transfer_report.json": _sha256_file(rp)},
        },
    )
    (out / "SUCCESS").write_text(f"{run_id}\n", encoding="utf-8")
    print(f"[transfer] COMPLETE delta_r1={report['delta_r1']} delta_mrr={report['delta_mrr']}", flush=True)


if __name__ == "__main__":
    main()
