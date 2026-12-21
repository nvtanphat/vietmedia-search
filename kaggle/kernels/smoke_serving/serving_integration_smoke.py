"""G5 serving integration smoke on Kaggle T4 verifying locked SigLIP-2 + Qwen3-VL-8B end-to-end.

Uses the exact canonical loaders from src.vietmedia (SiglipRetrievalEncoder + Qwen3VLAdapter)
and executes:
1. Retrieval encoding (texts + images) + query embedding L2 norm + cache verification.
2. Corpus retrieval (chunked_exact_topk) -> QA-C0 grounded response (Option C) -> schema check.
3. Supplied-image QA-S on a real frozen_qa.json item -> ANLS + latency + VRAM.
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

from src.vietmedia.configuration import LoRAAdapterSpec, QAConfig, RetrievalConfig
from src.vietmedia.eval.qa_metrics import compute_anls, compute_paper_anls
from src.vietmedia.qa import Qwen3VLAdapter, run_qa_c0, run_qa_s
from src.vietmedia.retrieval import SiglipRetrievalEncoder, validate_and_normalize_embeddings
from src.vietmedia.training import collect_per_device_vram

RET_MODEL_ID = "google/siglip2-so400m-patch14-384"
RET_REV = "e8e487298228002f3d8a82e0cd5c8ea9c567f57f"
QA_MODEL_ID = "Qwen/Qwen3-VL-8B-Instruct"


def _sha256_file(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _find_file_containing(name: str, substring: str) -> Path:
    for p in sorted(Path("/kaggle/input").rglob(name)):
        if substring in str(p):
            return p
    raise FileNotFoundError(f"Could not find {name} matching {substring!r} under /kaggle/input")


def main() -> None:
    t0 = time.perf_counter()
    run_id = os.environ["VMS_RUN_ID"]
    stage = os.environ.get("VMS_STAGE", "serving-smoke")
    source_sha = os.environ["VMS_SOURCE_SHA256"]
    out = Path(os.environ["VMS_OUTPUT_DIR"])
    out.mkdir(parents=True, exist_ok=True)
    ret_sha = os.environ["VMS_RET_ADAPTER_SHA256"].strip()
    qa_sha = os.environ["VMS_QA_ADAPTER_SHA256"].strip()

    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "transformers>=4.57.0", "bitsandbytes>=0.45.0", "accelerate>=1.0.0", "peft>=0.14.0", "sentencepiece", "pillow", "qwen-vl-utils"],
        check=True,
    )
    subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"], check=False)
    import torch
    from PIL import Image

    ret_adapter = _find_file_containing("adapter_model.safetensors", "adapters/retrieval")
    qa_adapter = _find_file_containing("adapter_model.safetensors", "adapters/qa")
    frozen_qa = _find_file_containing("frozen_qa.json", "vms-viinfographic-test")
    items = json.loads(frozen_qa.read_text(encoding="utf-8"))
    rows = items["items"] if isinstance(items, dict) and "items" in items else list(items)
    sample = next(r for r in rows if len(r.get("image_paths") or [r.get("image_path")]) == 1)
    corpus_rows = [r for r in rows if len(r.get("image_paths") or [r.get("image_path")]) == 1][:4]
    corpus_ids = [str(r.get("question_id", i)) for i, r in enumerate(corpus_rows)]
    corpus_paths = [frozen_qa.parent / str((r.get("image_paths") or [r.get("image_path")])[0]) for r in corpus_rows]

    # 1. Locked SigLIP-2 Dual LoRA retrieval smoke
    ret_cfg = RetrievalConfig(
        model_id=RET_MODEL_ID,
        model_revision=RET_REV,
        processor_revision=RET_REV,
        precision="float16",
        adapter=LoRAAdapterSpec(path=str(ret_adapter), sha256=ret_sha, base_model_id=RET_MODEL_ID),
    )
    enc = SiglipRetrievalEncoder(ret_cfg, device="cuda")
    enc.load()
    loaded_ret_sha = enc.loaded_adapter_sha256
    img_embs = validate_and_normalize_embeddings(enc.encode_images(corpus_paths), expected_dim=1152)
    q_text = str(sample["question"])
    q_emb = validate_and_normalize_embeddings(enc.encode_texts([q_text]), expected_dim=1152)[0]
    enc.unload()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 2. Locked Qwen3-VL-8B FullCorpus_final QA-S + QA-C0 smoke
    qa_cfg = QAConfig(
        mode="qlora",
        adapter=LoRAAdapterSpec(path=str(qa_adapter), sha256=qa_sha, base_model_id=QA_MODEL_ID),
    )
    reader = Qwen3VLAdapter(qa_cfg)
    reader.load()
    path_map = dict(zip(corpus_ids, corpus_paths))

    resp_s = run_qa_s(
        reader,
        question_vi=q_text,
        images=[Image.open(corpus_paths[0]).convert("RGB")],
        image_ids=[corpus_ids[0]],
        annotated_relevant_sources={corpus_ids[0]},
    )
    resp_c0, ret_ids, ret_scores = run_qa_c0(
        reader,
        question_vi=q_text,
        query_embedding=q_emb,
        corpus_embeddings=img_embs,
        corpus_ids=corpus_ids,
        image_loader=lambda doc_id: Image.open(path_map[doc_id]).convert("RGB"),
        top_k=2,
        annotated_relevant_sources={corpus_ids[0]},
    )
    gt = str(sample["answer"]).strip()
    report: dict[str, Any] = {
        "schema_version": 2,
        "kind": "g5_serving_integration_smoke",
        "stage": stage,
        "run_id": run_id,
        "retrieval_adapter_sha256": loaded_ret_sha,
        "qa_adapter_sha256": reader.loaded_adapter_sha256,
        "corpus_size": len(corpus_ids),
        "qa_s": {
            "status": resp_s.status,
            "anls": compute_anls(resp_s.answer_vi, gt),
            "paper_anls": compute_paper_anls(resp_s.answer_vi, gt),
            "schema_valid": resp_s.validation_error is None,
            "latency_ms": round(resp_s.latency_ms, 1),
        },
        "qa_c0": {
            "status": resp_c0.status,
            "retrieved_ids": ret_ids,
            "retrieved_scores": ret_scores,
            "top1_hit": ret_ids[0] == corpus_ids[0] if ret_ids else False,
            "anls": compute_anls(resp_c0.answer_vi, gt),
            "schema_valid": resp_c0.validation_error is None,
            "latency_ms": round(resp_c0.latency_ms, 1),
        },
        "per_device_vram": collect_per_device_vram(torch),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)
    rp = out / "g5_serving_smoke_report.json"
    rp.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (out / "manifest.json").write_text(
        json.dumps(
            {
                "schema_version": 2,
                "kind": "g5_serving_integration_smoke",
                "stage": stage,
                "run_id": run_id,
                "source_sha256": source_sha,
                "files": {"g5_serving_smoke_report.json": _sha256_file(rp)},
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (out / "SUCCESS").write_text(run_id + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
