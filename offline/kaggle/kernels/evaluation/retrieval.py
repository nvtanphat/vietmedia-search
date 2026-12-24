"""Unified Kaggle Retrieval evaluator (frozen test + OpenViIC zero-shot transfer).

Modes via env VMS_EVAL_MODE:
  - frozen (default): ENFORCES locked release_lock.json over UIT-OpenViIC + MSVD-Vi frozen tests.
  - openviic_transfer: compares pretrained R0 vs locked MSVD-Vi LoRA adapter on UIT-OpenViIC dev.
"""

from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from offline.evaluation import (
    assert_eval_isolation,
    evaluate_image_retrieval,
    evaluate_video_retrieval,
    load_msvd_queries,
    load_openviic_split,
    sha256_file,
    write_eval_manifest,
    write_json,
)
from src.vietmedia.config import LoRAAdapterSpec, ReleaseLock, RetrievalConfig
from src.vietmedia.retrieval import SiglipRetrievalEncoder

MODEL_ID = "google/siglip2-so400m-patch14-384"
MODEL_REV = "e8e487298228002f3d8a82e0cd5c8ea9c567f57f"


def _install_deps() -> None:
    pkgs = ["transformers>=4.49.0", "peft>=0.14.0", "accelerate", "sentencepiece", "pillow", "opencv-python-headless"]
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs], check=True)
    subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"], check=False)


def _find_openviic_dev_root() -> Path:
    explicit = os.environ.get("VMS_OPENVIIC_DEV_ROOT", "").strip()
    if explicit and (Path(explicit) / "dev.json").is_file():
        return Path(explicit)
    for p in sorted(Path("/kaggle/input").rglob("dev.json")):
        if (p.parent / "images").is_dir():
            return p.parent
    raise FileNotFoundError("Could not locate UIT-OpenViIC dev.json + images/ under /kaggle/input")


def _build_frozen_retrieval_rows(
    lock: ReleaseLock, enc: SiglipRetrievalEncoder, ov_res: dict[str, Any], ms_res: dict[str, Any]
) -> list[dict[str, Any]]:
    sha, mid = enc.loaded_adapter_sha256 or "", lock.retrieval.model_id
    return [
        {
            "dataset": "openviic_frozen_test",
            "task": "text_to_image",
            "model_id": mid,
            "adapter_sha256": sha,
            **ov_res["text_to_image"],
        },
        {
            "dataset": "openviic_frozen_test",
            "task": "image_to_text",
            "model_id": mid,
            "adapter_sha256": sha,
            **ov_res["image_to_text"],
        },
        {
            "dataset": "msvd_vi_frozen_test",
            "task": "text_to_video",
            "model_id": mid,
            "adapter_sha256": sha,
            **ms_res["text_to_video"],
        },
    ]


def _write_frozen_retrieval_outputs(
    out: Path,
    run_id: str,
    stage: str,
    source_sha: str,
    lock: ReleaseLock,
    enc: SiglipRetrievalEncoder,
    ov_res: dict[str, Any],
    ms_res: dict[str, Any],
) -> None:
    rows = _build_frozen_retrieval_rows(lock, enc, ov_res, ms_res)
    csv_path = out / "frozen_retrieval_results.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    extra = {
        "release_id": lock.release_id,
        "config_hash": lock.config_hash(),
        "loaded_adapter_sha256": enc.loaded_adapter_sha256,
        "core_sha256": os.environ.get("VMS_CORE_SHA256"),
    }
    write_eval_manifest(
        out,
        kind="g4_frozen_retrieval",
        stage=stage,
        run_id=run_id,
        source_sha256=source_sha,
        file_paths=[csv_path],
        extra_meta=extra,
    )


def _run_frozen(out: Path, run_id: str, stage: str, source_sha: str) -> None:
    lock_path = Path(os.environ["VMS_RELEASE_LOCK_PATH"])
    lock = ReleaseLock.from_file(lock_path)
    lock.validate(require_locked=True, verify_adapter_files=True, base_dir=lock_path.parent)
    ov_root, ms_root = Path(os.environ["VMS_OPENVIIC_TEST_ROOT"]), Path(os.environ["VMS_MSVD_TEST_ROOT"])
    _install_deps()
    enc = SiglipRetrievalEncoder(lock.retrieval, device="cuda")
    enc.load(base_dir=lock_path.parent)
    ov_ids, ov_paths, ov_qids, ov_qtexts, ov_t2i_q, ov_i2t_q = load_openviic_split(
        ov_root / "test.json", ov_root / "images"
    )
    ov_res = evaluate_image_retrieval(enc, ov_ids, ov_paths, ov_qids, ov_qtexts, ov_t2i_q, i2t_qrels=ov_i2t_q)
    ms_ids, ms_qids, ms_qtexts, ms_qrels = load_msvd_queries(
        json.loads((ms_root / "test_rows.json").read_text(encoding="utf-8")), max_captions_per_clip=5
    )
    ms_paths = [ms_root / cid if (ms_root / cid).is_file() else ms_root / "videos" / cid for cid in ms_ids]
    ms_res = evaluate_video_retrieval(
        enc,
        ms_ids,
        ms_paths,
        ms_qids,
        ms_qtexts,
        ms_qrels,
        num_frames=lock.retrieval.num_video_frames,
        pooling=lock.retrieval.video_pooling,
    )
    _write_frozen_retrieval_outputs(out, run_id, stage, source_sha, lock, enc, ov_res, ms_res)


def _resolve_transfer_adapter() -> tuple[Path, str]:
    adapter_env = os.environ.get("VMS_EVAL_ADAPTER", "").strip()
    if adapter_env:
        adapter_path = Path(adapter_env)
    else:
        cands = [
            p for p in sorted(Path("/kaggle/input").rglob("adapter_model.safetensors")) if "best_lora_adapter" in str(p)
        ]
        if not cands:
            raise FileNotFoundError("Could not locate best_lora_adapter/adapter_model.safetensors under /kaggle/input")
        adapter_path = cands[0]
    return adapter_path, sha256_file(adapter_path)


def _eval_transfer_split(
    adapter: LoRAAdapterSpec | None,
    ov_ids: list[str],
    ov_paths: list[Path],
    ov_qids: list[str],
    ov_qtexts: list[str],
    ov_t2i_q: dict[str, set[str]],
) -> dict[str, Any]:
    enc = SiglipRetrievalEncoder(
        RetrievalConfig(
            model_id=MODEL_ID,
            model_revision=MODEL_REV,
            processor_revision=MODEL_REV,
            precision="float32",
            adapter=adapter,
        ),
        device="cuda",
    )
    enc.load()
    res = evaluate_image_retrieval(enc, ov_ids, ov_paths, ov_qids, ov_qtexts, ov_t2i_q)["text_to_image"]
    enc.unload()
    return res


def _run_openviic_transfer(out: Path, run_id: str, stage: str, source_sha: str) -> None:
    t0 = time.perf_counter()
    adapter_path, adapter_sha = _resolve_transfer_adapter()
    _install_deps()
    ov_root = _find_openviic_dev_root()
    ov_ids, ov_paths, ov_qids, ov_qtexts, ov_t2i_q, _ = load_openviic_split(
        ov_root / "dev.json", ov_root / "images", require_existing_images=True
    )
    r0 = _eval_transfer_split(None, ov_ids, ov_paths, ov_qids, ov_qtexts, ov_t2i_q)
    spec = LoRAAdapterSpec(path=str(adapter_path), sha256=adapter_sha, base_model_id=MODEL_ID)
    r2 = _eval_transfer_split(spec, ov_ids, ov_paths, ov_qids, ov_qtexts, ov_t2i_q)
    rp = out / "transfer_report.json"
    write_json(
        rp,
        {
            "schema_version": 2,
            "kind": "openviic_transfer_eval",
            "stage": stage,
            "run_id": run_id,
            "model_id": MODEL_ID,
            "model_revision": MODEL_REV,
            "adapter_sha256": adapter_sha,
            "docs": len(ov_ids),
            "queries": len(ov_qids),
            "r0_openviic": r0,
            "r2_msvd_transfer_openviic": r2,
            "delta_r1": round(float(r2["Recall@1"]) - float(r0["Recall@1"]), 6),
            "delta_mrr": round(float(r2["MRR"]) - float(r0["MRR"]), 6),
            "elapsed_s": round(time.perf_counter() - t0, 2),
        },
    )
    write_eval_manifest(
        out, kind="openviic_transfer_eval", stage=stage, run_id=run_id, source_sha256=source_sha, file_paths=[rp]
    )


def main() -> None:
    run_id = os.environ["VMS_RUN_ID"]
    stage = os.environ.get("VMS_STAGE", "frozen-retrieval-eval")
    source_sha = os.environ["VMS_SOURCE_SHA256"]
    out = Path(os.environ["VMS_OUTPUT_DIR"])
    out.mkdir(parents=True, exist_ok=True)
    mode = os.environ.get("VMS_EVAL_MODE", "frozen").strip().lower()
    if mode not in ("frozen", "openviic_transfer"):
        raise ValueError(f"Unsupported VMS_EVAL_MODE={mode!r}; expected 'frozen' or 'openviic_transfer'")
    assert_eval_isolation(mode=mode, stage=stage, expected_frozen_stage="frozen-retrieval-eval")
    if mode == "frozen":
        _run_frozen(out, run_id, stage, source_sha)
    else:
        _run_openviic_transfer(out, run_id, stage, source_sha)


if __name__ == "__main__":
    main()
