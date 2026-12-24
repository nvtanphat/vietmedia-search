"""Unified Kaggle QA evaluator (locked frozen test + val_300/dev_60 checkpoint evaluation).

Always loads Qwen3-VL-8B-Instruct + LoRA strictly through Qwen3VLAdapter (SHA-256 +
adapter_config.json verification, zero silent fallback) and scores via offline.evaluation.qa_eval.

Modes via env VMS_EVAL_MODE:
  - frozen (default): evaluates locked release_lock.json adapter on frozen_qa.json.
  - dev_val300_dev60: evaluates VMS_EVAL_ADAPTER on val_300 + dev_60 from canonical manifest.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from offline.evaluation import (
    assert_eval_isolation,
    evaluate_qa_with_adapter,
    normalize_qa_items,
    sha256_file,
    write_eval_manifest,
    write_json,
    write_jsonl,
)
from offline.training import (
    build_canonical_unseen_manifest,
    collect_per_device_vram,
    download_viinfographic_annotations,
    load_jsonl,
)
from src.vietmedia.config import LoRAAdapterSpec, QAConfig, ReleaseLock
from src.vietmedia.qa import Qwen3VLAdapter


def _install_deps() -> None:
    pkgs = [
        "transformers>=4.57.0",
        "bitsandbytes>=0.45.0",
        "accelerate>=1.0.0",
        "peft>=0.14.0",
        "huggingface_hub>=0.27.0",
        "pillow",
        "qwen-vl-utils",
    ]
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs], check=True)


def _find_file(name: str, require_images_dir: bool = False) -> Path:
    for cand in sorted(Path("/kaggle/input").rglob(name)):
        if require_images_dir and not (cand.parent / "images").is_dir():
            continue
        return cand
    raise FileNotFoundError(f"Could not locate {name} under /kaggle/input")


def _resolve_qa_config(mode: str) -> tuple[QAConfig, str, str, Path | None]:
    if mode == "frozen":
        lock_path = Path(os.environ["VMS_RELEASE_LOCK_PATH"].strip())
        lock = ReleaseLock.from_file(lock_path)
        lock.validate(require_locked=True, verify_adapter_files=True, base_dir=lock_path.parent)
        return lock.qa, lock.release_id, lock.config_hash(), lock_path.parent
    adapter_path = Path(os.environ["VMS_EVAL_ADAPTER"].strip())
    expected_sha = os.environ.get("VMS_EVAL_ADAPTER_SHA256", "").strip() or sha256_file(adapter_path)
    qa_cfg = QAConfig(
        mode="qlora",
        adapter=LoRAAdapterSpec(path=str(adapter_path), sha256=expected_sha, base_model_id="Qwen/Qwen3-VL-8B-Instruct"),
    )
    qa_cfg.validate(verify_adapter_files=True)
    return qa_cfg, os.environ.get("VMS_RELEASE_ID", "eval"), hashlib.sha256(expected_sha.encode()).hexdigest(), None


def _build_frozen_qa_report(
    adapter: Qwen3VLAdapter,
    qa_cfg: Any,
    meta: tuple[str, str, str, str],
    summary: dict[str, Any],
    t0: float,
    torch_mod: Any,
) -> dict[str, Any]:
    release_id, config_hash, run_id, stage = meta
    return {
        "schema_version": 2,
        "kind": "g4_frozen_qa",
        "stage": stage,
        "run_id": run_id,
        "release_id": release_id,
        "config_hash": config_hash,
        "model_id": qa_cfg.model_id,
        "model_revision": qa_cfg.model_revision,
        "qa_mode": qa_cfg.mode,
        "response_strategy": qa_cfg.response_strategy,
        "dynamic_resolution": qa_cfg.dynamic_resolution,
        "total_pixel_budget": qa_cfg.total_pixel_budget,
        "loaded_adapter_sha256": adapter.loaded_adapter_sha256,
        "core_sha256": os.environ.get("VMS_CORE_SHA256"),
        **summary,
        "per_device_vram": collect_per_device_vram(torch_mod),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "python": platform.python_version(),
        "torch": torch_mod.__version__,
    }


def _write_frozen_qa_outputs(
    adapter: Qwen3VLAdapter,
    qa_cfg: Any,
    meta: tuple[str, str, Path, str, str, str],
    summary: dict[str, Any],
    preds: list[dict[str, Any]],
    t0: float,
    torch_mod: Any,
) -> None:
    release_id, config_hash, out, run_id, stage, source_sha = meta
    preds_path, rp = out / "frozen_qa_preds.jsonl", out / "frozen_qa_report.json"
    write_jsonl(preds_path, preds)
    write_json(
        rp, _build_frozen_qa_report(adapter, qa_cfg, (release_id, config_hash, run_id, stage), summary, t0, torch_mod)
    )
    write_eval_manifest(
        out,
        kind="g4_frozen_qa",
        stage=stage,
        run_id=run_id,
        source_sha256=source_sha,
        file_paths=[rp, preds_path],
        extra_meta={"release_id": release_id, "config_hash": config_hash},
    )


def _run_frozen_qa_eval(
    adapter: Qwen3VLAdapter,
    qa_cfg: Any,
    release_id: str,
    config_hash: str,
    out: Path,
    run_id: str,
    stage: str,
    source_sha: str,
    t0: float,
    torch_mod: Any,
) -> None:
    env_root = os.environ.get("VMS_VQA_TEST_ROOT", "").strip()
    frozen_path = (
        Path(env_root) / "frozen_qa.json" if env_root else _find_file("frozen_qa.json", require_images_dir=True)
    )
    items = normalize_qa_items(json.loads(frozen_path.read_text(encoding="utf-8")))
    summary, preds = evaluate_qa_with_adapter(adapter, items, frozen_path.parent)
    _write_frozen_qa_outputs(
        adapter, qa_cfg, (release_id, config_hash, out, run_id, stage, source_sha), summary, preds, t0, torch_mod
    )


def _run_dev_qa_eval(
    adapter: Qwen3VLAdapter, qa_cfg: Any, out: Path, run_id: str, stage: str, source_sha: str, t0: float, torch_mod: Any
) -> None:
    dev60_path, pilot_path = _find_file("dev_60.jsonl"), _find_file("train_pilot_1600.jsonl")
    hf_root = Path("/tmp/viinfographic_full")
    raw_dir = download_viinfographic_annotations(hf_root, include_images=True)
    manifest_dir = out / "_eval_manifest"
    _, built = build_canonical_unseen_manifest(raw_dir, dev60_path, pilot_path, manifest_dir)
    val_summary, val_preds = evaluate_qa_with_adapter(
        adapter, normalize_qa_items(load_jsonl(manifest_dir / "val_300.jsonl")), hf_root
    )
    dev_summary, dev_preds = evaluate_qa_with_adapter(
        adapter, normalize_qa_items(load_jsonl(manifest_dir / "dev_60.jsonl")), hf_root
    )
    val_p, dev_p = out / "val_300_preds.jsonl", out / "dev_60_preds.jsonl"
    write_jsonl(val_p, val_preds)
    write_jsonl(dev_p, dev_preds)
    rp = out / "eval_report.json"
    write_json(
        rp,
        {
            "schema_version": 2,
            "kind": "qa_eval",
            "stage": stage,
            "run_id": run_id,
            "model_id": qa_cfg.model_id,
            "model_revision": qa_cfg.model_revision,
            "loaded_adapter_sha256": adapter.loaded_adapter_sha256,
            "manifest_counts": built["counts"],
            "val_300": val_summary,
            "dev_60": dev_summary,
            "per_device_vram": collect_per_device_vram(torch_mod),
            "elapsed_s": round(time.perf_counter() - t0, 2),
            "python": platform.python_version(),
            "torch": torch_mod.__version__,
        },
    )
    write_eval_manifest(
        out, kind="qa_eval", stage=stage, run_id=run_id, source_sha256=source_sha, file_paths=[rp, val_p, dev_p]
    )


def main() -> None:
    t0 = time.perf_counter()
    run_id, stage, source_sha = (
        os.environ["VMS_RUN_ID"],
        os.environ.get("VMS_STAGE", "frozen-qa-eval"),
        os.environ["VMS_SOURCE_SHA256"],
    )
    out = Path(os.environ["VMS_OUTPUT_DIR"])
    out.mkdir(parents=True, exist_ok=True)
    mode = os.environ.get("VMS_EVAL_MODE", "frozen").strip().lower()
    if mode not in ("frozen", "dev_val300_dev60"):
        raise ValueError(f"Unsupported VMS_EVAL_MODE={mode!r}; expected 'frozen' or 'dev_val300_dev60'")
    assert_eval_isolation(mode=mode, stage=stage, expected_frozen_stage="frozen-qa-eval")
    qa_cfg, release_id, config_hash, base_dir = _resolve_qa_config(mode)
    _install_deps()
    import torch

    adapter = Qwen3VLAdapter(qa_cfg)
    adapter.load(base_dir=base_dir)
    if mode == "frozen":
        _run_frozen_qa_eval(adapter, qa_cfg, release_id, config_hash, out, run_id, stage, source_sha, t0, torch)
    else:
        _run_dev_qa_eval(adapter, qa_cfg, out, run_id, stage, source_sha, t0, torch)


if __name__ == "__main__":
    main()
