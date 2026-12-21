"""NB06-QA — Canonical thin orchestrator for LOCKED G4 frozen QA evaluation.

Loads the EXACT promoted Qwen3-VL-8B-Instruct QLoRA adapter via Qwen3VLAdapter
with strict SHA-256 and adapter_config.json verification (zero silent fallback).
Reports Paper ANLS, VietMedia ANLS, Token-F1, Exact Match, single/multi breakdown,
per-answer_source breakdown, Option C schema/citation validity, latency (avg/p50/p95),
and per-device peak VRAM.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from src.vietmedia.configuration import LoRAAdapterSpec, QAConfig, ReleaseLock
from src.vietmedia.eval.qa_metrics import compute_anls, compute_exact_match, compute_paper_anls, compute_token_f1
from src.vietmedia.qa import Qwen3VLAdapter, run_qa_s
from src.vietmedia.training import collect_per_device_vram


def _sha256_file(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _find_frozen_qa() -> Path:
    env_root = os.environ.get("VMS_VQA_TEST_ROOT", "").strip()
    if env_root:
        cand = Path(env_root) / "frozen_qa.json"
        if cand.is_file():
            return cand
        raise FileNotFoundError(f"Expected frozen_qa.json under VMS_VQA_TEST_ROOT={env_root}")
    for p in sorted(Path("/kaggle/input").rglob("frozen_qa.json")):
        if (p.parent / "images").is_dir():
            return p
    raise FileNotFoundError("Could not locate frozen_qa.json + images/ under /kaggle/input")


def _resolve_qa_config() -> tuple[QAConfig, str, str, Path | None]:
    lock_env = os.environ.get("VMS_RELEASE_LOCK_PATH", "").strip()
    if lock_env:
        lock_path = Path(lock_env)
        lock = ReleaseLock.from_file(lock_path)
        lock.validate(require_locked=True, verify_adapter_files=True, base_dir=lock_path.parent)
        return lock.qa, lock.release_id, lock.config_hash(), lock_path.parent
    adapter_path = Path(os.environ["VMS_EVAL_ADAPTER"].strip())
    expected_sha = os.environ["VMS_EVAL_ADAPTER_SHA256"].strip()
    qa_cfg = QAConfig(
        mode="qlora",
        adapter=LoRAAdapterSpec(
            path=str(adapter_path),
            sha256=expected_sha,
            base_model_id="Qwen/Qwen3-VL-8B-Instruct",
        ),
    )
    qa_cfg.validate(verify_adapter_files=True)
    return qa_cfg, os.environ.get("VMS_RELEASE_ID", "g4-locked"), hashlib.sha256(expected_sha.encode()).hexdigest(), None


def _normalize_items(raw: Any) -> list[dict[str, Any]]:
    rows = raw["items"] if isinstance(raw, dict) and "items" in raw else list(raw)
    out: list[dict[str, Any]] = []
    for idx, r in enumerate(rows):
        imgs = r.get("image_paths") or ([r["image_path"]] if r.get("image_path") else [])
        imgs = [str(p).replace("\\", "/") for p in imgs]
        out.append(
            {
                "question_id": str(r.get("question_id") or f"frozen::{idx}"),
                "kind": str(r.get("kind") or ("multi" if len(imgs) > 1 else "single")),
                "image_paths": imgs,
                "question": str(r.get("question", "")).strip(),
                "answer": str(r.get("answer", "")).strip(),
                "answer_source": str(r.get("answer_source") or "unknown"),
            }
        )
    return out


def _agg(sub: list[dict[str, Any]]) -> dict[str, Any]:
    n = max(len(sub), 1)
    lats = sorted(r["latency_ms"] for r in sub)
    return {
        "count": len(sub),
        "ANLS": round(sum(r["anls"] for r in sub) / n, 4),
        "paper_ANLS": round(sum(r["paper_anls"] for r in sub) / n, 4),
        "Token_F1": round(sum(r["token_f1"] for r in sub) / n, 4),
        "Exact_Match": round(sum(r["exact_match"] for r in sub) / n, 4),
        "schema_valid_rate": round(sum(r["schema_valid"] for r in sub) / n, 4),
        "citation_reference_validity": round(sum(r["citation_reference_valid"] for r in sub) / n, 4),
        "invalid_output_count": sum(r["status"] == "invalid_output" for r in sub),
        "avg_latency_ms": round(sum(lats) / n, 1),
        "p50_latency_ms": round(lats[len(lats) // 2], 1) if lats else 0.0,
        "p95_latency_ms": round(lats[min(len(lats) - 1, int(0.95 * len(lats)))], 1) if lats else 0.0,
    }


def main() -> None:
    t0 = time.perf_counter()
    run_id = os.environ["VMS_RUN_ID"]
    stage = os.environ.get("VMS_STAGE", "frozen-qa-eval")
    source_sha = os.environ["VMS_SOURCE_SHA256"]
    out = Path(os.environ["VMS_OUTPUT_DIR"])
    out.mkdir(parents=True, exist_ok=True)

    qa_cfg, release_id, config_hash, base_dir = _resolve_qa_config()
    frozen_path = _find_frozen_qa()
    items = _normalize_items(json.loads(frozen_path.read_text(encoding="utf-8")))

    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "transformers>=4.57.0", "bitsandbytes>=0.45.0", "accelerate>=1.0.0", "pillow", "qwen-vl-utils", "peft>=0.14.0"],
        check=True,
    )
    import torch
    from PIL import Image

    adapter = Qwen3VLAdapter(qa_cfg)
    adapter.load(base_dir=base_dir)
    print(f"[G4-qa] loaded items={len(items)} mode={qa_cfg.mode} adapter_sha={adapter.loaded_adapter_sha256}", flush=True)

    preds: list[dict[str, Any]] = []
    by_src: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in items:
        img_refs = list(item["image_paths"])
        imgs = [Image.open(frozen_path.parent / p).convert("RGB") for p in img_refs]
        resp = run_qa_s(
            adapter,
            question_vi=item["question"],
            images=imgs,
            image_ids=img_refs,
            annotated_relevant_sources=set(img_refs),
        )
        gt = item["answer"]
        audit = resp.grounding_audit
        row = {
            "question_id": item["question_id"],
            "kind": item["kind"],
            "answer_source": item["answer_source"],
            "status": resp.status,
            "ground_truth": gt,
            "pred_answer": resp.answer_vi,
            "anls": compute_anls(resp.answer_vi, gt),
            "paper_anls": compute_paper_anls(resp.answer_vi, gt),
            "token_f1": compute_token_f1(resp.answer_vi, gt),
            "exact_match": compute_exact_match(resp.answer_vi, gt),
            "schema_valid": resp.validation_error is None,
            "citation_reference_valid": bool(audit.citation_reference_valid) if audit else False,
            "citation_complete": bool(audit.citation_complete) if audit else False,
            "source_correct": audit.source_correct if audit else None,
            "semantic_claim_support_status": audit.semantic_claim_support_status if audit else "unannotated_not_evaluated",
            "validation_error": resp.validation_error,
            "latency_ms": round(resp.latency_ms, 2),
        }
        preds.append(row)
        by_src[item["answer_source"]].append(row)

    overall = _agg(preds)
    single = _agg([r for r in preds if r["kind"] == "single"])
    multi = _agg([r for r in preds if r["kind"] == "multi"])
    print(f"[G4-qa] OVERALL={overall} SINGLE={single['ANLS']} MULTI={multi['ANLS']}", flush=True)

    preds_path = out / "frozen_qa_preds.jsonl"
    _write_jsonl(preds_path, preds)
    report = {
        "schema_version": 2,
        "kind": "g4_nb06_qa_frozen_test",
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
        "overall": overall,
        "single": single,
        "multi": multi,
        "by_answer_source": {s: _agg(rs) for s, rs in sorted(by_src.items())},
        "per_device_vram": collect_per_device_vram(torch),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "python": platform.python_version(),
        "torch": torch.__version__,
    }
    rp = out / "frozen_qa_report.json"
    _write_json(rp, report)
    _write_json(
        out / "manifest.json",
        {
            "schema_version": 2,
            "kind": "g4_nb06_qa_frozen_test",
            "stage": stage,
            "run_id": run_id,
            "release_id": release_id,
            "config_hash": config_hash,
            "source_sha256": source_sha,
            "files": {
                "frozen_qa_report.json": _sha256_file(rp),
                "frozen_qa_preds.jsonl": _sha256_file(preds_path),
            },
        },
    )
    (out / "SUCCESS").write_text(run_id + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
