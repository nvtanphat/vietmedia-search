"""Canonical final QA evaluation entrypoint for locked Qwen3-VL-8B-Instruct QLoRA adapters.

Evaluates a specified adapter checkpoint on both independent val_300 and historical dev_60
using the exact production inference contract (1.2M dynamic resolution + Option C direct answer
wrapper). Emits raw prediction-level artifacts for paired bootstrap comparison vs ExpA_final.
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

from src.vietmedia.configuration import QAConfig
from src.vietmedia.eval.qa_metrics import compute_paper_anls
from src.vietmedia.qa import EvidenceItem, wrap_direct_answer_as_grounded_response
from src.vietmedia.training import (
    build_canonical_unseen_manifest,
    collect_per_device_vram,
    download_viinfographic_annotations,
    evaluate_qa_subset,
    load_jsonl,
)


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


def _find_file(name: str) -> Path:
    for cand in sorted(Path("/kaggle/input").rglob(name)):
        return cand
    raise FileNotFoundError(f"Could not locate {name} under /kaggle/input")


def _enrich_and_summarize(eval_res: dict[str, Any], items: list[dict[str, Any]]) -> dict[str, Any]:
    meta_by_qid = {str(r["question_id"]): r for r in items}
    preds = eval_res["predictions"]
    by_src: dict[str, list[dict[str, Any]]] = defaultdict(list)
    schema_ok = 0
    ref_ok = 0
    for p in preds:
        meta = meta_by_qid.get(str(p["question_id"]), {})
        src = str(meta.get("answer_source") or "unknown")
        p["answer_source"] = src
        p["paper_anls"] = round(compute_paper_anls(p["pred_answer"], p["ground_truth"]), 6)
        ev = [
            EvidenceItem(evidence_id=f"ev_{i}", source_image_id=ref, media_type="image")
            for i, ref in enumerate(meta.get("image_paths", []))
        ]
        wrapped = wrap_direct_answer_as_grounded_response(
            p["pred_answer"],
            ev,
            latency_ms=float(p["latency_ms"]),
            qa_mode="QA-S",
        )
        p["option_c_schema_valid"] = wrapped.validation_error is None
        p["option_c_ref_valid"] = bool(wrapped.grounding_audit and wrapped.grounding_audit.citation_reference_valid)
        schema_ok += int(p["option_c_schema_valid"])
        ref_ok += int(p["option_c_ref_valid"])
        by_src[src].append(p)

    n = max(len(preds), 1)
    overall = dict(eval_res["overall"])
    overall["paper_ANLS"] = round(sum(p["paper_anls"] for p in preds) / n, 4)
    overall["schema_valid_rate"] = round(schema_ok / n, 4)
    overall["citation_ref_valid_rate"] = round(ref_ok / n, 4)
    overall["semantic_claim_support_status"] = "unannotated_not_evaluated"

    src_summary = {
        src: {
            "count": len(rows),
            "ANLS": round(sum(r["anls"] for r in rows) / len(rows), 4),
            "paper_ANLS": round(sum(r["paper_anls"] for r in rows) / len(rows), 4),
            "Token_F1": round(sum(r["token_f1"] for r in rows) / len(rows), 4),
            "Exact_Match": round(sum(r["exact_match"] for r in rows) / len(rows), 4),
        }
        for src, rows in sorted(by_src.items())
    }
    return {
        "overall": overall,
        "single": eval_res["single"],
        "multi": eval_res["multi"],
        "by_answer_source": src_summary,
        "predictions": preds,
    }


def main() -> None:
    t0 = time.perf_counter()
    run_id = os.environ["VMS_RUN_ID"]
    stage = os.environ.get("VMS_STAGE", "nb05-qa-qlora")
    source_sha = os.environ["VMS_SOURCE_SHA256"]
    out_dir = Path(os.environ["VMS_OUTPUT_DIR"])
    out_dir.mkdir(parents=True, exist_ok=True)
    adapter_env = os.environ["VMS_EVAL_ADAPTER"].strip()
    adapter_path = Path(adapter_env)
    if not adapter_path.is_file():
        raise FileNotFoundError(f"VMS_EVAL_ADAPTER not found: {adapter_path}")
    adapter_sha = _sha256_file(adapter_path)

    qa_cfg = QAConfig()
    _install_deps()
    import torch
    from peft import PeftModel
    from transformers import AutoProcessor, BitsAndBytesConfig, Qwen3VLForConditionalGeneration

    dev60_path = _find_file("dev_60.jsonl")
    pilot_path = _find_file("train_pilot_1600.jsonl")
    hf_root = Path("/tmp/viinfographic_full")
    raw_dir = download_viinfographic_annotations(hf_root, include_images=True)
    manifest_dir = out_dir / "_eval_manifest"
    _, built = build_canonical_unseen_manifest(raw_dir, dev60_path, pilot_path, manifest_dir)
    val300 = load_jsonl(manifest_dir / "val_300.jsonl")
    dev60 = load_jsonl(manifest_dir / "dev_60.jsonl")
    print(f"[eval_final_qa] val_300={len(val300)} dev_60={len(dev60)} adapter_sha={adapter_sha}", flush=True)

    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    processor = AutoProcessor.from_pretrained(qa_cfg.model_id, revision=qa_cfg.processor_revision)
    base_model = Qwen3VLForConditionalGeneration.from_pretrained(
        qa_cfg.model_id,
        revision=qa_cfg.model_revision,
        quantization_config=bnb_cfg,
        dtype=torch.float16,
        attn_implementation="sdpa",
        device_map="auto",
    )
    model = PeftModel.from_pretrained(base_model, str(adapter_path.parent))
    model.eval()

    raw_val = evaluate_qa_subset(
        model,
        processor,
        hf_root,
        val300,
        mode_name="final_val300_dyn1.2M_option_c",
        grounded_json=False,
        max_side=qa_cfg.max_image_side,
        max_new_tokens=qa_cfg.max_new_tokens,
        dynamic_resolution=True,
        total_pixel_budget=qa_cfg.total_pixel_budget,
    )
    val_res = _enrich_and_summarize(raw_val, val300)
    print(f"[eval_final_qa] VAL_300={val_res['overall']} single={val_res['single']['ANLS']} multi={val_res['multi']['ANLS']}", flush=True)

    raw_dev = evaluate_qa_subset(
        model,
        processor,
        hf_root,
        dev60,
        mode_name="final_dev60_dyn1.2M_option_c",
        grounded_json=False,
        max_side=qa_cfg.max_image_side,
        max_new_tokens=qa_cfg.max_new_tokens,
        dynamic_resolution=True,
        total_pixel_budget=qa_cfg.total_pixel_budget,
    )
    dev_res = _enrich_and_summarize(raw_dev, dev60)
    print(f"[eval_final_qa] DEV_60={dev_res['overall']} single={dev_res['single']['ANLS']} multi={dev_res['multi']['ANLS']}", flush=True)

    _write_jsonl(out_dir / "val_300_preds.jsonl", val_res.pop("predictions"))
    _write_jsonl(out_dir / "dev_60_preds.jsonl", dev_res.pop("predictions"))

    report = {
        "schema_version": 2,
        "kind": "final_qa_eval",
        "stage": stage,
        "run_id": run_id,
        "model_id": qa_cfg.model_id,
        "model_revision": qa_cfg.model_revision,
        "adapter_path": str(adapter_path),
        "adapter_sha256": adapter_sha,
        "manifest_counts": built["counts"],
        "val_300": val_res,
        "dev_60": dev_res,
        "per_device_vram": collect_per_device_vram(torch),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "python": platform.python_version(),
        "torch": torch.__version__,
    }
    rp = out_dir / "eval_report.json"
    _write_json(rp, report)
    files = {
        "eval_report.json": _sha256_file(rp),
        "val_300_preds.jsonl": _sha256_file(out_dir / "val_300_preds.jsonl"),
        "dev_60_preds.jsonl": _sha256_file(out_dir / "dev_60_preds.jsonl"),
    }
    _write_json(
        out_dir / "manifest.json",
        {
            "schema_version": 2,
            "kind": "final_qa_eval",
            "stage": stage,
            "run_id": run_id,
            "source_sha256": source_sha,
            "files": files,
        },
    )
    (out_dir / "SUCCESS").write_text(f"{run_id}\n", encoding="utf-8")


if __name__ == "__main__":
    main()
