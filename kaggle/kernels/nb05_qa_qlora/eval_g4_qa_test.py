"""One-shot G4 frozen QA test evaluation on ViInfographicVQA frozen_qa.json.

Evaluates the single locked Qwen3-VL-8B-Instruct QLoRA adapter using the exact
production inference contract (1.2M dynamic resolution + Option C wrapper).
Reports VietMedia ANLS, paper ANLS, Token-F1, Exact Match, single/multi breakdown,
latency (avg/p50/p95), and peak VRAM. Zero test tuning or model selection.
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
from src.vietmedia.training import collect_per_device_vram, evaluate_qa_subset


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


def _find_frozen_qa() -> Path:
    for p in sorted(Path("/kaggle/input").rglob("frozen_qa.json")):
        if (p.parent / "images").is_dir():
            return p
    raise FileNotFoundError("Could not locate frozen_qa.json + images/ under /kaggle/input")


def _normalize_items(raw: Any) -> list[dict[str, Any]]:
    rows = raw["items"] if isinstance(raw, dict) and "items" in raw else list(raw)
    out: list[dict[str, Any]] = []
    for idx, r in enumerate(rows):
        imgs = r.get("image_paths") or ([r["image_path"]] if r.get("image_path") else [])
        imgs = [str(p).replace("\\", "/") for p in imgs]
        kind = str(r.get("kind") or ("multi" if len(imgs) > 1 else "single"))
        out.append(
            {
                "question_id": str(r.get("question_id") or f"frozen::{idx}"),
                "kind": kind,
                "image_paths": imgs,
                "question": str(r.get("question", "")).strip(),
                "answer": str(r.get("answer", "")).strip(),
                "answer_source": str(r.get("answer_source") or "unknown"),
            }
        )
    return out


def main() -> None:
    t0 = time.perf_counter()
    run_id = os.environ["VMS_RUN_ID"]
    stage = os.environ.get("VMS_STAGE", "nb06-qa")
    source_sha = os.environ["VMS_SOURCE_SHA256"]
    out_dir = Path(os.environ["VMS_OUTPUT_DIR"])
    out_dir.mkdir(parents=True, exist_ok=True)
    adapter_path = Path(os.environ["VMS_EVAL_ADAPTER"].strip())
    if not adapter_path.is_file():
        raise FileNotFoundError(f"VMS_EVAL_ADAPTER not found: {adapter_path}")
    adapter_sha = _sha256_file(adapter_path)

    qa_cfg = QAConfig()
    _install_deps()
    import torch
    from peft import PeftModel
    from transformers import AutoProcessor, BitsAndBytesConfig, Qwen3VLForConditionalGeneration

    frozen_path = _find_frozen_qa()
    items = _normalize_items(json.loads(frozen_path.read_text(encoding="utf-8")))
    print(f"[G4-qa] loaded {len(items)} frozen QA items from {frozen_path} adapter_sha={adapter_sha}", flush=True)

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

    raw_res = evaluate_qa_subset(
        model,
        processor,
        frozen_path.parent,
        items,
        mode_name="g4_frozen_qa_dyn1.2M_option_c",
        grounded_json=False,
        max_side=qa_cfg.max_image_side,
        max_new_tokens=qa_cfg.max_new_tokens,
        dynamic_resolution=True,
        total_pixel_budget=qa_cfg.total_pixel_budget,
    )
    meta_by_qid = {r["question_id"]: r for r in items}
    preds = raw_res["predictions"]
    by_src: dict[str, list[dict[str, Any]]] = defaultdict(list)
    schema_ok = 0
    ref_ok = 0
    for p in preds:
        meta = meta_by_qid.get(str(p["question_id"]), {})
        src = str(meta.get("answer_source") or "unknown")
        p["answer_source"] = src
        p["paper_anls"] = round(compute_paper_anls(p["pred_answer"], p["ground_truth"]), 6)
        ev = [EvidenceItem(evidence_id=f"ev_{i}", source_image_id=ref, media_type="image") for i, ref in enumerate(meta.get("image_paths", []))]
        wrapped = wrap_direct_answer_as_grounded_response(p["pred_answer"], ev, latency_ms=float(p["latency_ms"]), qa_mode="QA-S")
        schema_ok += int(wrapped.validation_error is None)
        ref_ok += int(bool(wrapped.grounding_audit and wrapped.grounding_audit.citation_reference_valid))
        by_src[src].append(p)

    n = max(len(preds), 1)
    overall = dict(raw_res["overall"])
    overall["paper_ANLS"] = round(sum(p["paper_anls"] for p in preds) / n, 4)
    overall["schema_valid_rate"] = round(schema_ok / n, 4)
    overall["citation_ref_valid_rate"] = round(ref_ok / n, 4)
    overall["semantic_claim_support_status"] = "unannotated_not_evaluated"
    print(f"[G4-qa] FROZEN_OVERALL={overall} single={raw_res['single']['ANLS']} multi={raw_res['multi']['ANLS']}", flush=True)

    _write_jsonl(out_dir / "frozen_qa_preds.jsonl", preds)
    report = {
        "schema_version": 2,
        "kind": "g4_frozen_qa_test",
        "stage": stage,
        "run_id": run_id,
        "model_id": qa_cfg.model_id,
        "model_revision": qa_cfg.model_revision,
        "adapter_sha256": adapter_sha,
        "overall": overall,
        "single": raw_res["single"],
        "multi": raw_res["multi"],
        "by_answer_source": {
            s: {
                "count": len(rs),
                "ANLS": round(sum(r["anls"] for r in rs) / len(rs), 4),
                "paper_ANLS": round(sum(r["paper_anls"] for r in rs) / len(rs), 4),
                "Token_F1": round(sum(r["token_f1"] for r in rs) / len(rs), 4),
                "Exact_Match": round(sum(r["exact_match"] for r in rs) / len(rs), 4),
            }
            for s, rs in sorted(by_src.items())
        },
        "per_device_vram": collect_per_device_vram(torch),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "python": platform.python_version(),
        "torch": torch.__version__,
    }
    rp = out_dir / "g4_qa_test_report.json"
    _write_json(rp, report)
    _write_json(
        out_dir / "manifest.json",
        {
            "schema_version": 2,
            "kind": "g4_frozen_qa_test",
            "stage": stage,
            "run_id": run_id,
            "source_sha256": source_sha,
            "files": {
                "g4_qa_test_report.json": _sha256_file(rp),
                "frozen_qa_preds.jsonl": _sha256_file(out_dir / "frozen_qa_preds.jsonl"),
            },
        },
    )
    (out_dir / "SUCCESS").write_text(f"{run_id}\n", encoding="utf-8")


if __name__ == "__main__":
    main()
