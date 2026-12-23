"""G3 Diagnostic Kernel: Production parity + 2x2 Dynamic Resolution + Real Vietnamese OCR (D1/D2/D3).

Reuses canonical QAConfig, Qwen3VLAdapter, EvidenceItem, format_ocr_context, and QA metrics.
Zero ground-truth leakage: OCR is extracted strictly from raw dev_60 images.
"""

from __future__ import annotations

import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from offline.evaluation import aggregate_qa_rows, sha256_file, write_json
from offline.evaluation.qa_metrics import (
    compute_anls,
    compute_exact_match,
    compute_paper_anls,
    compute_token_f1,
)
from offline.training.qlora import (
    collect_per_device_vram,
    extract_canonical_qa_pair,
    load_jsonl,
    resolve_image_path,
)
from src.vietmedia.config import LoRAAdapterSpec, QAConfig
from src.vietmedia.grounding import EvidenceItem
from src.vietmedia.perception import format_ocr_context
from src.vietmedia.qa.contracts import wrap_direct_answer_as_grounded_response
from src.vietmedia.qa.qwen import Qwen3VLAdapter

E1_SHA256 = "3543de5197f5c82b79d4e75a582340185dfe3c33061e2884894f8dbaa404064a"
E2_SHA256 = "3211f2ffe8c4bc081662f7fd241ad93ae6811ded724c887c05518d482bb23d0e"
BASE_REV = "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"


def _install_deps() -> None:
    pkgs = [
        "transformers>=4.57.0",
        "bitsandbytes>=0.45.0",
        "accelerate>=1.0.0",
        "peft>=0.14.0",
        "pillow",
        "qwen-vl-utils",
        "easyocr",
    ]
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs], check=True)


def _find_by_marker(marker: str, expected_sha: str | None = None) -> Path:
    base = Path("/kaggle/input")
    for cand in sorted(base.rglob(marker)):
        if expected_sha is not None:
            if sha256_file(cand) == expected_sha:
                return cand
        else:
            return cand
    raise FileNotFoundError(f"Could not locate {marker} (sha256={expected_sha}) under /kaggle/input")


def _summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"count": 0}
    agg = aggregate_qa_rows(rows)
    return {
        "count": agg["count"],
        "ANLS": agg["ANLS"],
        "Token_F1": agg["Token_F1"],
        "Exact_Match": agg["Exact_Match"],
        "schema_valid_rate": agg["schema_valid_rate"],
        "citation_ref_valid_rate": agg["citation_reference_validity"],
        "avg_latency_ms": agg["avg_latency_ms"],
        "p50_latency_ms": agg["p50_latency_ms"],
        "p95_latency_ms": agg["p95_latency_ms"],
    }


def _eval_with_adapter(
    adapter: Qwen3VLAdapter,
    data_root: Path,
    dev_rows: list[dict[str, Any]],
    mode_name: str,
    ocr_by_ref: dict[str, str] | None = None,
    include_images: bool = True,
) -> dict[str, Any]:
    import torch
    from PIL import Image

    rows_out: list[dict[str, Any]] = []
    for item in dev_rows:
        img_refs, question_vi, gt = extract_canonical_qa_pair(item)
        evidence = [
            EvidenceItem(
                evidence_id=f"ev_{i}",
                source_image_id=ref,
                media_type="image",
                ocr_text=(ocr_by_ref.get(ref) if ocr_by_ref else None),
            )
            for i, ref in enumerate(img_refs)
        ]
        if include_images and ocr_by_ref is None:
            images = [Image.open(resolve_image_path(data_root, ref)).convert("RGB") for ref in img_refs]
            resp = adapter.answer(question_vi, images, evidence, qa_mode="QA-S")
        else:
            ocr_blocks = [ocr_by_ref.get(ref, "") for ref in img_refs if ocr_by_ref and ocr_by_ref.get(ref)]
            ocr_text = "\n".join(ocr_blocks) if ocr_blocks else "(không có OCR trích xuất)"
            q_text = f"OCR trích xuất theo từng ảnh:\n{ocr_text}\n\nCâu hỏi: {question_vi}"
            if include_images:
                images = [Image.open(resolve_image_path(data_root, ref)).convert("RGB") for ref in img_refs]
                resp = adapter.answer(q_text, images, evidence, qa_mode="QA-S")
            else:
                prompt = f"Trả lời ngắn gọn bằng tiếng Việt chỉ dựa trên OCR được cung cấp.\n{q_text}"
                messages = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
                t0 = time.perf_counter()
                inputs = adapter.processor.apply_chat_template(
                    messages, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt"
                )
                inputs = {k: v.to(adapter.model.device) if hasattr(v, "to") else v for k, v in inputs.items()}
                with torch.inference_mode():
                    gen = adapter.model.generate(
                        **inputs, max_new_tokens=adapter.config.max_new_tokens, do_sample=False
                    )
                trimmed = [o[len(i) :] for i, o in zip(inputs["input_ids"], gen)]
                raw_text = adapter.processor.batch_decode(trimmed, skip_special_tokens=True)[0]
                latency_ms = (time.perf_counter() - t0) * 1000.0
                resp = wrap_direct_answer_as_grounded_response(
                    raw_text, evidence, qa_mode="QA-S", latency_ms=latency_ms
                )

        rows_out.append(
            {
                "question_id": item["question_id"],
                "kind": item.get("kind") or ("single" if len(img_refs) == 1 else "multi"),
                "status": resp.status,
                "ground_truth": gt,
                "pred_answer": resp.answer_vi,
                "anls": round(compute_anls(resp.answer_vi, gt), 4),
                "paper_anls": round(compute_paper_anls(resp.answer_vi, gt), 4),
                "token_f1": round(compute_token_f1(resp.answer_vi, gt), 4),
                "exact_match": round(compute_exact_match(resp.answer_vi, gt), 4),
                "schema_valid": resp.status in ("answered", "insufficient_evidence") and resp.validation_error is None,
                "citation_reference_valid": bool(resp.grounding_audit.citation_reference_valid),
                "citation_ref_valid": bool(resp.grounding_audit.citation_reference_valid),
                "latency_ms": round(resp.latency_ms, 1),
            }
        )

    single = [r for r in rows_out if r["kind"] == "single"]
    multi = [r for r in rows_out if r["kind"] == "multi"]
    print(f"[{mode_name}] overall={_summarize(rows_out)}", flush=True)
    return {
        "mode": mode_name,
        "overall": _summarize(rows_out),
        "single": _summarize(single),
        "multi": _summarize(multi),
        "predictions": rows_out,
    }


def main() -> None:
    run_id = os.environ["VMS_RUN_ID"]
    stage = os.environ.get("VMS_STAGE", "nb05-qa-qlora")
    source_sha = os.environ["VMS_SOURCE_SHA256"]
    out = Path(os.environ["VMS_OUTPUT_DIR"])
    out.mkdir(parents=True, exist_ok=True)

    _install_deps()
    import easyocr
    import torch

    corpus_marker = _find_by_marker("dev_60.jsonl")
    data_root = corpus_marker.parent
    dev_rows = load_jsonl(corpus_marker)
    e1_adapter_path = _find_by_marker("adapter_model.safetensors", expected_sha=E1_SHA256)
    e2_adapter_path = _find_by_marker("adapter_model.safetensors", expected_sha=E2_SHA256)
    print(f"Located E1={e1_adapter_path} E2={e2_adapter_path} dev_rows={len(dev_rows)}", flush=True)

    # 1. Extract real Vietnamese OCR strictly from raw dev_60 images (zero GT leakage).
    unique_refs = sorted({ref for item in dev_rows for ref in item["image_paths"]})
    t_ocr0 = time.perf_counter()
    reader = easyocr.Reader(["vi", "en"], gpu=True, verbose=False)
    ocr_raw: dict[str, list[dict[str, Any]]] = {}
    ocr_by_ref: dict[str, str] = {}
    for ref in unique_refs:
        img_path = resolve_image_path(data_root, ref)
        raw = reader.readtext(str(img_path), detail=1)
        spans = [
            {
                "polygon": [[float(pt[0]), float(pt[1])] for pt in box],
                "text": str(txt),
                "confidence": round(float(conf), 4),
            }
            for box, txt, conf in raw
        ]
        ocr_raw[ref] = spans
        ocr_by_ref[ref] = format_ocr_context(spans, source_image_id=ref, min_confidence=0.35, max_chars=900)
    ocr_time_s = round(time.perf_counter() - t_ocr0, 2)
    del reader
    torch.cuda.empty_cache()

    ocr_cache_path = out / "ocr_dev60_cache.json"
    write_json(
        ocr_cache_path,
        {
            "engine": "easyocr_vi_en",
            "unique_images": len(unique_refs),
            "ocr_time_s": ocr_time_s,
            "contexts": ocr_by_ref,
            "spans": ocr_raw,
        },
    )
    ocr_sha = sha256_file(ocr_cache_path)
    print(f"OCR extracted for {len(unique_refs)} unique images in {ocr_time_s}s sha={ocr_sha[:16]}", flush=True)

    # 2. Load E2 once via canonical QAConfig + Qwen3VLAdapter and verify production parity.
    results: dict[str, Any] = {}
    e2_cfg_dyn = QAConfig(
        model_revision=BASE_REV,
        processor_revision=BASE_REV,
        mode="qlora",
        dynamic_resolution=True,
        total_pixel_budget=1_200_000,
        response_strategy="option_c_direct_wrapper",
        adapter=LoRAAdapterSpec(path=str(e2_adapter_path), sha256=E2_SHA256, base_model_id="Qwen/Qwen3-VL-8B-Instruct"),
    )
    adapter = Qwen3VLAdapter(e2_cfg_dyn)
    adapter.load()
    results["E2_dyn_1.2M"] = _eval_with_adapter(adapter, data_root, dev_rows, "E2_dyn_1.2M")
    results["D2_E2_ocr_only"] = _eval_with_adapter(
        adapter, data_root, dev_rows, "D2_E2_ocr_only", ocr_by_ref=ocr_by_ref, include_images=False
    )
    results["D3_E2_dyn_plus_ocr"] = _eval_with_adapter(
        adapter, data_root, dev_rows, "D3_E2_dyn_plus_ocr", ocr_by_ref=ocr_by_ref, include_images=True
    )

    adapter.config = QAConfig(
        model_revision=BASE_REV,
        processor_revision=BASE_REV,
        mode="qlora",
        dynamic_resolution=False,
        max_image_side=768,
        response_strategy="option_c_direct_wrapper",
        adapter=LoRAAdapterSpec(path=str(e2_adapter_path), sha256=E2_SHA256, base_model_id="Qwen/Qwen3-VL-8B-Instruct"),
    )
    results["E2_fixed_768"] = _eval_with_adapter(adapter, data_root, dev_rows, "E2_fixed_768")
    vram_e2 = collect_per_device_vram(torch)
    adapter.unload()
    torch.cuda.empty_cache()

    # 3. Load E1 via canonical Qwen3VLAdapter for the remaining 2x2 cells.
    e1_cfg_dyn = QAConfig(
        model_revision=BASE_REV,
        processor_revision=BASE_REV,
        mode="qlora",
        dynamic_resolution=True,
        total_pixel_budget=1_200_000,
        response_strategy="option_c_direct_wrapper",
        adapter=LoRAAdapterSpec(path=str(e1_adapter_path), sha256=E1_SHA256, base_model_id="Qwen/Qwen3-VL-8B-Instruct"),
    )
    adapter_e1 = Qwen3VLAdapter(e1_cfg_dyn)
    adapter_e1.load()
    results["E1_dyn_1.2M"] = _eval_with_adapter(adapter_e1, data_root, dev_rows, "E1_dyn_1.2M")
    adapter_e1.config = QAConfig(
        model_revision=BASE_REV,
        processor_revision=BASE_REV,
        mode="qlora",
        dynamic_resolution=False,
        max_image_side=768,
        response_strategy="option_c_direct_wrapper",
        adapter=LoRAAdapterSpec(path=str(e1_adapter_path), sha256=E1_SHA256, base_model_id="Qwen/Qwen3-VL-8B-Instruct"),
    )
    results["E1_fixed_768"] = _eval_with_adapter(adapter_e1, data_root, dev_rows, "E1_fixed_768")

    summary = {
        "schema_version": 1,
        "kind": "g3_diagnostic_2x2_and_ocr",
        "stage": stage,
        "run_id": run_id,
        "core_sha256": os.environ.get("VMS_CORE_SHA256"),
        "base_model_revision": BASE_REV,
        "e1_adapter_sha256": E1_SHA256,
        "e2_adapter_sha256": E2_SHA256,
        "ocr_cache_sha256": ocr_sha,
        "ocr_time_s": ocr_time_s,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "per_device_vram_e2": vram_e2,
        "summary": {
            k: {"overall": v["overall"], "single": v["single"], "multi": v["multi"]} for k, v in results.items()
        },
    }
    rp = out / "diagnostic_report.json"
    pp = out / "diagnostic_predictions.json"
    cp = out / "diagnostic_summary.csv"
    write_json(rp, summary)
    write_json(pp, results)
    lines = [
        "mode,subset,count,ANLS,Token_F1,Exact_Match,schema_valid_rate,citation_ref_valid_rate,avg_latency_ms,p50_latency_ms,p95_latency_ms"
    ]
    for k, v in results.items():
        for sub in ("overall", "single", "multi"):
            m = v[sub]
            lines.append(
                f"{k},{sub},{m['count']},{m['ANLS']},{m['Token_F1']},{m['Exact_Match']},{m['schema_valid_rate']},{m['citation_ref_valid_rate']},{m['avg_latency_ms']},{m['p50_latency_ms']},{m['p95_latency_ms']}"
            )
    cp.write_text("\n".join(lines) + "\n", encoding="utf-8")

    write_json(
        out / "manifest.json",
        {
            "schema_version": 1,
            "kind": "g3_diagnostic_2x2_and_ocr",
            "stage": stage,
            "run_id": run_id,
            "source_sha256": source_sha,
            "files": {
                "diagnostic_report.json": sha256_file(rp),
                "diagnostic_predictions.json": sha256_file(pp),
                "diagnostic_summary.csv": sha256_file(cp),
                "ocr_dev60_cache.json": ocr_sha,
            },
        },
    )
    (out / "SUCCESS").write_text(run_id + "\n", encoding="utf-8")
    print("G3 DIAGNOSTIC 2x2 + OCR COMPLETE", flush=True)


if __name__ == "__main__":
    main()
