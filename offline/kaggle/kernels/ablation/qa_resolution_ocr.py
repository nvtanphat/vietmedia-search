"""G3 Diagnostic Kernel: Production parity + 2x2 Dynamic Resolution + Real Vietnamese OCR (D1/D2/D3).

Reuses canonical QAConfig, Qwen3VLAdapter, EvidenceItem, format_ocr_context, and QA metrics.
Zero ground-truth leakage: OCR is extracted strictly from raw dev_60 images.
"""

from __future__ import annotations

import os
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
from offline.evaluation.validation.rag.diag_outputs import write_diagnostic_outputs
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


def _run_ocr_only_cell(adapter: Qwen3VLAdapter, q_text: str, evidence: list[EvidenceItem], torch_mod: Any) -> Any:
    prompt = f"Trả lời ngắn gọn bằng tiếng Việt chỉ dựa trên OCR được cung cấp.\n{q_text}"
    t0 = time.perf_counter()
    inputs = adapter.processor.apply_chat_template(
        [{"role": "user", "content": [{"type": "text", "text": prompt}]}],
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    ).to(adapter.model.device)
    with torch_mod.inference_mode():
        gen = adapter.model.generate(**inputs, max_new_tokens=adapter.config.max_new_tokens, do_sample=False)
    raw_text = adapter.processor.batch_decode(
        [o[len(i) :] for i, o in zip(inputs["input_ids"], gen)], skip_special_tokens=True
    )[0]
    return wrap_direct_answer_as_grounded_response(
        raw_text, evidence, qa_mode="QA-S", latency_ms=(time.perf_counter() - t0) * 1000.0
    )


def _answer_item_with_mode(
    adapter: Qwen3VLAdapter,
    data_root: Path,
    img_refs: list[str],
    question_vi: str,
    evidence: list[EvidenceItem],
    ocr_by_ref: dict[str, str] | None,
    include_images: bool,
    torch_mod: Any,
) -> Any:
    from PIL import Image

    if include_images and ocr_by_ref is None:
        imgs = [Image.open(resolve_image_path(data_root, r)).convert("RGB") for r in img_refs]
        return adapter.answer(question_vi, imgs, evidence, qa_mode="QA-S")
    ocr_blocks = [ocr_by_ref[r] for r in img_refs if ocr_by_ref and ocr_by_ref.get(r)]
    q_text = f"OCR trích xuất theo từng ảnh:\n{chr(10).join(ocr_blocks) or '(không có OCR trích xuất)'}\n\nCâu hỏi: {question_vi}"
    if not include_images:
        return _run_ocr_only_cell(adapter, q_text, evidence, torch_mod)
    imgs = [Image.open(resolve_image_path(data_root, r)).convert("RGB") for r in img_refs]
    return adapter.answer(q_text, imgs, evidence, qa_mode="QA-S")


def _eval_single_item(
    adapter: Qwen3VLAdapter,
    data_root: Path,
    item: dict[str, Any],
    ocr_by_ref: dict[str, str] | None,
    include_images: bool,
    torch_mod: Any,
) -> dict[str, Any]:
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
    resp = _answer_item_with_mode(
        adapter, data_root, img_refs, question_vi, evidence, ocr_by_ref, include_images, torch_mod
    )
    ref_valid = bool(resp.grounding_audit.citation_reference_valid)
    return {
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
        "citation_reference_valid": ref_valid,
        "citation_ref_valid": ref_valid,
        "latency_ms": round(resp.latency_ms, 1),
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

    rows_out = [_eval_single_item(adapter, data_root, item, ocr_by_ref, include_images, torch) for item in dev_rows]
    single, multi = [r for r in rows_out if r["kind"] == "single"], [r for r in rows_out if r["kind"] == "multi"]
    return {
        "mode": mode_name,
        "overall": _summarize(rows_out),
        "single": _summarize(single),
        "multi": _summarize(multi),
        "predictions": rows_out,
    }


def _extract_dev60_ocr(
    data_root: Path, dev_rows: list[dict[str, Any]], out: Path, torch_mod: Any
) -> tuple[dict[str, str], float, str]:
    import easyocr

    unique_refs = sorted({ref for item in dev_rows for ref in item["image_paths"]})
    t0 = time.perf_counter()
    reader = easyocr.Reader(["vi", "en"], gpu=True, verbose=False)
    ocr_raw: dict[str, list[dict[str, Any]]] = {}
    ocr_by_ref: dict[str, str] = {}
    for ref in unique_refs:
        spans = [
            {
                "polygon": [[float(pt[0]), float(pt[1])] for pt in box],
                "text": str(txt),
                "confidence": round(float(conf), 4),
            }
            for box, txt, conf in reader.readtext(str(resolve_image_path(data_root, ref)), detail=1)
        ]
        ocr_raw[ref] = spans
        ocr_by_ref[ref] = format_ocr_context(spans, source_image_id=ref, min_confidence=0.35, max_chars=900)
    ocr_time_s = round(time.perf_counter() - t0, 2)
    del reader
    torch_mod.cuda.empty_cache()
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
    return ocr_by_ref, ocr_time_s, sha256_file(ocr_cache_path)


def _mk_qa_cfg(adapter_path: Path, sha: str, *, dynamic_resolution: bool) -> QAConfig:
    return QAConfig(
        model_revision=BASE_REV,
        processor_revision=BASE_REV,
        mode="qlora",
        dynamic_resolution=dynamic_resolution,
        total_pixel_budget=1_200_000,
        max_image_side=768,
        response_strategy="option_c_direct_wrapper",
        adapter=LoRAAdapterSpec(path=str(adapter_path), sha256=sha, base_model_id="Qwen/Qwen3-VL-8B-Instruct"),
    )


def _run_2x2_diag_evals(
    data_root: Path,
    dev_rows: list[dict[str, Any]],
    ocr_by_ref: dict[str, str],
    e1_path: Path,
    e2_path: Path,
    torch_mod: Any,
) -> tuple[dict[str, Any], dict[str, Any]]:
    adapter = Qwen3VLAdapter(_mk_qa_cfg(e2_path, E2_SHA256, dynamic_resolution=True))
    adapter.load()
    results: dict[str, Any] = {
        "E2_dyn_1.2M": _eval_with_adapter(adapter, data_root, dev_rows, "E2_dyn_1.2M"),
        "D2_E2_ocr_only": _eval_with_adapter(
            adapter, data_root, dev_rows, "D2_E2_ocr_only", ocr_by_ref=ocr_by_ref, include_images=False
        ),
        "D3_E2_dyn_plus_ocr": _eval_with_adapter(
            adapter, data_root, dev_rows, "D3_E2_dyn_plus_ocr", ocr_by_ref=ocr_by_ref, include_images=True
        ),
    }
    adapter.config = _mk_qa_cfg(e2_path, E2_SHA256, dynamic_resolution=False)
    results["E2_fixed_768"] = _eval_with_adapter(adapter, data_root, dev_rows, "E2_fixed_768")
    vram_e2 = collect_per_device_vram(torch_mod)
    adapter.unload()
    torch_mod.cuda.empty_cache()
    adapter_e1 = Qwen3VLAdapter(_mk_qa_cfg(e1_path, E1_SHA256, dynamic_resolution=True))
    adapter_e1.load()
    results["E1_dyn_1.2M"] = _eval_with_adapter(adapter_e1, data_root, dev_rows, "E1_dyn_1.2M")
    adapter_e1.config = _mk_qa_cfg(e1_path, E1_SHA256, dynamic_resolution=False)
    results["E1_fixed_768"] = _eval_with_adapter(adapter_e1, data_root, dev_rows, "E1_fixed_768")
    return results, vram_e2


def main() -> None:
    run_id, stage, source_sha = (
        os.environ["VMS_RUN_ID"],
        os.environ.get("VMS_STAGE", "nb05-qa-qlora"),
        os.environ["VMS_SOURCE_SHA256"],
    )
    out = Path(os.environ["VMS_OUTPUT_DIR"])
    out.mkdir(parents=True, exist_ok=True)
    _install_deps()
    import torch

    corpus_marker = _find_by_marker("dev_60.jsonl")
    data_root, dev_rows = corpus_marker.parent, load_jsonl(corpus_marker)
    e1_path = _find_by_marker("adapter_model.safetensors", expected_sha=E1_SHA256)
    e2_path = _find_by_marker("adapter_model.safetensors", expected_sha=E2_SHA256)
    ocr_by_ref, ocr_time_s, ocr_sha = _extract_dev60_ocr(data_root, dev_rows, out, torch)
    results, vram_e2 = _run_2x2_diag_evals(data_root, dev_rows, ocr_by_ref, e1_path, e2_path, torch)
    write_diagnostic_outputs(
        out, (run_id, stage, source_sha), BASE_REV, (E1_SHA256, E2_SHA256, ocr_sha), ocr_time_s, vram_e2, results, torch
    )


if __name__ == "__main__":
    main()
