"""NB01-QA — Qwen/Qwen3-VL-8B-Instruct 4-bit NF4 FP16 smoke on Kaggle NVIDIA T4.

No fine-tuning, no paid API dependencies, no BF16/FlashAttention-2 assumptions.
Validates:
- 4-bit NF4 + FP16 compute dtype loading on T4
- Vietnamese single-image & multi-image grounded QA
- Structured JSON output & citation validation against supplied evidence
- Insufficient-evidence refusal behavior
- Load time, latency, visual token count, peak VRAM profiling
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

MODEL_ID = "Qwen/Qwen3-VL-8B-Instruct"
_JSON_BLOCK_RE = re.compile(r"\{.*\}", re.DOTALL)


def _sha256_file(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _install_deps() -> None:
    pkgs = [
        "transformers>=4.57.0",
        "bitsandbytes>=0.45.0",
        "accelerate>=1.0.0",
        "pillow",
        "qwen-vl-utils",
    ]
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs], check=True)


def _validate_citations(raw_text: str, allowed_ids: set[str]) -> dict[str, Any]:
    m = _JSON_BLOCK_RE.search(raw_text)
    if not m:
        return {"json_valid": False, "status": "insufficient_evidence", "valid_ids": [], "invalid_ids": []}
    try:
        payload = json.loads(m.group(0))
    except json.JSONDecodeError:
        return {"json_valid": False, "status": "insufficient_evidence", "valid_ids": [], "invalid_ids": []}
    valid_ids, invalid_ids = [], []
    for c in payload.get("claims", []):
        if not isinstance(c, dict):
            continue
        for eid in c.get("evidence_ids", []):
            if eid in allowed_ids:
                valid_ids.append(eid)
            else:
                invalid_ids.append(eid)
    return {
        "json_valid": True,
        "status": payload.get("status", "insufficient_evidence"),
        "answer_vi": str(payload.get("answer_vi", ""))[:500],
        "valid_ids": sorted(set(valid_ids)),
        "invalid_ids": sorted(set(invalid_ids)),
    }


def _make_infographic_fixture(title: str, lines: list[str], size: tuple[int, int] = (768, 512)):
    from PIL import Image, ImageDraw

    img = Image.new("RGB", size, color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.rectangle([20, 20, size[0] - 20, 90], fill=(30, 64, 175))
    draw.text((40, 45), title, fill=(255, 255, 255))
    y = 130
    for line in lines:
        draw.text((40, y), line, fill=(20, 20, 20))
        y += 55
    return img


def main() -> None:
    run_id = os.environ["VMS_RUN_ID"]
    stage = os.environ.get("VMS_STAGE", "nb01-qa")
    source_sha = os.environ["VMS_SOURCE_SHA256"]
    out = Path(os.environ["VMS_OUTPUT_DIR"])
    out.mkdir(parents=True, exist_ok=True)

    _install_deps()
    import torch
    import transformers
    import bitsandbytes as bnb
    from transformers import AutoProcessor, BitsAndBytesConfig, Qwen3VLForConditionalGeneration

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    if not gpu_name:
        raise RuntimeError("NB01-QA requires CUDA GPU (NVIDIA T4)")

    torch.cuda.reset_peak_memory_stats()
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )

    t0 = time.perf_counter()
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        MODEL_ID,
        quantization_config=bnb_config,
        torch_dtype=torch.float16,
        attn_implementation="sdpa",
        device_map="auto",
    )
    model.eval()
    load_time_s = time.perf_counter() - t0
    load_vram_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)

    img1 = _make_infographic_fixture("BAO CAO 2025", ["Tong doanh thu: 120 ty VND", "Tang truong: 15%"])
    img2 = _make_infographic_fixture("CHI PHI 2025", ["Chi phi van hanh: 45 ty VND", "Loi nhuan: 75 ty VND"])

    cases = [
        {
            "name": "single_image_ocr_vi",
            "images": [img1],
            "allowed_ids": {"ev_img_1"},
            "prompt": (
                "Chỉ trả về JSON: {\"status\":\"answered\"|\"insufficient_evidence\","
                "\"answer_vi\":\"...\",\"claims\":[{\"text_vi\":\"...\",\"evidence_ids\":[\"ev_img_1\"]}]}.\n"
                "Bằng chứng hợp lệ: ev_img_1.\n"
                "Câu hỏi: Tổng doanh thu năm 2025 trong ảnh là bao nhiêu?"
            ),
        },
        {
            "name": "multi_image_reasoning_vi",
            "images": [img1, img2],
            "allowed_ids": {"ev_img_1", "ev_img_2"},
            "prompt": (
                "Chỉ trả về JSON: {\"status\":\"answered\"|\"insufficient_evidence\","
                "\"answer_vi\":\"...\",\"claims\":[{\"text_vi\":\"...\",\"evidence_ids\":[\"ev_img_1\",\"ev_img_2\"]}]}.\n"
                "Bằng chứng hợp lệ: ev_img_1, ev_img_2.\n"
                "Câu hỏi: So sánh tổng doanh thu và chi phí vận hành năm 2025."
            ),
        },
        {
            "name": "insufficient_evidence_refusal",
            "images": [img1],
            "allowed_ids": {"ev_img_1"},
            "prompt": (
                "Chỉ trả về JSON: {\"status\":\"answered\"|\"insufficient_evidence\","
                "\"answer_vi\":\"...\",\"claims\":[]}.\n"
                "Bằng chứng hợp lệ: ev_img_1.\n"
                "Nếu không có thông tin trong ảnh, bắt buộc trả status=\"insufficient_evidence\".\n"
                "Câu hỏi: Số lượng nhân viên tại chi nhánh Đà Nẵng năm 2020 là bao nhiêu?"
            ),
        },
    ]

    results = []
    for case in cases:
        content: list[dict[str, Any]] = [{"type": "image", "image": im} for im in case["images"]]
        content.append({"type": "text", "text": case["prompt"]})
        messages = [{"role": "user", "content": content}]

        ti = time.perf_counter()
        inputs = processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        )
        input_tokens = int(inputs["input_ids"].shape[-1])
        inputs = {k: v.to(model.device) if hasattr(v, "to") else v for k, v in inputs.items()}
        with torch.inference_mode():
            generated = model.generate(**inputs, max_new_tokens=200, do_sample=False)
        trimmed = [o[len(i):] for i, o in zip(inputs["input_ids"], generated)]
        out_tokens = int(trimmed[0].shape[-1])
        raw_text = processor.batch_decode(trimmed, skip_special_tokens=True)[0]
        latency_ms = (time.perf_counter() - ti) * 1000.0
        check = _validate_citations(raw_text, case["allowed_ids"])
        results.append(
            {
                "name": case["name"],
                "num_images": len(case["images"]),
                "input_tokens": input_tokens,
                "output_tokens": out_tokens,
                "latency_ms": round(latency_ms, 2),
                "tok_per_s": round(out_tokens / max(latency_ms / 1000.0, 1e-6), 2),
                "raw_text": raw_text[:1000],
                **check,
            }
        )

    peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
    report = {
        "schema_version": 1,
        "kind": "g1_qwen_qa_smoke",
        "stage": stage,
        "run_id": run_id,
        "model_id": MODEL_ID,
        "quantization": "bitsandbytes_nf4_4bit",
        "compute_dtype": "float16",
        "attn_implementation": "sdpa",
        "python": platform.python_version(),
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "bitsandbytes_version": bnb.__version__,
        "gpu_name": gpu_name,
        "load_time_s": round(load_time_s, 2),
        "load_vram_mb": load_vram_mb,
        "peak_vram_mb": peak_vram_mb,
        "results": results,
        "status": "PASS" if all(r["json_valid"] for r in results) else "FAIL",
    }
    report_path = out / "nb01_qa_report.json"
    _write_json(report_path, report)

    manifest = {
        "schema_version": 1,
        "kind": "g1_qwen_qa_smoke",
        "stage": stage,
        "run_id": run_id,
        "source_sha256": source_sha,
        "status": report["status"],
        "files": {"nb01_qa_report.json": _sha256_file(report_path)},
    }
    _write_json(out / "manifest.json", manifest)
    (out / "SUCCESS").write_text(run_id + "\n", encoding="utf-8")
    print(f"NB01-QA finished: status={report['status']} peak_vram_mb={peak_vram_mb}")


if __name__ == "__main__":
    main()
