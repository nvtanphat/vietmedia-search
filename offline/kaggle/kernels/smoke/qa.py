"""NB01-QA — Thin Kaggle orchestrator for Qwen3-VL-8B smoke (uses src.vietmedia)."""

from __future__ import annotations

import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

from offline.evaluation import write_eval_manifest, write_json
from src.vietmedia.config import QAConfig
from src.vietmedia.qa import Qwen3VLAdapter, run_qa_s


def _make_fixture(title: str, lines: list[str]):
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (768, 512), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.rectangle([20, 20, 748, 90], fill=(30, 64, 175))
    draw.text((40, 45), title, fill=(255, 255, 255))
    y = 130
    for line in lines:
        draw.text((40, y), line, fill=(20, 20, 20))
        y += 55
    return img


def _run_qa_smoke_cases(adapter: Qwen3VLAdapter) -> list[dict]:
    img1 = _make_fixture("BAO CAO 2025", ["Tong doanh thu: 120 ty VND", "Tang truong: 15%"])
    img2 = _make_fixture("CHI PHI 2025", ["Chi phi van hanh: 45 ty VND", "Loi nhuan: 75 ty VND"])
    cases = [
        ("single_image_ocr_vi", "Tổng doanh thu năm 2025 trong ảnh là bao nhiêu?", [img1], ["fixture_1.png"]),
        (
            "multi_image_reasoning_vi",
            "So sánh tổng doanh thu và chi phí vận hành năm 2025.",
            [img1, img2],
            ["fixture_1.png", "fixture_2.png"],
        ),
        (
            "insufficient_evidence_refusal",
            "Số lượng nhân viên tại chi nhánh Đà Nẵng năm 2020 là bao nhiêu?",
            [img1],
            ["fixture_1.png"],
        ),
    ]
    results = []
    for name, q, imgs, ids in cases:
        resp = run_qa_s(adapter, q, imgs, ids)
        results.append(
            {
                "name": name,
                "status": resp.status,
                "answer_vi": resp.answer_vi,
                "cited_evidence_ids": resp.cited_evidence_ids,
                "invalid_evidence_ids": resp.invalid_evidence_ids,
                "validation_error": resp.validation_error,
                "latency_ms": round(resp.latency_ms, 2),
            }
        )
    return results


def _write_qa_smoke_outputs(
    out: Path,
    run_id: str,
    stage: str,
    source_sha: str,
    adapter: Qwen3VLAdapter,
    results: list[dict[str, Any]],
    torch_mod: Any,
) -> None:
    report = {
        "schema_version": 1,
        "kind": "g1_qwen_qa_smoke",
        "stage": stage,
        "run_id": run_id,
        "core_sha256": os.environ.get("VMS_CORE_SHA256"),
        "python": platform.python_version(),
        "gpu_name": torch_mod.cuda.get_device_name(0),
        "load_time_s": round(adapter.load_time_s, 2),
        "peak_vram_mb": round(torch_mod.cuda.max_memory_allocated() / (1024 * 1024), 1),
        "results": results,
        "status": "PASS" if all(r["status"] != "invalid_output" for r in results) else "FAIL",
    }
    rp = out / "nb01_qa_report.json"
    write_json(rp, report)
    write_eval_manifest(
        out,
        kind="g1_qwen_qa_smoke",
        stage=stage,
        run_id=run_id,
        source_sha256=source_sha,
        file_paths=[rp],
        extra_meta={"core_sha256": os.environ.get("VMS_CORE_SHA256")},
    )


def main() -> None:
    run_id, stage, source_sha = (
        os.environ["VMS_RUN_ID"],
        os.environ.get("VMS_STAGE", "nb01-qa"),
        os.environ["VMS_SOURCE_SHA256"],
    )
    out = Path(os.environ["VMS_OUTPUT_DIR"])
    out.mkdir(parents=True, exist_ok=True)
    pkgs = ("transformers>=4.57.0", "bitsandbytes>=0.45.0", "accelerate>=1.0.0", "pillow", "qwen-vl-utils")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs], check=True)
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("NB01-QA requires CUDA GPU (NVIDIA T4)")
    adapter = Qwen3VLAdapter(QAConfig(max_new_tokens=200))
    adapter.load()
    _write_qa_smoke_outputs(out, run_id, stage, source_sha, adapter, _run_qa_smoke_cases(adapter), torch)


if __name__ == "__main__":
    main()
