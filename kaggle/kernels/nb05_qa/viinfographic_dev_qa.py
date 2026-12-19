"""NB05-QA — G3 ViInfographicVQA Dev Evaluation (Qwen/Qwen3-VL-8B-Instruct, 4-bit NF4, FP16).

Evaluates on a deterministic TRAIN-derived dev subset (never touches frozen test):
- 10 single-image QA items + 10 multi-image QA items
Measures: ANLS, Token-F1, JSON validity, citation grounding rate, latency, peak VRAM.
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
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

MODEL_ID = "Qwen/Qwen3-VL-8B-Instruct"
_JSON_BLOCK_RE = re.compile(r"\{.*\}", re.DOTALL)
_PUNCT_RE = re.compile(r"[^\w\s]", re.UNICODE)
_WS_RE = re.compile(r"\s+")


def _sha256_file(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _norm_vi(text: str) -> str:
    nfc = unicodedata.normalize("NFC", text).lower()
    return _WS_RE.sub(" ", _PUNCT_RE.sub(" ", nfc)).strip()


def _lev(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a or not b:
        return max(len(a), len(b))
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i] + [0] * len(b)
        for j, cb in enumerate(b, start=1):
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + (0 if ca == cb else 1))
        prev = curr
    return prev[-1]


def _anls(pred: str, gt: str, thr: float = 0.5) -> float:
    p, g = _norm_vi(pred), _norm_vi(gt)
    if not p and not g:
        return 1.0
    if not p or not g:
        return 0.0
    sim = 1.0 - _lev(p, g) / max(len(p), len(g))
    return round(sim if sim >= thr else 0.0, 6)


def _f1(pred: str, gt: str) -> float:
    pt, gt_t = _norm_vi(pred).split(), _norm_vi(gt).split()
    if not pt and not gt_t:
        return 1.0
    if not pt or not gt_t:
        return 0.0
    common = sum((Counter(pt) & Counter(gt_t)).values())
    if common == 0:
        return 0.0
    return round(2 * common / (len(pt) + len(gt_t)), 6)


def _find_dataset_root() -> Path:
    base = Path("/kaggle/input")
    if base.is_dir():
        for cand in base.rglob("dev_qa.json"):
            if (cand.parent / "images").is_dir():
                return cand.parent
    raise FileNotFoundError("Could not find dev_qa.json + images/ under /kaggle/input")


def _resize_image(img, max_side: int = 768):
    w, h = img.size
    if max(w, h) <= max_side:
        return img
    scale = max_side / max(w, h)
    return img.resize((max(1, int(w * scale)), max(1, int(h * scale))))


def main() -> None:
    run_id = os.environ["VMS_RUN_ID"]
    stage = os.environ.get("VMS_STAGE", "nb05-qa")
    source_sha = os.environ["VMS_SOURCE_SHA256"]
    out = Path(os.environ["VMS_OUTPUT_DIR"])
    out.mkdir(parents=True, exist_ok=True)

    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers>=4.57.0", "bitsandbytes>=0.45.0", "accelerate>=1.0.0", "pillow", "qwen-vl-utils"], check=True)
    import torch
    import transformers
    import bitsandbytes as bnb
    from PIL import Image
    from transformers import AutoProcessor, BitsAndBytesConfig, Qwen3VLForConditionalGeneration

    if not torch.cuda.is_available():
        raise RuntimeError("NB05-QA requires CUDA GPU")

    data_root = _find_dataset_root()
    items = json.loads((data_root / "dev_qa.json").read_text(encoding="utf-8"))

    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    t_l0 = time.perf_counter()
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        MODEL_ID,
        quantization_config=bnb_cfg,
        torch_dtype=torch.float16,
        attn_implementation="sdpa",
        device_map="auto",
    )
    model.eval()
    load_s = time.perf_counter() - t_l0

    preds = []
    for item in items:
        img_refs = item["image_paths"]
        allowed = [f"ev_{i}" for i in range(len(img_refs))]
        images = [_resize_image(Image.open(data_root / ref).convert("RGB"), max_side=768) for ref in img_refs]
        prompt = (
            "Chỉ trả về JSON: {\"status\":\"answered\"|\"insufficient_evidence\","
            "\"answer_vi\":\"câu trả lời ngắn gọn\",\"claims\":[{\"text_vi\":\"...\",\"evidence_ids\":[\"ev_0\"]}]}.\n"
            f"Bằng chứng hợp lệ: {', '.join(allowed)}.\n"
            f"Câu hỏi: {item['question']}"
        )
        content: list[dict[str, Any]] = [{"type": "image", "image": im} for im in images]
        content.append({"type": "text", "text": prompt})
        messages = [{"role": "user", "content": content}]

        t0 = time.perf_counter()
        inputs = processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt")
        inputs = {k: v.to(model.device) if hasattr(v, "to") else v for k, v in inputs.items()}
        with torch.inference_mode():
            gen = model.generate(**inputs, max_new_tokens=160, do_sample=False)
        trimmed = [o[len(i):] for i, o in zip(inputs["input_ids"], gen)]
        raw_text = processor.batch_decode(trimmed, skip_special_tokens=True)[0]
        latency_ms = (time.perf_counter() - t0) * 1000.0

        m = _JSON_BLOCK_RE.search(raw_text)
        json_valid = False
        pred_ans = ""
        cited_ok = False
        if m:
            try:
                payload = json.loads(m.group(0))
                json_valid = True
                pred_ans = str(payload.get("answer_vi", "")).strip()
                cids = [eid for c in payload.get("claims", []) if isinstance(c, dict) for eid in c.get("evidence_ids", [])]
                cited_ok = bool(cids) and all(eid in set(allowed) for eid in cids)
            except json.JSONDecodeError:
                pass
        gt = str(item["answer"]).strip()
        preds.append(
            {
                "question_id": item["question_id"],
                "kind": item["kind"],
                "question": item["question"],
                "ground_truth": gt,
                "pred_answer": pred_ans,
                "anls": _anls(pred_ans, gt),
                "token_f1": _f1(pred_ans, gt),
                "json_valid": json_valid,
                "citation_grounded": cited_ok,
                "latency_ms": round(latency_ms, 2),
                "raw_text": raw_text[:600],
            }
        )

    def _agg(sub):
        n = max(len(sub), 1)
        return {
            "count": len(sub),
            "ANLS": round(sum(r["anls"] for r in sub) / n, 4),
            "Token_F1": round(sum(r["token_f1"] for r in sub) / n, 4),
            "json_valid_rate": round(sum(r["json_valid"] for r in sub) / n, 4),
            "citation_grounded_rate": round(sum(r["citation_grounded"] for r in sub) / n, 4),
            "avg_latency_ms": round(sum(r["latency_ms"] for r in sub) / n, 1),
        }

    report = {
        "schema_version": 1,
        "kind": "g3_nb05_qa_dev",
        "stage": stage,
        "run_id": run_id,
        "model_id": MODEL_ID,
        "gpu_name": torch.cuda.get_device_name(0),
        "transformers_version": transformers.__version__,
        "bitsandbytes_version": bnb.__version__,
        "load_time_s": round(load_s, 2),
        "peak_vram_mb": round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1),
        "overall": _agg(preds),
        "single": _agg([r for r in preds if r["kind"] == "single"]),
        "multi": _agg([r for r in preds if r["kind"] == "multi"]),
        "predictions": preds,
    }
    _write_json(out / "qa_dev_report.json", report)
    manifest = {
        "schema_version": 1,
        "kind": "g3_nb05_qa_dev",
        "stage": stage,
        "run_id": run_id,
        "source_sha256": source_sha,
        "files": {"qa_dev_report.json": _sha256_file(out / "qa_dev_report.json")},
    }
    _write_json(out / "manifest.json", manifest)
    (out / "SUCCESS").write_text(run_id + "\n", encoding="utf-8")
    print(f"NB05-QA finished: overall={report['overall']}")


if __name__ == "__main__":
    main()
