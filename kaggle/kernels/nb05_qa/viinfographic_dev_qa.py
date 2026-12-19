"""NB05-QA — Thin Kaggle orchestrator for ViInfographicVQA dev (uses src.vietmedia)."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

from src.vietmedia.configuration import QAConfig
from src.vietmedia.eval.qa_metrics import compute_anls, compute_exact_match, compute_token_f1
from src.vietmedia.qa import Qwen3VLAdapter, run_qa_s


def _sha256_file(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _find_root() -> Path:
    explicit = os.environ.get("VMS_VQA_DEV_ROOT")
    if explicit:
        return Path(explicit)
    for cand in Path("/kaggle/input").rglob("dev_qa.json"):
        if (cand.parent / "images").is_dir():
            return cand.parent
    raise FileNotFoundError("Set VMS_VQA_DEV_ROOT or mount ViInfographicVQA dev dataset")


def main() -> None:
    run_id = os.environ["VMS_RUN_ID"]
    stage = os.environ.get("VMS_STAGE", "nb05-qa")
    source_sha = os.environ["VMS_SOURCE_SHA256"]
    out = Path(os.environ["VMS_OUTPUT_DIR"])
    out.mkdir(parents=True, exist_ok=True)

    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers>=4.57.0", "bitsandbytes>=0.45.0", "accelerate>=1.0.0", "pillow", "qwen-vl-utils"], check=True)
    from PIL import Image

    data_root = _find_root()
    items = json.loads((data_root / "dev_qa.json").read_text(encoding="utf-8"))

    adapter = Qwen3VLAdapter(QAConfig(max_new_tokens=160))
    adapter.load()

    preds = []
    for item in items:
        img_refs = list(item["image_paths"])
        imgs = [Image.open(data_root / p).convert("RGB") for p in img_refs]
        resp = run_qa_s(adapter, item["question"], imgs, img_refs, annotated_relevant_sources=set(img_refs))
        gt = str(item["answer"]).strip()
        audit = resp.grounding_audit
        preds.append(
            {
                "question_id": item["question_id"],
                "kind": item["kind"],
                "status": resp.status,
                "ground_truth": gt,
                "pred_answer": resp.answer_vi,
                "anls": compute_anls(resp.answer_vi, gt),
                "token_f1": compute_token_f1(resp.answer_vi, gt),
                "exact_match": compute_exact_match(resp.answer_vi, gt),
                "citation_reference_valid": bool(audit.citation_reference_valid) if audit else False,
                "citation_complete": bool(audit.citation_complete) if audit else False,
                "source_correct": audit.source_correct if audit else None,
                "semantic_claim_support_status": audit.semantic_claim_support_status if audit else "unannotated_not_evaluated",
                "validation_error": resp.validation_error,
                "latency_ms": round(resp.latency_ms, 2),
            }
        )

    n = max(len(preds), 1)
    report = {
        "schema_version": 1,
        "kind": "g3_nb05_qa_dev",
        "stage": stage,
        "run_id": run_id,
        "core_sha256": os.environ.get("VMS_CORE_SHA256"),
        "overall": {
            "count": len(preds),
            "ANLS": round(sum(r["anls"] for r in preds) / n, 4),
            "Token_F1": round(sum(r["token_f1"] for r in preds) / n, 4),
            "Exact_Match": round(sum(r["exact_match"] for r in preds) / n, 4),
            "citation_reference_validity": round(sum(r["citation_reference_valid"] for r in preds) / n, 4),
            "invalid_output_count": sum(r["status"] == "invalid_output" for r in preds),
        },
        "predictions": preds,
    }
    rp = out / "qa_dev_report.json"
    _write_json(rp, report)
    _write_json(
        out / "manifest.json",
        {"schema_version": 1, "kind": "g3_nb05_qa_dev", "stage": stage, "run_id": run_id,
         "source_sha256": source_sha, "files": {"qa_dev_report.json": _sha256_file(rp)}},
    )
    (out / "SUCCESS").write_text(run_id + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
