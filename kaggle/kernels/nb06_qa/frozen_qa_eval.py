"""NB06-QA — Thin Kaggle orchestrator for LOCKED G4 frozen QA evaluation.

ENFORCES release_lock.json with require_locked=True and loads the EXACT
selected model mode (base or checksum-verified qlora) via Qwen3VLAdapter.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

from src.vietmedia.configuration import ReleaseLock
from src.vietmedia.eval.qa_metrics import compute_anls, compute_exact_match, compute_token_f1
from src.vietmedia.qa import Qwen3VLAdapter, run_qa_s


def _sha256_file(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main() -> None:
    run_id = os.environ["VMS_RUN_ID"]
    stage = os.environ.get("VMS_STAGE", "nb06-qa")
    source_sha = os.environ["VMS_SOURCE_SHA256"]
    out = Path(os.environ["VMS_OUTPUT_DIR"])
    out.mkdir(parents=True, exist_ok=True)

    lock_path = Path(os.environ["VMS_RELEASE_LOCK_PATH"])
    lock = ReleaseLock.from_file(lock_path)
    lock.validate(require_locked=True, verify_adapter_files=True, base_dir=lock_path.parent)

    data_root = Path(os.environ["VMS_VQA_TEST_ROOT"])
    items = json.loads((data_root / "frozen_qa.json").read_text(encoding="utf-8"))

    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers>=4.57.0", "bitsandbytes>=0.45.0", "accelerate>=1.0.0", "pillow", "qwen-vl-utils", "peft"], check=True)
    from PIL import Image

    adapter = Qwen3VLAdapter(lock.qa)
    adapter.load(base_dir=lock_path.parent)

    preds = []
    for item in items:
        img_refs = list(item["image_paths"])
        imgs = [Image.open(data_root / p).convert("RGB") for p in img_refs]
        resp = run_qa_s(
            adapter,
            question_vi=item["question"],
            images=imgs,
            image_ids=img_refs,
            annotated_relevant_sources=set(img_refs),
        )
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
        "kind": "g4_nb06_qa_frozen_test",
        "stage": stage,
        "run_id": run_id,
        "release_id": lock.release_id,
        "config_hash": lock.config_hash(),
        "qa_mode": lock.qa.mode,
        "loaded_adapter_sha256": adapter.loaded_adapter_sha256,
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
    rp = out / "frozen_qa_report.json"
    _write_json(rp, report)
    _write_json(
        out / "manifest.json",
        {"schema_version": 1, "kind": "g4_nb06_qa_frozen_test", "stage": stage, "run_id": run_id,
         "release_id": lock.release_id, "config_hash": lock.config_hash(),
         "source_sha256": source_sha, "files": {"frozen_qa_report.json": _sha256_file(rp)}},
    )
    (out / "SUCCESS").write_text(run_id + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
