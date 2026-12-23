"""G3 — Thin Kaggle orchestrator for ViInfographicVQA dev evaluation (uses offline.evaluation.qa_eval)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from offline.evaluation import evaluate_qa_with_adapter, normalize_qa_items, write_eval_manifest, write_json
from src.vietmedia.config import QAConfig
from src.vietmedia.qa import Qwen3VLAdapter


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
    stage = os.environ.get("VMS_STAGE", "qa-dev")
    source_sha = os.environ["VMS_SOURCE_SHA256"]
    out = Path(os.environ["VMS_OUTPUT_DIR"])
    out.mkdir(parents=True, exist_ok=True)

    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-q",
            "transformers>=4.57.0",
            "bitsandbytes>=0.45.0",
            "accelerate>=1.0.0",
            "pillow",
            "qwen-vl-utils",
        ],
        check=True,
    )
    data_root = _find_root()
    items = normalize_qa_items(json.loads((data_root / "dev_qa.json").read_text(encoding="utf-8")))

    adapter = Qwen3VLAdapter(QAConfig(max_new_tokens=160))
    adapter.load()
    summary, preds = evaluate_qa_with_adapter(adapter, items, data_root)

    rp = out / "qa_dev_report.json"
    write_json(
        rp,
        {
            "schema_version": 2,
            "kind": "g3_nb05_qa_dev",
            "stage": stage,
            "run_id": run_id,
            "core_sha256": os.environ.get("VMS_CORE_SHA256"),
            **summary,
            "predictions": preds,
        },
    )
    write_eval_manifest(
        out, kind="g3_nb05_qa_dev", stage=stage, run_id=run_id, source_sha256=source_sha, file_paths=[rp]
    )


if __name__ == "__main__":
    main()
