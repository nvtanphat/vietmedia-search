"""Thin Kaggle T4 entrypoint for GATE V3-5 grounded multimodal QA ablation."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from offline.evaluation.multimodal.qa_rag_ablation import run_v3_qa_rag_ablation
from offline.evaluation.validation import find_input_file


def main() -> None:
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-q",
            "transformers>=4.57.0",
            "bitsandbytes>=0.45.0",
            "peft>=0.14.0",
            "accelerate>=1.0.0",
            "pillow",
            "qwen-vl-utils",
        ],
        check=True,
    )
    out = Path(os.environ["VMS_OUTPUT_DIR"])
    lock_path = find_input_file("release_lock.json", "vms-g4-locked-adapters-private")
    eval_env = os.environ.get("VMS_EVAL_JSONL", "").strip()
    img_env = os.environ.get("VMS_IMAGE_ROOT", "").strip()
    rep = run_v3_qa_rag_ablation(
        lock_path,
        lock_path.parent,
        out,
        Path(eval_env) if eval_env else None,
        image_root=Path(img_env) if img_env else None,
    )
    print(
        json.dumps(
            {
                "gate": rep["gate"],
                "status": rep["status"],
                "before": rep.get("before_v21_baseline"),
                "after": rep.get("after_v3_candidate"),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
