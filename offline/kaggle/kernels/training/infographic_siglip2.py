"""Thin Kaggle T4 entrypoint for SigLIP-2 infographic retrieval fine-tuning & evaluation.

Modes via env `VMS_INFO_MODE`: smoke | baseline_e0 | mine_ocr | train_e1 | train_e2 | eval_final.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from offline.evaluation.infographic_comparison import run_eval_final
from offline.training.infographic.runner import run_mine_ocr, run_train_or_baseline

SUPPORTED_MODES = ("smoke", "baseline_e0", "mine_ocr", "train_e1", "train_e2", "eval_final")


def _install_deps(*, need_ocr: bool = False, need_qa: bool = False) -> None:
    pkgs = [
        "transformers>=4.57.0" if need_qa else "transformers>=4.49.0",
        "peft>=0.14.0",
        "huggingface_hub>=0.27.0",
        "sentencepiece",
        "pillow",
        "opencv-python-headless",
        "pandas",
        "pyarrow",
    ]
    if need_ocr:
        pkgs.append("easyocr")
    if need_qa:
        pkgs.extend(["bitsandbytes>=0.45.0", "accelerate>=1.0.0", "qwen-vl-utils", "fastapi", "pydantic", "httpx"])
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs], check=True)
    subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"], check=False)


def main() -> None:
    run_id = os.environ["VMS_RUN_ID"]
    stage = os.environ.get("VMS_STAGE", "infographic-retrieval-ft")
    source_sha = os.environ["VMS_SOURCE_SHA256"]
    out = Path(os.environ["VMS_OUTPUT_DIR"])
    out.mkdir(parents=True, exist_ok=True)
    mode = os.environ.get("VMS_INFO_MODE", "smoke").strip().lower()
    if mode not in SUPPORTED_MODES:
        raise ValueError(f"Unsupported VMS_INFO_MODE={mode!r}; expected one of {SUPPORTED_MODES}")
    _install_deps(need_ocr=mode in ("smoke", "mine_ocr", "eval_final"), need_qa=(mode == "eval_final"))
    if mode == "mine_ocr":
        run_mine_ocr(out, run_id, stage, source_sha)
    elif mode == "eval_final":
        run_eval_final(out, run_id, stage, source_sha)
    else:
        run_train_or_baseline(mode, out, run_id, stage, source_sha)


if __name__ == "__main__":
    main()
