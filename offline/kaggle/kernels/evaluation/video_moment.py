"""Thin Kaggle T4 entrypoint for GATE V3-3 video moment retrieval & MSVD-Vi regression."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from offline.evaluation.multimodal.video_moment_ablation import run_v3_video_ablation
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
            "peft>=0.14.0",
            "pillow",
            "opencv-python-headless",
            "huggingface_hub",
        ],
        check=True,
    )
    out = Path(os.environ["VMS_OUTPUT_DIR"])
    lock_path = find_input_file("release_lock.json", "vms-g4-locked-adapters-private")
    max_vids = int(os.environ.get("VMS_MAX_VIDEOS", "80"))
    rep = run_v3_video_ablation(lock_path, lock_path.parent, out, max_videos=max_vids)
    print(
        json.dumps(
            {"gate": rep["gate"], "msvd": rep["msvd_vi_clip_regression"], "moment": rep["moment_retrieval_ablation"]},
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
