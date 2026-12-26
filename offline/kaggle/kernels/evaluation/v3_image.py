"""Thin Kaggle T4 entrypoint for GATE V3-2 image region & I2I ablation."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from offline.evaluation.v3.image_ablation import run_v3_image_ablation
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
            "gdown",
            "huggingface_hub",
        ],
        check=True,
    )
    out = Path(os.environ["VMS_OUTPUT_DIR"])
    lock_path = find_input_file("release_lock.json", "vms-g4-locked-adapters-private")
    max_imgs = int(os.environ.get("VMS_MAX_IMAGES", "300"))
    rep = run_v3_image_ablation(lock_path, lock_path.parent, out, max_images=max_imgs)
    print(
        json.dumps({"gate": rep["gate"], "modes": rep["modes"], "i2i": rep["crop_i2i_retrieval"]}, ensure_ascii=False)
    )


if __name__ == "__main__":
    main()
