"""Thin Kaggle T4 entrypoint for GATE V3-2 image region & I2I ablation."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from offline.evaluation.multimodal.image_ablation import run_v3_image_ablation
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
    max_dev = int(os.environ.get("VMS_MAX_DEV_IMAGES", "300"))
    max_test = int(os.environ.get("VMS_MAX_TEST_IMAGES", "500"))
    rep = run_v3_image_ablation(lock_path, lock_path.parent, out, max_dev_images=max_dev, max_test_images=max_test)
    print(
        json.dumps(
            {
                "gate": rep["gate"],
                "selected": rep["selected_mode_from_dev"],
                "dev": rep["dev_ablation"]["t2i_modes"],
                "test": rep["frozen_test"]["t2i_modes"],
                "i2i": rep["frozen_test"].get("crop_i2i_retrieval"),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
