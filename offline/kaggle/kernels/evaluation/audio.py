"""Thin Kaggle T4 entrypoint for GATE V3-4 Vietnamese ASR & LAION-CLAP benchmark."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from offline.evaluation.multimodal.audio_benchmark import run_v3_audio_benchmark


def main() -> None:
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-q",
            "faster-whisper",
            "transformers>=4.57.0",
            "datasets",
            "soundfile",
            "librosa",
        ],
        check=True,
    )
    out = Path(os.environ["VMS_OUTPUT_DIR"])
    max_asr = int(os.environ.get("VMS_MAX_ASR_SAMPLES", "100"))
    max_clap = int(os.environ.get("VMS_MAX_CLAP_CLIPS", "200"))
    rep = run_v3_audio_benchmark(out, max_asr_samples=max_asr, max_clap_clips=max_clap)
    print(
        json.dumps(
            {
                "gate": rep["gate"],
                "edge_cases": rep["edge_cases"],
                "asr": rep["asr_benchmark"],
                "clap": rep["clap_benchmark"],
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
