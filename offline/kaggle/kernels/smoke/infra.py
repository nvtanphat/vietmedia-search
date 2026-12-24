"""Infrastructure-only smoke. No dataset/model downloads or APIs."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path


def run_command(argv):
    if not shutil.which(argv[0]):
        return {"available": False}
    try:
        r = subprocess.run(argv, capture_output=True, text=True, timeout=20)
        return {"available": True, "exit_code": r.returncode, "stdout": r.stdout[:4000], "stderr": r.stderr[:1000]}
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"available": True, "error": type(exc).__name__}


def _collect_smoke_report(run_id: str, expected_device: str, source_sha: str, out: Path) -> dict:
    gpu = run_command(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"])
    ff = run_command(["ffmpeg", "-version"])
    gpu_visible = gpu.get("exit_code") == 0 and bool(gpu.get("stdout", "").strip())
    if expected_device == "t4" and not gpu_visible:
        raise RuntimeError("GPU requested but nvidia-smi did not report GPU")
    if expected_device == "t4" and "T4" not in gpu.get("stdout", "").upper():
        raise RuntimeError("T4 requested; actual GPU differs. Inspect runtime assignment.")
    return {
        "kind": "infrastructure_smoke",
        "not_benchmark": True,
        "run_id": run_id,
        "source_sha256": source_sha,
        "expected_device": expected_device,
        "gpu_visible": gpu_visible,
        "python": platform.python_version(),
        "os": platform.system(),
        "input_directory_exists": Path("/kaggle/input").is_dir(),
        "working_directory_exists": Path("/kaggle/working").is_dir(),
        "free_disk_bytes": shutil.disk_usage(out).free,
        "nvidia_smi": gpu,
        "ffmpeg": ff,
    }


def main():
    run_id, expected_device, source_sha = (
        os.environ["VMS_RUN_ID"],
        os.environ["VMS_DEVICE"],
        os.environ["VMS_SOURCE_SHA256"],
    )
    out = Path(os.environ["VMS_OUTPUT_DIR"])
    out.mkdir(parents=True, exist_ok=True)
    if sys.version_info < (3, 11):  # noqa: UP036  # Keep runtime check on Kaggle images.
        raise RuntimeError("Python 3.11+ required")
    report = _collect_smoke_report(run_id, expected_device, source_sha, out)
    fp = out / "smoke_report.json"
    fp.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    manifest = {
        "schema_version": 1,
        "kind": "infrastructure_smoke",
        "stage": "infra-smoke",
        "run_id": run_id,
        "source_sha256": source_sha,
        "files": {"smoke_report.json": hashlib.sha256(fp.read_bytes()).hexdigest()},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (out / "SUCCESS").write_text(run_id + "\n", encoding="utf-8")
    print("Infrastructure smoke finished; this is NOT an AI benchmark.")


if __name__ == "__main__":
    main()
