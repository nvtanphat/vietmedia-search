"""Environment setup, binary downloads, and subprocess helpers for native E2E."""

from __future__ import annotations

import shutil
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

QDRANT_URL = "https://github.com/qdrant/qdrant/releases/download/v1.12.4/qdrant-x86_64-unknown-linux-musl.tar.gz"
MINIO_URL = "https://github.com/minio/minio/releases/download/RELEASE.2024-12-18T13-15-44Z/minio.linux-amd64.RELEASE.2024-12-18T13-15-44Z"

E2E_PIP_PACKAGES = (
    "transformers>=4.57.0",
    "bitsandbytes>=0.45.0",
    "accelerate>=1.0.0",
    "peft>=0.14.0",
    "sentencepiece",
    "pillow",
    "opencv-python-headless",
    "qwen-vl-utils",
    "easyocr",
    "fastapi",
    "uvicorn",
    "pydantic>=2.7",
    "pydantic-settings",
    "httpx",
    "python-multipart",
    "sqlalchemy>=2.0",
    "alembic",
    "psycopg[binary]",
    "boto3",
    "qdrant-client==1.12.2",
    "celery",
    "redis",
)


def run_cmd(
    cmd: list[str],
    *,
    input_text: str | None = None,
    env: dict[str, str] | None = None,
    cwd: Path | None = None,
    timeout: int = 180,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd, input=input_text, env=env, cwd=str(cwd) if cwd else None, capture_output=True, text=True, timeout=timeout
    )


def wait_http(url: str, timeout_s: float = 60.0) -> bool:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        try:
            with urllib.request.urlopen(url, timeout=3.0) as resp:
                if resp.status < 500:
                    return True
        except Exception:
            time.sleep(0.5)
    return False


def port_open(port: int) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=1.0):
            return True
    except OSError:
        return False


def nvidia_smi_mb() -> tuple[float, float]:
    """Return (used_mb, total_mb) for GPU 0 via nvidia-smi."""
    p = run_cmd(
        ["nvidia-smi", "--id=0", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"], timeout=10
    )
    if p.returncode != 0 or not p.stdout.strip():
        return 0.0, 0.0
    used_s, total_s = [x.strip() for x in p.stdout.strip().splitlines()[0].split(",")[:2]]
    return float(used_s), float(total_s)


def download_binary(target: Path, url: str, label: str, *, tgz: bool = False) -> Path:
    target.mkdir(parents=True, exist_ok=True)
    bin_path = target / label
    if bin_path.is_file():
        return bin_path
    dst = Path("/tmp/qdrant.tgz") if tgz else bin_path
    res = run_cmd(["curl", "-fsSL", "-o", str(dst), url], timeout=120)
    if res.returncode != 0:
        raise RuntimeError(f"{label} download failed: {res.stderr[-300:]}")
    if tgz:
        run_cmd(["tar", "-xzf", str(dst), "-C", str(target)])
    run_cmd(["chmod", "+x", str(bin_path)])
    return bin_path


def install_native_infra_and_deps() -> dict[str, Any]:
    run_cmd(["apt-get", "update", "-qq"], timeout=120)
    r_apt = run_cmd(
        ["bash", "-lc", "DEBIAN_FRONTEND=noninteractive apt-get install -y -qq postgresql redis-server"], timeout=180
    )
    if r_apt.returncode != 0:
        raise RuntimeError(f"apt install postgres/redis failed: {r_apt.stderr[-400:]}")
    pg_ctl = shutil.which("pg_ctl") or str(next(Path("/usr/lib/postgresql").glob("*/bin/pg_ctl")))
    initdb = shutil.which("initdb") or str(next(Path("/usr/lib/postgresql").glob("*/bin/initdb")))
    qdrant_bin = download_binary(Path("/tmp/vms_qdrant"), QDRANT_URL, "qdrant", tgz=True)
    minio_bin = download_binary(Path("/tmp/vms_minio"), MINIO_URL, "minio")
    r_pip = run_cmd([sys.executable, "-m", "pip", "install", "-q", *E2E_PIP_PACKAGES], timeout=300)
    if r_pip.returncode != 0:
        raise RuntimeError(f"pip install failed: {r_pip.stderr[-600:]}")
    run_cmd([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"], timeout=60)
    return {"pg_ctl": pg_ctl, "initdb": initdb, "qdrant_bin": str(qdrant_bin), "minio_bin": str(minio_bin)}
