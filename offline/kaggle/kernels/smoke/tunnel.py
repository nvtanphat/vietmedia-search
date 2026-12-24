"""Kaggle T4 entrypoint that runs `ai-service` behind a Cloudflared HTTPS tunnel for live demo."""

from __future__ import annotations

import os
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

from offline.evaluation import write_json
from offline.evaluation.validation.common import find_input_file

_CLOUDFLARED_URL = "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64"
_TRYCF_RE = re.compile(r"https://[a-z0-9-]+\.trycloudflare\.com")


def _install_serving_deps() -> None:
    pkgs = [
        "transformers>=4.57.0",
        "bitsandbytes>=0.45.0",
        "accelerate>=1.0.0",
        "peft>=0.14.0",
        "sentencepiece",
        "pillow",
        "opencv-python-headless",
        "qwen-vl-utils",
        "fastapi",
        "uvicorn[standard]",
        "pydantic",
        "httpx",
        "easyocr",
    ]
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs], check=True)
    subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"], check=False)


def _wait_ai_ready(port: int, timeout_s: float = 360.0) -> None:
    deadline = time.monotonic() + timeout_s
    url = f"http://127.0.0.1:{port}/health/ready"
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=5) as resp:
                if resp.status == 200:
                    return
        except Exception:
            pass
        time.sleep(2.0)
    raise TimeoutError(f"ai-service did not become ready within {timeout_s}s")


def _start_cloudflared(port: int, log_path: Path) -> tuple[subprocess.Popen[str], str]:
    bin_path = Path("/tmp/cloudflared")
    if not bin_path.exists():
        urllib.request.urlretrieve(_CLOUDFLARED_URL, bin_path)
        bin_path.chmod(0o755)
    log_fp = log_path.open("w", encoding="utf-8")
    proc = subprocess.Popen(
        [str(bin_path), "tunnel", "--no-autoupdate", "--url", f"http://127.0.0.1:{port}"],
        stdout=log_fp,
        stderr=subprocess.STDOUT,
        text=True,
    )
    deadline = time.monotonic() + 60.0
    while time.monotonic() < deadline:
        txt = log_path.read_text(encoding="utf-8", errors="ignore")
        m = _TRYCF_RE.search(txt)
        if m:
            return proc, m.group(0)
        if proc.poll() is not None:
            raise RuntimeError(f"cloudflared exited early ({proc.returncode}): {txt[-400:]}")
        time.sleep(1.0)
    raise TimeoutError("Timed out waiting for trycloudflare.com URL")


def _build_ai_env(core_dir: Path, lock_path: Path, token: str) -> dict[str, str]:
    return {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": "0",
        "PYTHONPATH": str(core_dir),
        "VMS_RELEASE_LOCK_PATH": str(lock_path),
        "VMS_RUNTIME_POLICY_PATH": str(core_dir / "configs" / "releases" / "runtime_policy.json"),
        "VMS_RELEASE_BASE_DIR": str(lock_path.parent),
        "VMS_AI_DEVICE": "cuda",
        "VMS_AI_ENABLE_LOCAL_LOAD": "true",
        "VMS_AI_VERIFY_ADAPTER_FILES": "true",
        "VMS_AI_PRELOAD_MODELS": "true",
        "VMS_AI_GPU_CONCURRENCY": "1",
        "VMS_AI_QUEUE_MAX_SIZE": "8",
        "VMS_AI_INFERENCE_TIMEOUT_S": "90",
        "VMS_AI_SERVICE_TOKEN": token,
    }


def _serve_loop(ai_proc: subprocess.Popen[bytes], cf_proc: subprocess.Popen[str], duration_s: float) -> None:
    end_at = time.monotonic() + duration_s
    while time.monotonic() < end_at:
        if ai_proc.poll() is not None or cf_proc.poll() is not None:
            raise RuntimeError(f"Process exited unexpectedly: ai={ai_proc.poll()} cf={cf_proc.poll()}")
        time.sleep(10.0)


def _start_ai_server(
    core_dir: Path, lock_path: Path, out_dir: Path, port: int, token: str
) -> tuple[subprocess.Popen[bytes], Any]:
    ai_log = (out_dir / "ai_service.log").open("wb")
    cmd = [
        sys.executable,
        "-m",
        "uvicorn",
        "src.vietmedia.serving.app:get_serving_app",
        "--factory",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
    ]
    proc = subprocess.Popen(
        cmd, cwd=str(core_dir), env=_build_ai_env(core_dir, lock_path, token), stdout=ai_log, stderr=subprocess.STDOUT
    )
    return proc, ai_log


def main() -> None:
    token = os.environ.get("VMS_AI_SERVICE_TOKEN", "").strip()
    if len(token) < 16:
        raise ValueError("VMS_AI_SERVICE_TOKEN (>= 16 chars) is required before opening a public tunnel")
    _install_serving_deps()
    core_dir, out_dir = Path(os.environ["VMS_CORE_DIR"]), Path(os.environ["VMS_OUTPUT_DIR"])
    out_dir.mkdir(parents=True, exist_ok=True)
    lock_path = find_input_file("release_lock.json", "vms-g4-locked-adapters-private")
    port, duration_s = (
        int(os.environ.get("VMS_AI_PORT", "8100")),
        float(os.environ.get("VMS_TUNNEL_DURATION_S", "3600")),
    )
    ai_proc, ai_log = _start_ai_server(core_dir, lock_path, out_dir, port, token)
    cf_proc: subprocess.Popen[str] | None = None
    try:
        _wait_ai_ready(port)
        cf_proc, tunnel_url = _start_cloudflared(port, out_dir / "cloudflared.log")
        print(f"VMS_AI_TUNNEL_URL={tunnel_url}", flush=True)
        write_json(out_dir / "tunnel_info.json", {"tunnel_url": tunnel_url, "duration_s": duration_s})
        (out_dir / "SUCCESS").write_text(f"{tunnel_url}\n", encoding="utf-8")
        _serve_loop(ai_proc, cf_proc, duration_s)
    finally:
        if cf_proc is not None:
            cf_proc.terminate()
        ai_proc.terminate()
        ai_log.close()


if __name__ == "__main__":
    main()
