"""Native process supervisor for running VietMedia Search services on Kaggle without Docker.

Starts real PostgreSQL 16, Redis, Qdrant v1.12.4, MinIO RELEASE.2024-12-18T13-15-44Z,
uvicorn ai-service (sole GPU owner), uvicorn api (CPU), celery worker-cpu, and celery beat.
"""

from __future__ import annotations

import contextlib
import os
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


class NativeStack:
    """Lifecycle manager for all 7 native VietMedia Search processes."""

    def __init__(self, work_root: Path, log_dir: Path, base_env: dict[str, str]) -> None:
        self.work_root = work_root
        self.log_dir = log_dir
        self.base_env = dict(base_env)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.procs: dict[str, subprocess.Popen[Any]] = {}
        self.pg_ctl = ""

    def install_infra_and_deps(self) -> dict[str, Any]:
        run_cmd(["apt-get", "update", "-qq"], timeout=120)
        r_apt = run_cmd(
            ["bash", "-lc", "DEBIAN_FRONTEND=noninteractive apt-get install -y -qq postgresql redis-server"],
            timeout=180,
        )
        if r_apt.returncode != 0:
            raise RuntimeError(f"apt install postgres/redis failed: {r_apt.stderr[-400:]}")
        self.pg_ctl = shutil.which("pg_ctl") or str(next(Path("/usr/lib/postgresql").glob("*/bin/pg_ctl")))
        self.initdb = shutil.which("initdb") or str(next(Path("/usr/lib/postgresql").glob("*/bin/initdb")))

        qd_dir = Path("/tmp/vms_qdrant")
        qd_dir.mkdir(parents=True, exist_ok=True)
        if not (qd_dir / "qdrant").is_file():
            r_q = run_cmd(["curl", "-fsSL", "-o", "/tmp/qdrant.tgz", QDRANT_URL], timeout=120)
            if r_q.returncode != 0:
                raise RuntimeError(f"Qdrant download failed: {r_q.stderr[-300:]}")
            run_cmd(["tar", "-xzf", "/tmp/qdrant.tgz", "-C", str(qd_dir)])
            run_cmd(["chmod", "+x", str(qd_dir / "qdrant")])

        mn_dir = Path("/tmp/vms_minio")
        mn_dir.mkdir(parents=True, exist_ok=True)
        if not (mn_dir / "minio").is_file():
            r_m = run_cmd(["curl", "-fsSL", "-o", str(mn_dir / "minio"), MINIO_URL], timeout=120)
            if r_m.returncode != 0:
                raise RuntimeError(f"MinIO download failed: {r_m.stderr[-300:]}")
            run_cmd(["chmod", "+x", str(mn_dir / "minio")])

        # Pin qdrant-client==1.12.2 to match server v1.12.4 cleanly.
        pkgs = [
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
        ]
        r_pip = run_cmd([sys.executable, "-m", "pip", "install", "-q", *pkgs], timeout=300)
        if r_pip.returncode != 0:
            raise RuntimeError(f"pip install failed: {r_pip.stderr[-600:]}")
        run_cmd([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"], timeout=60)
        return {"pg_ctl": self.pg_ctl, "qdrant_bin": str(qd_dir / "qdrant"), "minio_bin": str(mn_dir / "minio")}

    def _spawn(
        self, name: str, cmd: list[str], *, env: dict[str, str] | None = None, cwd: Path | None = None
    ) -> subprocess.Popen[Any]:
        lf = (self.log_dir / f"{name}.log").open("w", encoding="utf-8")
        p = subprocess.Popen(cmd, env=env, cwd=str(cwd) if cwd else None, stdout=lf, stderr=subprocess.STDOUT)
        self.procs[name] = p
        return p

    def start_data_stores(self) -> dict[str, bool]:
        # 1. Redis
        self._spawn("redis", ["redis-server", "--port", "6379", "--dir", "/tmp", "--daemonize", "no"])
        time.sleep(1.0)
        redis_ok = "PONG" in run_cmd(["redis-cli", "ping"], timeout=5).stdout

        # 2. PostgreSQL 16
        pg_dir = Path("/tmp/vms_pg")
        if pg_dir.exists():
            shutil.rmtree(pg_dir, ignore_errors=True)
        pg_dir.mkdir(parents=True)
        run_cmd(["chown", "-R", "postgres:postgres", str(pg_dir)])
        r_init = run_cmd(
            ["su", "-s", "/bin/bash", "postgres", "-c", f"{self.initdb} -D /tmp/vms_pg --auth=trust -U postgres"],
            timeout=60,
        )
        if r_init.returncode != 0:
            raise RuntimeError(f"postgres initdb failed: {r_init.stderr[-400:]}")
        r_start = run_cmd(
            [
                "su",
                "-s",
                "/bin/bash",
                "postgres",
                "-c",
                f"{self.pg_ctl} -D /tmp/vms_pg -l /tmp/vms_pg/postgres.log -o '-p 5432 -h 127.0.0.1' start",
            ],
            timeout=30,
        )
        if r_start.returncode != 0:
            raise RuntimeError(f"postgres start failed: {r_start.stderr[-400:]}")
        sql = "CREATE USER vietmedia WITH PASSWORD 'vietmedia' SUPERUSER;\nCREATE DATABASE vietmedia OWNER vietmedia;\n"
        r_sql = run_cmd(
            ["su", "-s", "/bin/bash", "postgres", "-c", "psql -h 127.0.0.1 -U postgres -v ON_ERROR_STOP=1"],
            input_text=sql,
            timeout=20,
        )
        pg_ok = r_sql.returncode == 0 and port_open(5432)

        # 3. Qdrant v1.12.4
        self._spawn("qdrant", ["/tmp/vms_qdrant/qdrant"], cwd=Path("/tmp/vms_qdrant"))
        qdrant_ok = wait_http("http://127.0.0.1:6333/readyz", 30.0)

        # 4. MinIO
        mn_data = Path("/tmp/vms_minio_data")
        mn_data.mkdir(parents=True, exist_ok=True)
        env_m = {
            **os.environ,
            "MINIO_ROOT_USER": self.base_env["VMS_S3_ACCESS_KEY"],
            "MINIO_ROOT_PASSWORD": self.base_env["VMS_S3_SECRET_KEY"],
        }
        self._spawn(
            "minio",
            [
                "/tmp/vms_minio/minio",
                "server",
                str(mn_data),
                "--address",
                "127.0.0.1:9000",
                "--console-address",
                "127.0.0.1:9001",
            ],
            env=env_m,
        )
        minio_ok = wait_http("http://127.0.0.1:9000/minio/health/live", 30.0)
        if minio_ok:
            import boto3

            s3 = boto3.client(
                "s3",
                endpoint_url=self.base_env["VMS_S3_ENDPOINT_URL"],
                aws_access_key_id=self.base_env["VMS_S3_ACCESS_KEY"],
                aws_secret_access_key=self.base_env["VMS_S3_SECRET_KEY"],
                region_name="us-east-1",
            )
            s3.create_bucket(Bucket=self.base_env["VMS_S3_BUCKET"])
        return {"redis": redis_ok, "postgres": pg_ok, "qdrant": qdrant_ok, "minio": minio_ok}

    def run_migrations(self) -> bool:
        r = run_cmd(
            ["alembic", "-c", "apps/api/migrations/alembic.ini", "upgrade", "head"],
            env=self.base_env,
            cwd=self.work_root,
            timeout=60,
        )
        if r.returncode != 0:
            raise RuntimeError(f"Alembic migration failed: {r.stderr[-500:]}")
        return True

    def start_ai_service(self) -> bool:
        env = {
            **self.base_env,
            "CUDA_VISIBLE_DEVICES": "0",
            "VMS_AI_ENABLE_LOCAL_LOAD": "true",
            "VMS_AI_VERIFY_ADAPTER_FILES": "true",
            "VMS_AI_PRELOAD_MODELS": "true",
        }
        self._spawn(
            "ai_service",
            [
                sys.executable,
                "-m",
                "uvicorn",
                "src.vietmedia.serving.app:get_serving_app",
                "--factory",
                "--host",
                "127.0.0.1",
                "--port",
                "8100",
            ],
            env=env,
            cwd=self.work_root,
        )
        return wait_http("http://127.0.0.1:8100/health/live", 420.0)

    def start_api(self) -> bool:
        env = {
            **self.base_env,
            "CUDA_VISIBLE_DEVICES": "",
            "VMS_AI_ENABLE_LOCAL_LOAD": "false",
            "VMS_AI_SERVICE_URL": "http://127.0.0.1:8100",
        }
        self._spawn(
            "api",
            [
                sys.executable,
                "-m",
                "uvicorn",
                "apps.api.main:get_app",
                "--factory",
                "--host",
                "127.0.0.1",
                "--port",
                "8000",
            ],
            env=env,
            cwd=self.work_root,
        )
        return wait_http("http://127.0.0.1:8000/health/live", 45.0)

    def start_worker_and_beat(self) -> None:
        env = {
            **self.base_env,
            "CUDA_VISIBLE_DEVICES": "",
            "VMS_AI_ENABLE_LOCAL_LOAD": "false",
            "VMS_AI_SERVICE_URL": "http://127.0.0.1:8100",
        }
        self._spawn(
            "worker_cpu",
            [
                sys.executable,
                "-m",
                "celery",
                "-A",
                "apps.worker.celery_app:celery_app",
                "worker",
                "-Q",
                "cpu",
                "--concurrency=1",
                "--loglevel=INFO",
            ],
            env=env,
            cwd=self.work_root,
        )
        self._spawn(
            "beat",
            [
                sys.executable,
                "-m",
                "celery",
                "-A",
                "apps.worker.celery_app:celery_app",
                "beat",
                "--loglevel=INFO",
                "-s",
                "/tmp/celerybeat-schedule",
            ],
            env=env,
            cwd=self.work_root,
        )
        time.sleep(3.0)

    def stop_process(self, name: str, timeout_s: float = 10.0) -> None:
        p = self.procs.pop(name, None)
        if p is None:
            return
        try:
            p.terminate()
            p.wait(timeout=timeout_s)
        except (OSError, subprocess.TimeoutExpired):
            try:
                p.kill()
                p.wait(timeout=3.0)
            except (OSError, subprocess.TimeoutExpired) as exc:
                print(f"[native] failed to reap process {name}: {exc}", flush=True)

    def restart_api(self) -> bool:
        self.stop_process("api")
        time.sleep(1.0)
        return self.start_api()

    def stop_all(self) -> None:
        for name in ("beat", "worker_cpu", "api", "ai_service", "minio", "qdrant", "redis"):
            self.stop_process(name)
        if self.pg_ctl:
            run_cmd(
                ["su", "-s", "/bin/bash", "postgres", "-c", f"{self.pg_ctl} -D /tmp/vms_pg -m immediate stop"],
                timeout=15,
            )
        pg_log = Path("/tmp/vms_pg/postgres.log")
        if pg_log.is_file():
            with contextlib.suppress(OSError):
                shutil.copy2(pg_log, self.log_dir / "postgres.log")
