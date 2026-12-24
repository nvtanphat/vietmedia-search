"""Thin Kaggle entrypoint for full native Production E2E (NO Docker, ZERO mocks).

Launches real PostgreSQL 16, Redis, Qdrant v1.12.4, MinIO, uvicorn ai-service (sole GPU owner),
uvicorn api (CPU), celery worker-cpu, and celery beat, delegating journeys/ANN/stress to
`offline/evaluation/validation/e2e_journeys.py`.
"""

from __future__ import annotations

import os
import shutil
import time
import zipfile
from pathlib import Path
from typing import Any

from offline.evaluation import sha256_file, write_json, write_jsonl
from offline.evaluation.validation.common import aggregate_gate_status, find_input_file, gate
from offline.evaluation.validation.e2e import (
    NativeStack,
    nvidia_smi_mb,
    run_core_journeys,
    run_live_ann_recall,
    run_mixed_stress,
)
from offline.evaluation.validation.e2e.native_gates import build_e2e_ai_and_perf_gates


def _write_manifest(
    out: Path, run_id: str, stage: str, source_sha: str, files: list[Path], extra: dict[str, Any]
) -> None:
    fmap = {fp.relative_to(out).as_posix(): sha256_file(fp) for fp in files if fp.is_file()}
    write_json(
        out / "manifest.json",
        {
            "schema_version": 2,
            "kind": "native_production_e2e",
            "stage": stage,
            "run_id": run_id,
            "source_sha256": source_sha,
            **extra,
            "files": fmap,
        },
    )
    (out / "SUCCESS").write_text(f"{run_id}\n", encoding="utf-8")


def _locate_app_source() -> Path:
    for p in Path("/kaggle/input").rglob("*"):
        if "vms-app-source-private" in str(p) and (p.name == "apps.zip" or (p.is_dir() and (p / "api").is_dir())):
            return p
    raise FileNotFoundError("Could not locate vms-app-source-private under /kaggle/input")


def _stage_work_root(core_dir: Path, lock_path: Path) -> Path:
    root = Path("/tmp/vms_e2e_app")
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True)
    shutil.copytree(core_dir / "src", root / "src")
    (root / "configs" / "releases").mkdir(parents=True, exist_ok=True)
    shutil.copy2(
        core_dir / "configs" / "releases" / "runtime_policy.json", root / "configs" / "releases" / "runtime_policy.json"
    )
    shutil.copy2(lock_path, root / "configs" / "releases" / "release_lock.json")
    app_ds = _locate_app_source()
    if app_ds.name == "apps.zip":
        with zipfile.ZipFile(app_ds, "r") as zf:
            dest = root if any(n.startswith("apps/") for n in zf.namelist()) else (root / "apps")
            dest.mkdir(parents=True, exist_ok=True)
            zf.extractall(dest)
    else:
        shutil.copytree(app_ds, root / "apps")
    (root / "apps" / "__init__.py").touch()
    return root


def _build_e2e_base_env(work_root: Path, lock_path: Path, internal_token: str) -> dict[str, str]:
    return {
        **os.environ,
        "PYTHONPATH": str(work_root),
        "VMS_ENVIRONMENT": "production",
        "VMS_DATABASE_URL": "postgresql+psycopg://vietmedia:vietmedia@127.0.0.1:5432/vietmedia",
        "VMS_S3_ENDPOINT_URL": "http://127.0.0.1:9000",
        "VMS_S3_PUBLIC_ENDPOINT_URL": "http://127.0.0.1:9000",
        "VMS_S3_ACCESS_KEY": "minioadmin",
        "VMS_S3_SECRET_KEY": "minioadminpassword",
        "VMS_S3_BUCKET": "vietmedia",
        "VMS_QDRANT_URL": "http://127.0.0.1:6333",
        "VMS_REDIS_URL": "redis://127.0.0.1:6379/0",
        "VMS_AUTH_JWT_SECRET": "e2e-jwt-secret-key-at-least-32-chars",
        "VMS_AI_SERVICE_TOKEN": internal_token,
        "VMS_RELEASE_LOCK_PATH": str(lock_path),
        "VMS_RUNTIME_POLICY_PATH": str(work_root / "configs" / "releases" / "runtime_policy.json"),
        "VMS_RELEASE_BASE_DIR": str(lock_path.parent),
        "VMS_ENABLE_OCR": "true",
        "VMS_AI_INFERENCE_TIMEOUT_S": "60",
        "VMS_AI_GPU_CONCURRENCY": "1",
        "VMS_AI_QUEUE_MAX_SIZE": "8",
    }


def _boot_e2e_clients(
    stack: NativeStack, base_env: dict[str, str], internal_token: str, details: dict[str, Any]
) -> tuple[Any, Any, Any, Any, Any, dict[str, Any]]:
    bins = stack.install_infra_and_deps()
    stores_ok = stack.start_data_stores()
    details["data_stores"] = {**stores_ok, "binaries": bins}
    if not all(stores_ok.values()):
        raise RuntimeError(f"Native data stores failed to start: {stores_ok}")
    stack.run_migrations()
    if not stack.start_ai_service() or not stack.start_api():
        raise RuntimeError("Native API or ai-service failed to become live")
    stack.start_worker_and_beat()
    import httpx
    from qdrant_client import QdrantClient
    from sqlalchemy import create_engine

    api = httpx.Client(base_url="http://127.0.0.1:8000", timeout=90.0)
    ai_cli = httpx.Client(base_url="http://127.0.0.1:8100", headers={"X-Internal-Token": internal_token}, timeout=90.0)
    qd, pg_eng = QdrantClient(url="http://127.0.0.1:6333", timeout=30.0), create_engine(base_env["VMS_DATABASE_URL"])
    r_noauth, ai_meta = (
        httpx.get("http://127.0.0.1:8100/internal/meta", timeout=5.0),
        ai_cli.get("/internal/meta").json(),
    )
    details["startup_parity"] = {
        "api_ready": api.get("/health/ready").status_code,
        "ai_ready": httpx.get("http://127.0.0.1:8100/health/ready", timeout=10.0).status_code,
        "ai_meta": ai_meta,
    }
    return api, ai_cli, qd, pg_eng, r_noauth, ai_meta


def _start_and_run_e2e_stack(
    stack: NativeStack,
    base_env: dict[str, str],
    internal_token: str,
    stress_s: float,
    details: dict[str, Any],
    errors: list[dict[str, Any]],
) -> dict[str, Any]:
    api, ai_cli, qd, pg_eng, r_noauth, ai_meta = _boot_e2e_clients(stack, base_env, internal_token, details)
    j_out, ctx = run_core_journeys(api, ai_cli, qd, pg_eng, stack, active_gen=ai_meta["active_generation"])
    details.update(j_out["details"])
    ann_recall10 = run_live_ann_recall(ai_cli, qd, ctx["all_ov_paths"], ctx["ov_qtexts"])
    stress = run_mixed_stress(
        j_out["api"], ctx["hdr_a"], ctx["ws_a"], ctx["sel_qa"], ctx["ov_qtexts"], stress_s=stress_s, errors=errors
    )
    stack.stop_process("ai_service")
    time.sleep(3.0)
    after_mb, _ = nvidia_smi_mb()
    freed_ratio = round(max(0.0, stress["gpu_peak_used_mb"] - after_mb) / max(stress["gpu_peak_used_mb"], 1.0), 4)
    ai_gates, perf_gates, perf_metrics = build_e2e_ai_and_perf_gates(ann_recall10, ctx, stress, freed_ratio, stress_s)
    perf_metrics["gpu_after_shutdown_mb"] = after_mb
    sec_gates = [
        gate("internal_token_required", r_noauth.status_code == 401, r_noauth.status_code, 401),
        *j_out["sec_gates"],
    ]
    return {
        "func_gates": j_out["func_gates"],
        "sec_gates": sec_gates,
        "ai_gates": ai_gates,
        "perf_gates": perf_gates,
        "preds": j_out["preds"],
        "perf_metrics": perf_metrics,
    }


def _write_e2e_outputs(
    out: Path,
    meta: tuple[str, str, str],
    res: dict[str, Any],
    details: dict[str, Any],
    errors: list[dict[str, Any]],
    elapsed_s: float,
) -> None:
    run_id, stage, source_sha = meta
    cat = {
        "functional_status": aggregate_gate_status(res["func_gates"], require_all_evaluated=True),
        "security_status": aggregate_gate_status(res["sec_gates"], require_all_evaluated=True),
        "ai_quality_status": aggregate_gate_status(res["ai_gates"], require_all_evaluated=True),
        "performance_status": aggregate_gate_status(res["perf_gates"], require_all_evaluated=True),
    }
    overall = "FAIL" if "FAIL" in cat.values() else ("NOT_EVALUATED" if "NOT_EVALUATED" in cat.values() else "PASS")
    report = {
        "schema_version": 2,
        "kind": "native_production_e2e",
        "run_id": run_id,
        "overall_status": overall,
        **cat,
        "functional_gates": res["func_gates"],
        "security_gates": res["sec_gates"],
        "ai_quality_gates": res["ai_gates"],
        "performance_gates": res["perf_gates"],
        "details": details,
        "error_count": len(errors),
        "elapsed_s": round(elapsed_s, 2),
    }
    rp, pp, mp, ep = (
        out / "e2e_report.json",
        out / "per_query_predictions.jsonl",
        out / "performance_metrics.json",
        out / "error_traces.json",
    )
    for fp, data in ((rp, report), (mp, res["perf_metrics"]), (ep, errors)):
        write_json(fp, data)
    write_jsonl(pp, res["preds"])
    _write_manifest(out, run_id, stage, source_sha, [rp, pp, mp, ep], {"overall_status": overall, **cat})


def main() -> None:
    t0 = time.perf_counter()
    run_id, stage, source_sha = (
        os.environ["VMS_RUN_ID"],
        os.environ.get("VMS_STAGE", "serving-smoke"),
        os.environ["VMS_SOURCE_SHA256"],
    )
    out = Path(os.environ["VMS_OUTPUT_DIR"])
    out.mkdir(parents=True, exist_ok=True)
    stress_s, core_dir = float(os.environ.get("VMS_E2E_STRESS_S", "900")), Path(os.environ["VMS_CORE_DIR"])
    lock_path = find_input_file("release_lock.json", "vms-g4-locked-adapters-private")
    work_root = _stage_work_root(core_dir, lock_path)
    internal_token = "e2e-internal-token-32bytes-fixed"
    stack = NativeStack(work_root, out / "service_logs", _build_e2e_base_env(work_root, lock_path, internal_token))
    errors: list[dict[str, Any]] = []
    details: dict[str, Any] = {}
    res: dict[str, Any] = {
        "func_gates": [],
        "sec_gates": [],
        "ai_gates": [],
        "perf_gates": [],
        "preds": [],
        "perf_metrics": {},
    }
    try:
        res = _start_and_run_e2e_stack(
            stack, _build_e2e_base_env(work_root, lock_path, internal_token), internal_token, stress_s, details, errors
        )
    except Exception as exc:
        errors.append({"kind": "fatal", "err": repr(exc)})
        res["func_gates"].append(gate("e2e_execution_completed", False, str(exc)[:300], True))
    finally:
        stack.stop_all()
    _write_e2e_outputs(out, (run_id, stage, source_sha), res, details, errors, time.perf_counter() - t0)


if __name__ == "__main__":
    main()
