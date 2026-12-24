"""Report assembly and SHA-256 manifest output for production validation bundles."""

from __future__ import annotations

import os
import platform
from pathlib import Path
from typing import Any

from offline.evaluation import write_eval_manifest, write_json, write_jsonl
from offline.evaluation.validation.protocol import G4_REF, THRESHOLDS, aggregate_gate_status
from src.vietmedia.config import ReleaseLock


def _build_failure_report(
    mode: str,
    run_id: str,
    overall_status: str,
    workload_seed: int,
    dataset_hashes: dict[str, str],
    failed_gates: list[dict[str, Any]],
    not_eval_gates: list[dict[str, Any]],
    extra_failure_details: dict[str, Any] | None,
) -> dict[str, Any]:
    reasons = {g["gate"]: g.get("note") or f"actual={g['actual']} vs threshold={g['threshold']}" for g in failed_gates}
    return {
        "schema_version": 3,
        "kind": "production_validation_failures",
        "mode": mode,
        "run_id": run_id,
        "overall_status": overall_status,
        "workload_seed": workload_seed,
        "dataset_hashes": dataset_hashes,
        "failed_gate_names": [g["gate"] for g in failed_gates],
        "not_evaluated_gate_names": [g["gate"] for g in not_eval_gates],
        "failed_gates": failed_gates,
        "not_evaluated_gates": not_eval_gates,
        "failure_reasons": reasons,
        **(extra_failure_details or {}),
    }


def _build_bench_report(
    mode: str,
    stage: str,
    run_id: str,
    overall_status: str,
    lock: ReleaseLock,
    isolation: dict[str, Any],
    gates: list[dict[str, Any]],
    results: dict[str, Any],
    dataset_hashes: dict[str, str],
    workload_seed: int,
    elapsed_s: float,
    torch_mod: Any,
) -> dict[str, Any]:
    gpu_name = torch_mod.cuda.get_device_name(0) if torch_mod is not None and torch_mod.cuda.is_available() else "cpu"
    return {
        "schema_version": 3,
        "kind": "production_validation_suite",
        "mode": mode,
        "overall_status": overall_status,
        "scope_note": "AI runtime validation on Tesla T4; live Docker/PG/Qdrant/MinIO/Redis E2E belongs to G6.",
        "stage": stage,
        "run_id": run_id,
        "release_id": lock.release_id,
        "config_hash": lock.config_hash(),
        "core_sha256": os.environ.get("VMS_CORE_SHA256"),
        "dataset_hashes": dataset_hashes,
        "workload_seed": workload_seed,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", "all"),
        "gpu_count": torch_mod.cuda.device_count() if torch_mod is not None else 0,
        "gpu_name": gpu_name,
        "python": platform.python_version(),
        "torch": torch_mod.__version__ if torch_mod is not None else "unknown",
        "thresholds": THRESHOLDS,
        "g4_reference": G4_REF,
        "runtime_isolation": isolation,
        "gates": gates,
        "results": results,
        "elapsed_s": round(elapsed_s, 2),
    }


def _write_bundle_files(out: Path, ctx: dict[str, Any]) -> None:
    rp, pp = out / "benchmark_report.json", out / "per_sample_predictions.jsonl"
    mp, fp = out / "performance_metrics.json", out / "failure_report.json"
    write_json(rp, ctx["bench_report"])
    write_jsonl(pp, ctx["preds"])
    perf_meta = {
        "schema_version": 3,
        "mode": ctx["mode"],
        "run_id": ctx["run_id"],
        "workload_seed": ctx["workload_seed"],
    }
    write_json(mp, {**perf_meta, **ctx["perf"]})
    write_json(fp, ctx["failure_report"])
    extra_paths = (rp, pp, mp, fp, out / "selective_policy_export.json", out / "retrieval_per_query_e0_e2.json")
    meta = {
        "mode": ctx["mode"],
        "overall_status": ctx["overall_status"],
        "artifact_integrity_vs_quality_note": "Manifest SUCCESS confirms SHA-256 integrity only; inspect overall_status.",
        "release_id": ctx["lock"].release_id,
        "config_hash": ctx["lock"].config_hash(),
        "core_sha256": os.environ.get("VMS_CORE_SHA256"),
        "workload_seed": ctx["workload_seed"],
        "dataset_hashes": ctx["dataset_hashes"],
    }
    write_eval_manifest(
        out,
        kind="production_validation_suite",
        stage=ctx["stage"],
        run_id=ctx["run_id"],
        source_sha256=ctx["source_sha"],
        file_paths=[p for p in extra_paths if p.is_file()],
        extra_meta=meta,
    )


def write_validation_bundle(
    out: Path, *, mode: str, stage: str, run_id: str, source_sha: str, lock: ReleaseLock, **kw: Any
) -> dict[str, Any]:
    """Write benchmark, predictions, performance, failure reports + SHA-256 manifest."""
    out.mkdir(parents=True, exist_ok=True)
    gates, ds_hashes, seed = kw["gates"], kw["dataset_hashes"], kw["workload_seed"]
    failed = [g for g in gates if g["status"] == "FAIL"]
    not_eval = [g for g in gates if g["status"] == "NOT_EVALUATED"]
    status = aggregate_gate_status(gates, require_all_evaluated=False)
    iso, res, el, tm = kw["isolation"], kw["results"], kw["elapsed_s"], kw["torch_mod"]
    bench_report = _build_bench_report(mode, stage, run_id, status, lock, iso, gates, res, ds_hashes, seed, el, tm)
    failure_report = _build_failure_report(
        mode, run_id, status, seed, ds_hashes, failed, not_eval, kw.get("extra_failure_details")
    )
    ctx = {
        "mode": mode,
        "stage": stage,
        "run_id": run_id,
        "source_sha": source_sha,
        "lock": lock,
        "overall_status": status,
        "bench_report": bench_report,
        "failure_report": failure_report,
        "perf": kw["perf"],
        "preds": kw["preds"],
        "workload_seed": seed,
        "dataset_hashes": ds_hashes,
    }
    _write_bundle_files(out, ctx)
    return bench_report
