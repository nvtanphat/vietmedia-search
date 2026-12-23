"""Shared validation helpers, paired bootstrap CI, gate aggregation, and bundle writer."""

from __future__ import annotations

import hashlib
import os
import platform
import random
from pathlib import Path
from typing import Any

from offline.evaluation import write_eval_manifest, write_json, write_jsonl
from src.vietmedia.config import ReleaseLock

from .guards import check_adapter_corruption_guards, check_invalid_inputs, check_runtime_isolation
from .protocol import (
    EVAL_PROTOCOL,
    G4_REF,
    THRESHOLDS,
    EvaluationProtocol,
    load_evaluation_protocol,
)


def sha256_file(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def find_input_file(filename: str, required_substr: str = "") -> Path:
    for p in sorted(Path("/kaggle/input").rglob(filename)):
        if required_substr and required_substr not in str(p):
            continue
        return p
    raise FileNotFoundError(f"Could not find {filename!r} (substr={required_substr!r}) under /kaggle/input")


def latency_stats(values_ms: list[float]) -> dict[str, float]:
    if not values_ms:
        return {"count": 0, "avg_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0, "p99_ms": 0.0}
    s = sorted(float(v) for v in values_ms)
    n = len(s)
    return {
        "count": n,
        "avg_ms": round(sum(s) / n, 2),
        "p50_ms": round(s[n // 2], 2),
        "p95_ms": round(s[min(n - 1, int(0.95 * n))], 2),
        "p99_ms": round(s[min(n - 1, int(0.99 * n))], 2),
    }


def gate(name: str, passed: bool | None, actual: Any, threshold: Any, note: str = "") -> dict[str, Any]:
    status = "NOT_EVALUATED" if passed is None else ("PASS" if passed else "FAIL")
    out: dict[str, Any] = {"gate": name, "status": status, "actual": actual, "threshold": threshold}
    if note:
        out["note"] = note
    return out


def aggregate_gate_status(gates: list[dict[str, Any]], *, require_all_evaluated: bool = False) -> str:
    """Aggregate gate dicts strictly: never promote empty or NOT_EVALUATED gates to PASS."""
    if not gates:
        return "NOT_EVALUATED"
    statuses = [str(g.get("status") or "NOT_EVALUATED").upper() for g in gates]
    if "FAIL" in statuses:
        return "FAIL"
    if all(s == "NOT_EVALUATED" for s in statuses):
        return "NOT_EVALUATED"
    if require_all_evaluated and "NOT_EVALUATED" in statuses:
        return "NOT_EVALUATED"
    if all(s in ("PASS", "NOT_EVALUATED") for s in statuses):
        return "PASS"
    return "NOT_EVALUATED"


def build_connected_component_splits(
    items: list[dict[str, Any]],
    *,
    fractions: tuple[float, float, float] = (0.4, 0.3, 0.3),
    seed: int = 42,
) -> tuple[list[int], list[int], list[int]]:
    """Partition QA items into image-group-disjoint (fit, cal, eval) via connected components.

    Uses Union-Find across ALL `image_paths` referenced by each item so multi-image questions
    sharing even one image NEVER straddle split boundaries.
    """
    if not items:
        return [], [], []
    if abs(sum(fractions) - 1.0) > 1e-6:
        raise ValueError(f"fractions must sum to 1.0, got {fractions}")

    parent: dict[str, str] = {}

    def _find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: str, b: str) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[ra] = rb

    for idx, it in enumerate(items):
        imgs = list(it.get("image_paths") or [])
        if not imgs:
            parent[f"__empty_{idx}"] = f"__empty_{idx}"
            continue
        for im in imgs[1:]:
            _union(imgs[0], im)

    comps: dict[str, list[int]] = {}
    for idx, it in enumerate(items):
        imgs = list(it.get("image_paths") or [])
        key = _find(imgs[0]) if imgs else f"__empty_{idx}"
        comps.setdefault(key, []).append(idx)

    comp_keys = sorted(comps.keys())
    rng = random.Random(seed)
    rng.shuffle(comp_keys)

    total = len(items)
    t_fit = int(round(fractions[0] * total))
    t_cal = int(round((fractions[0] + fractions[1]) * total))
    fit_idx: list[int] = []
    cal_idx: list[int] = []
    eval_idx: list[int] = []
    seen = 0
    for ck in comp_keys:
        grp = comps[ck]
        if seen < t_fit or not fit_idx:
            fit_idx.extend(grp)
        elif seen < t_cal or not cal_idx:
            cal_idx.extend(grp)
        else:
            eval_idx.extend(grp)
        seen += len(grp)
    # Guarantee eval non-empty if at least 3 components exist.
    if not eval_idx and len(cal_idx) > 1:
        eval_idx.append(cal_idx.pop())
    return sorted(fit_idx), sorted(cal_idx), sorted(eval_idx)


def compute_paired_bootstrap_ci(
    cand: list[float],
    base: list[float],
    *,
    n_boot: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Paired bootstrap mean delta (cand - base) with 95% confidence interval and W/L/T."""
    if len(cand) != len(base) or not cand:
        return {"n": 0, "mean_delta": 0.0, "ci_low": 0.0, "ci_high": 0.0, "wins": 0, "losses": 0, "ties": 0}
    rng = random.Random(seed)
    n = len(cand)
    deltas = [float(c) - float(b) for c, b in zip(cand, base)]
    mean_d = sum(deltas) / n
    boots: list[float] = []
    for _ in range(n_boot):
        s = 0.0
        for _ in range(n):
            s += deltas[rng.randrange(n)]
        boots.append(s / n)
    boots.sort()
    lo_idx = max(0, int((alpha / 2.0) * n_boot))
    hi_idx = min(n_boot - 1, int((1.0 - alpha / 2.0) * n_boot))
    return {
        "n": n,
        "mean_delta": round(mean_d, 4),
        "ci_low": round(boots[lo_idx], 4),
        "ci_high": round(boots[hi_idx], 4),
        "wins": sum(1 for d in deltas if d > 1e-6),
        "losses": sum(1 for d in deltas if d < -1e-6),
        "ties": sum(1 for d in deltas if abs(d) <= 1e-6),
    }


def write_validation_bundle(
    out: Path,
    *,
    mode: str,
    stage: str,
    run_id: str,
    source_sha: str,
    lock: ReleaseLock,
    isolation: dict[str, Any],
    gates: list[dict[str, Any]],
    results: dict[str, Any],
    perf: dict[str, Any],
    preds: list[dict[str, Any]],
    dataset_hashes: dict[str, str],
    workload_seed: int,
    elapsed_s: float,
    torch_mod: Any,
    extra_failure_details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Write benchmark, predictions, performance, failure reports + SHA-256 manifest.

    Overall status is strictly FAIL whenever ANY required gate has status=='FAIL'.
    Artifact integrity (manifest PASS) never overrides a failing quality/SLO gate.
    """
    out.mkdir(parents=True, exist_ok=True)
    failed_gates = [g for g in gates if g["status"] == "FAIL"]
    not_eval_gates = [g for g in gates if g["status"] == "NOT_EVALUATED"]
    overall_status = aggregate_gate_status(gates, require_all_evaluated=False)

    bench_report = {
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
        "gpu_name": torch_mod.cuda.get_device_name(0)
        if torch_mod is not None and torch_mod.cuda.is_available()
        else "cpu",
        "python": platform.python_version(),
        "torch": torch_mod.__version__ if torch_mod is not None else "unknown",
        "thresholds": THRESHOLDS,
        "g4_reference": G4_REF,
        "runtime_isolation": isolation,
        "gates": gates,
        "results": results,
        "elapsed_s": round(elapsed_s, 2),
    }
    failure_report = {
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
        "failure_reasons": {
            g["gate"]: g.get("note") or f"actual={g['actual']} vs threshold={g['threshold']}" for g in failed_gates
        },
        **(extra_failure_details or {}),
    }
    rp = out / "benchmark_report.json"
    pp = out / "per_sample_predictions.jsonl"
    mp = out / "performance_metrics.json"
    fp = out / "failure_report.json"
    write_json(rp, bench_report)
    write_jsonl(pp, preds)
    write_json(mp, {"schema_version": 3, "mode": mode, "run_id": run_id, "workload_seed": workload_seed, **perf})
    write_json(fp, failure_report)
    bundle_files = [rp, pp, mp, fp]
    sel_exp = out / "selective_policy_export.json"
    if sel_exp.is_file():
        bundle_files.append(sel_exp)
    ret_pq = out / "retrieval_per_query_e0_e2.json"
    if ret_pq.is_file():
        bundle_files.append(ret_pq)
    write_eval_manifest(
        out,
        kind="production_validation_suite",
        stage=stage,
        run_id=run_id,
        source_sha256=source_sha,
        file_paths=bundle_files,
        extra_meta={
            "mode": mode,
            "overall_status": overall_status,
            "artifact_integrity_vs_quality_note": "Manifest SUCCESS confirms SHA-256 integrity only; inspect overall_status for gate result.",
            "release_id": lock.release_id,
            "config_hash": lock.config_hash(),
            "core_sha256": os.environ.get("VMS_CORE_SHA256"),
            "workload_seed": workload_seed,
            "dataset_hashes": dataset_hashes,
        },
    )
    return bench_report


__all__ = [
    "EVAL_PROTOCOL",
    "G4_REF",
    "THRESHOLDS",
    "EvaluationProtocol",
    "aggregate_gate_status",
    "build_connected_component_splits",
    "check_adapter_corruption_guards",
    "check_invalid_inputs",
    "check_runtime_isolation",
    "compute_paired_bootstrap_ci",
    "find_input_file",
    "gate",
    "latency_stats",
    "load_evaluation_protocol",
    "sha256_file",
    "write_validation_bundle",
]
