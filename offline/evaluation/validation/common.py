"""Shared validation constants, integrity checks, paired bootstrap CI, and reporting helpers."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from offline.evaluation import write_eval_manifest, write_json, write_jsonl
from src.vietmedia.config import LoRAAdapterSpec, QAConfig, ReleaseLock, RetrievalConfig
from src.vietmedia.qa import AdapterVerificationError, Qwen3VLAdapter
from src.vietmedia.retrieval import (
    RetrievalAdapterError,
    SiglipRetrievalEncoder,
    normalize_query_vi,
    validate_and_normalize_embeddings,
)
from src.vietmedia.serving.runtime import AIRuntime, ServingSettings

_REQUIRED_REFERENCE_KEYS = ("openviic_t2i_r1", "openviic_i2t_hit1", "msvd_t2v_r1", "oracle_qa_anls")
_REQUIRED_THRESHOLD_KEYS = (
    "max_r1_drop_pp",
    "max_oracle_anls_drop_pp",
    "ann_recall10_vs_exact_min",
    "warm_query_p95_ms_max",
    "evidence_recall5_min",
    "rag_anls_min",
    "multi_anls_min",
    "schema_valid_min",
    "ref_valid_min",
    "refusal_acc_min",
    "answerable_coverage_min",
    "peak_vram_reserved_ratio_max",
    "qa_c1_p95_ms_max",
    "total_deadline_s_max",
    "shutdown_freed_ratio_min",
    "stress_min_duration_s",
    "operating_load_success_rate_min",
    "overload_rejection_rate_min",
    "memory_growth_ratio_max",
)


@dataclass(frozen=True)
class EvaluationProtocol:
    """Versioned immutable evaluation protocol loaded from configs/evaluation_protocol.json."""

    protocol_id: str
    reference_release_id: str
    reference_baselines: dict[str, float]
    thresholds: dict[str, float]


def _default_protocol_path() -> Path:
    candidates = [
        Path("configs/evaluation_protocol.json"),
        Path(__file__).resolve().parents[3] / "configs" / "evaluation_protocol.json",
    ]
    for p in candidates:
        if p.is_file():
            return p
    return candidates[0]


def load_evaluation_protocol(path: Path | None = None) -> EvaluationProtocol:
    """Load and validate evaluation protocol JSON (fail-closed on missing or invalid fields)."""
    target = path if path is not None else _default_protocol_path()
    if not target.is_file():
        raise FileNotFoundError(f"Missing required evaluation protocol: {target}")
    raw = json.loads(target.read_text(encoding="utf-8"))
    if raw.get("schema_version") != 1:
        raise ValueError(f"Unsupported evaluation protocol schema_version: {raw.get('schema_version')!r}")
    refs = raw.get("reference_baselines")
    thrs = raw.get("thresholds")
    if not isinstance(refs, dict) or not isinstance(thrs, dict):
        raise ValueError("evaluation_protocol.json must contain dict 'reference_baselines' and 'thresholds'")
    missing_refs = [k for k in _REQUIRED_REFERENCE_KEYS if k not in refs]
    missing_thrs = [k for k in _REQUIRED_THRESHOLD_KEYS if k not in thrs]
    if missing_refs or missing_thrs:
        raise ValueError(f"Incomplete evaluation_protocol.json: missing refs={missing_refs}, thresholds={missing_thrs}")
    parsed_refs = {str(k): float(v) for k, v in refs.items()}
    parsed_thrs = {str(k): float(v) for k, v in thrs.items()}
    if not all(np.isfinite(list(parsed_refs.values()))) or not all(np.isfinite(list(parsed_thrs.values()))):
        raise ValueError("evaluation_protocol.json contains non-finite numeric values")
    return EvaluationProtocol(
        protocol_id=str(raw["protocol_id"]),
        reference_release_id=str(raw["reference_release_id"]),
        reference_baselines=parsed_refs,
        thresholds=parsed_thrs,
    )


EVAL_PROTOCOL: EvaluationProtocol = load_evaluation_protocol()
# Exported immutable aliases from configs/evaluation_protocol.json for backwards compatibility inside offline/.
G4_REF: dict[str, float] = dict(EVAL_PROTOCOL.reference_baselines)
THRESHOLDS: dict[str, float] = dict(EVAL_PROTOCOL.thresholds)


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


def check_runtime_isolation() -> dict[str, Any]:
    import src.vietmedia as vm_pkg

    vm_dir = Path(next(iter(vm_pkg.__path__))).resolve()
    with tempfile.TemporaryDirectory(prefix="vms_iso_") as td:
        iso_root = Path(td)
        shutil.copytree(vm_dir, iso_root / "src" / "vietmedia", ignore=shutil.ignore_patterns("__pycache__"))
        probe = (
            "import importlib, json, sys\n"
            "mods = ['src.vietmedia.config','src.vietmedia.grounding','src.vietmedia.perception',"
            "'src.vietmedia.retrieval','src.vietmedia.qa','src.vietmedia.qa.rag',"
            "'src.vietmedia.serving.scheduler','src.vietmedia.serving.runtime',"
            "'src.vietmedia.serving.client','src.vietmedia.serving.app']\n"
            "for m in mods:\n"
            "    importlib.import_module(m)\n"
            "bad = [k for k in sys.modules if k == 'offline' or k.startswith('offline.') or k == 'apps' or k.startswith('apps.')]\n"
            "assert not bad, f'Leaked modules: {bad}'\n"
            "try:\n"
            "    importlib.import_module('offline')\n"
            "    raise AssertionError('offline unexpectedly importable')\n"
            "except ModuleNotFoundError:\n"
            "    pass\n"
            "print(json.dumps({'ok': True, 'checked_modules': len(mods), 'leaked': bad}))\n"
        )
        env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
        env["PYTHONPATH"] = str(iso_root)
        proc = subprocess.run([sys.executable, "-c", probe], cwd=str(iso_root), env=env, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"Runtime isolation subprocess failed: {proc.stderr or proc.stdout}")
        return json.loads([ln for ln in proc.stdout.splitlines() if ln.strip()][-1])


def check_invalid_inputs() -> dict[str, bool]:
    res = {"nfc_lowercase_norm": normalize_query_vi("  Người   Đang Đi  ") == "người đang đi"}
    for name, arr in (
        ("zero_norm_rejected", np.array([[0.0, 0.0]], dtype=np.float32)),
        ("nan_rejected", np.array([[1.0, float("nan")]], dtype=np.float32)),
        ("wrong_dim_rejected", np.array([[1.0, 0.0]], dtype=np.float32)),
    ):
        try:
            validate_and_normalize_embeddings(arr, expected_dim=1152 if name == "wrong_dim_rejected" else None)
            res[name] = False
        except ValueError:
            res[name] = True
    return res


def check_adapter_corruption_guards(lock: ReleaseLock, base_dir: Path) -> dict[str, bool]:
    results: dict[str, bool] = {}
    with tempfile.TemporaryDirectory(prefix="vms_corrupt_") as td:
        tmp = Path(td)
        for tag, spec, cfg_cls, loader_cls, err_cls in (
            ("retrieval", lock.retrieval, RetrievalConfig, SiglipRetrievalEncoder, RetrievalAdapterError),
            ("qa", lock.qa, QAConfig, Qwen3VLAdapter, AdapterVerificationError),
        ):
            src_w = (base_dir / spec.adapter.path).resolve()
            bad_d = tmp / f"bad_{tag}"
            bad_d.mkdir()
            shutil.copy2(src_w.parent / "adapter_config.json", bad_d / "adapter_config.json")
            raw = bytearray(src_w.read_bytes())
            raw[0] ^= 0xFF
            (bad_d / "adapter_model.safetensors").write_bytes(bytes(raw))
            ad_bad = LoRAAdapterSpec(
                path=str(bad_d / "adapter_model.safetensors"), sha256=spec.adapter.sha256, base_model_id=spec.model_id
            )
            cfg_b = (
                cfg_cls(
                    model_id=spec.model_id,
                    model_revision=spec.model_revision,
                    processor_revision=spec.processor_revision,
                    adapter=ad_bad,
                )
                if tag == "retrieval"
                else cfg_cls(
                    model_id=spec.model_id,
                    model_revision=spec.model_revision,
                    processor_revision=spec.processor_revision,
                    mode="qlora",
                    adapter=ad_bad,
                )
            )
            try:
                (loader_cls(cfg_b, device="cpu") if tag == "retrieval" else loader_cls(cfg_b)).load()
                results[f"{tag}_corrupt_weights_rejected"] = False
            except err_cls:
                results[f"{tag}_corrupt_weights_rejected"] = True

            no_d = tmp / f"nocfg_{tag}"
            no_d.mkdir()
            shutil.copy2(src_w, no_d / "adapter_model.safetensors")
            ad_n = LoRAAdapterSpec(
                path=str(no_d / "adapter_model.safetensors"), sha256=spec.adapter.sha256, base_model_id=spec.model_id
            )
            cfg_n = (
                cfg_cls(
                    model_id=spec.model_id,
                    model_revision=spec.model_revision,
                    processor_revision=spec.processor_revision,
                    adapter=ad_n,
                )
                if tag == "retrieval"
                else cfg_cls(
                    model_id=spec.model_id,
                    model_revision=spec.model_revision,
                    processor_revision=spec.processor_revision,
                    mode="qlora",
                    adapter=ad_n,
                )
            )
            try:
                (loader_cls(cfg_n, device="cpu") if tag == "retrieval" else loader_cls(cfg_n)).load()
                results[f"{tag}_missing_config_rejected"] = False
            except err_cls:
                results[f"{tag}_missing_config_rejected"] = True

        tampered = json.loads((base_dir / "release_lock.json").read_text(encoding="utf-8"))
        tampered["retrieval"]["adapter"]["sha256"] = "0" * 64
        bad_lp = tmp / "bad_lock.json"
        bad_lp.write_text(json.dumps(tampered), encoding="utf-8")
        try:
            rt_bad = AIRuntime(
                ServingSettings(release_lock_path=bad_lp, release_base_dir=base_dir, ai_verify_adapter_files=True)
            )
            rt_bad.shutdown()
            results["airuntime_tampered_lock_rejected"] = False
        except ValueError:
            results["airuntime_tampered_lock_rejected"] = True
    return results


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
