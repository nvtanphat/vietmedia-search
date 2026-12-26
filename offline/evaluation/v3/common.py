"""Shared paired bootstrap CI, VRAM/latency telemetry, and SHA-256 bundle writer for V3 evals."""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np


def sha256_file(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def paired_bootstrap_ci(
    baseline_vals: list[float],
    candidate_vals: list[float],
    *,
    n_resamples: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict[str, float]:
    """Compute paired bootstrap mean difference and 95% confidence interval."""
    a = np.asarray(baseline_vals, dtype=np.float64)
    b = np.asarray(candidate_vals, dtype=np.float64)
    if a.shape != b.shape or a.size == 0:
        raise ValueError(f"Mismatched or empty paired arrays: {a.shape} vs {b.shape}")
    diffs = b - a
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, diffs.size, size=(n_resamples, diffs.size))
    means = diffs[idx].mean(axis=1)
    lo = float(np.quantile(means, alpha / 2.0))
    hi = float(np.quantile(means, 1.0 - alpha / 2.0))
    return {
        "mean_diff": round(float(diffs.mean()), 6),
        "ci_low": round(lo, 6),
        "ci_high": round(hi, 6),
        "n": float(diffs.size),
    }


def peak_vram_mb(torch_mod: Any) -> dict[str, float]:
    if torch_mod is None or not torch_mod.cuda.is_available():
        return {"allocated_mb": 0.0, "reserved_mb": 0.0}
    return {
        "allocated_mb": round(torch_mod.cuda.max_memory_allocated() / (1024 * 1024), 2),
        "reserved_mb": round(torch_mod.cuda.max_memory_reserved() / (1024 * 1024), 2),
    }


def write_v3_report(out_dir: Path, filename: str, payload: dict[str, Any]) -> Path:
    """Write report JSON plus SHA-256 manifest entry inside Kaggle output directory."""
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / filename
    report_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    manifest = {
        "schema_version": 1,
        "run_id": os.environ.get("VMS_RUN_ID", "local"),
        "stage": os.environ.get("VMS_STAGE", "v3-eval"),
        "source_sha256": os.environ.get("VMS_SOURCE_SHA256", ""),
        "generated_at_epoch": round(time.time(), 2),
        "files": {filename: sha256_file(report_path)},
    }
    manifest_path = out_dir / "artifact_manifest.json"
    if manifest_path.is_file():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["files"] = {**dict(existing.get("files") or {}), **manifest["files"]}
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report_path
