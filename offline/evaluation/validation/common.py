"""Shared validation helpers, paired bootstrap CI, gate aggregation, and bundle writer."""

from __future__ import annotations

import hashlib
import random
from pathlib import Path
from typing import Any

from offline.evaluation.validation.bundle_io import write_validation_bundle

from .guards import check_adapter_corruption_guards, check_invalid_inputs, check_runtime_isolation
from .protocol import (
    EVAL_PROTOCOL,
    G4_REF,
    THRESHOLDS,
    EvaluationProtocol,
    aggregate_gate_status,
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


def _group_connected_components(items: list[dict[str, Any]]) -> dict[str, list[int]]:
    parent: dict[str, str] = {}

    def _find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for idx, it in enumerate(items):
        imgs = list(it.get("image_paths") or [])
        if not imgs:
            parent[f"__empty_{idx}"] = f"__empty_{idx}"
        for im in imgs[1:]:
            ra, rb = _find(imgs[0]), _find(im)
            if ra != rb:
                parent[ra] = rb
    comps: dict[str, list[int]] = {}
    for idx, it in enumerate(items):
        imgs = list(it.get("image_paths") or [])
        comps.setdefault(_find(imgs[0]) if imgs else f"__empty_{idx}", []).append(idx)
    return comps


def _pick_split_bucket(seen: int, t_fit: int, t_cal: int, buckets: list[list[str]]) -> int:
    if seen < t_fit or not buckets[0]:
        return 0
    if seen < t_cal or not buckets[1]:
        return 1
    return 2


def _flatten_bucket(keys: list[str], comps: dict[str, list[int]]) -> list[int]:
    return sorted(i for ck in keys for i in comps[ck])


def build_connected_component_splits(
    items: list[dict[str, Any]], *, fractions: tuple[float, float, float] = (0.4, 0.3, 0.3), seed: int = 42
) -> tuple[list[int], list[int], list[int]]:
    """Partition QA items into strictly image-group-disjoint (fit, cal, eval) via connected components."""
    if not items:
        return [], [], []
    if abs(sum(fractions) - 1.0) > 1e-6:
        raise ValueError(f"fractions must sum to 1.0, got {fractions}")
    comps = _group_connected_components(items)
    comp_keys = sorted(comps.keys())
    if len(comp_keys) < 3:
        raise ValueError(f"insufficient_disjoint_groups_for_split:need>=3,got={len(comp_keys)}")
    random.Random(seed).shuffle(comp_keys)
    t_fit, t_cal = int(round(fractions[0] * len(items))), int(round((fractions[0] + fractions[1]) * len(items)))
    buckets: list[list[str]] = [[], [], []]
    seen = 0
    for ck in comp_keys:
        buckets[_pick_split_bucket(seen, t_fit, t_cal, buckets)].append(ck)
        seen += len(comps[ck])
    if not buckets[2]:
        buckets[2].append(buckets[1 if len(buckets[1]) > 1 else 0].pop())
    return _flatten_bucket(buckets[0], comps), _flatten_bucket(buckets[1], comps), _flatten_bucket(buckets[2], comps)


def compute_paired_bootstrap_ci(
    cand: list[float], base: list[float], *, n_boot: int = 2000, seed: int = 42, alpha: float = 0.05
) -> dict[str, Any]:
    """Paired bootstrap mean delta (cand - base) with 95% confidence interval and W/L/T."""
    if len(cand) != len(base):
        raise ValueError(f"paired_bootstrap_length_mismatch:cand={len(cand)}!=base={len(base)}")
    if not cand:
        return {
            "n": 0,
            "status": "NOT_EVALUATED",
            "mean_delta": 0.0,
            "ci_low": 0.0,
            "ci_high": 0.0,
            "wins": 0,
            "losses": 0,
            "ties": 0,
        }
    rng, n = random.Random(seed), len(cand)
    deltas = [float(c) - float(b) for c, b in zip(cand, base, strict=True)]
    boots = sorted(sum(deltas[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    lo_idx = max(0, int((alpha / 2.0) * n_boot))
    hi_idx = min(n_boot - 1, int((1.0 - alpha / 2.0) * n_boot))
    wins = sum(d > 1e-6 for d in deltas)
    losses = sum(d < -1e-6 for d in deltas)
    ties = sum(abs(d) <= 1e-6 for d in deltas)
    return {
        "n": n,
        "mean_delta": round(sum(deltas) / n, 4),
        "ci_low": round(boots[lo_idx], 4),
        "ci_high": round(boots[hi_idx], 4),
        "wins": wins,
        "losses": losses,
        "ties": ties,
    }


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
