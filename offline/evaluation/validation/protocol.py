"""Versioned immutable evaluation protocol loader (configs/evaluation_protocol.json)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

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
    dev_reference_baselines: dict[str, float]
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


def _parse_finite_map(raw_map: Any, label: str) -> dict[str, float]:
    if not isinstance(raw_map, dict):
        raise ValueError(f"evaluation_protocol.json '{label}' must be a dict")
    parsed = {str(k): float(v) for k, v in raw_map.items()}
    if not all(np.isfinite(list(parsed.values()))):
        raise ValueError("evaluation_protocol.json contains non-finite numeric values")
    return parsed


def _missing_protocol_keys(parsed_refs: dict[str, float], parsed_thrs: dict[str, float]) -> tuple[list[str], list[str]]:
    return (
        [k for k in _REQUIRED_REFERENCE_KEYS if k not in parsed_refs],
        [k for k in _REQUIRED_THRESHOLD_KEYS if k not in parsed_thrs],
    )


def load_evaluation_protocol(path: Path | None = None) -> EvaluationProtocol:
    """Load and validate evaluation protocol JSON (fail-closed on missing or invalid fields)."""
    target = path if path is not None else _default_protocol_path()
    if not target.is_file():
        raise FileNotFoundError(f"Missing required evaluation protocol: {target}")
    raw = json.loads(target.read_text(encoding="utf-8"))
    if raw.get("schema_version") != 1:
        raise ValueError(f"Unsupported evaluation protocol schema_version: {raw.get('schema_version')!r}")
    parsed_refs = _parse_finite_map(raw.get("reference_baselines"), "reference_baselines")
    parsed_dev_refs = _parse_finite_map(raw.get("dev_reference_baselines") or {}, "dev_reference_baselines")
    parsed_thrs = _parse_finite_map(raw.get("thresholds"), "thresholds")
    missing_refs, missing_thrs = _missing_protocol_keys(parsed_refs, parsed_thrs)
    if missing_refs or missing_thrs:
        raise ValueError(f"Incomplete evaluation_protocol.json: missing refs={missing_refs}, thresholds={missing_thrs}")
    return EvaluationProtocol(
        protocol_id=str(raw["protocol_id"]),
        reference_release_id=str(raw["reference_release_id"]),
        reference_baselines=parsed_refs,
        dev_reference_baselines=parsed_dev_refs,
        thresholds=parsed_thrs,
    )


EVAL_PROTOCOL: EvaluationProtocol = load_evaluation_protocol()
# Exported immutable aliases from configs/evaluation_protocol.json for offline evaluation callers.
G4_REF: dict[str, float] = dict(EVAL_PROTOCOL.reference_baselines)
DEV_REF: dict[str, float] = dict(EVAL_PROTOCOL.dev_reference_baselines)
THRESHOLDS: dict[str, float] = dict(EVAL_PROTOCOL.thresholds)


def aggregate_gate_status(gates: list[dict[str, Any]], *, require_all_evaluated: bool = False) -> str:
    """Aggregate gate dicts strictly: never promote empty or NOT_EVALUATED gates to PASS."""
    if not gates:
        return "NOT_EVALUATED"
    statuses = {str(g.get("status") or "NOT_EVALUATED").upper() for g in gates}
    if "FAIL" in statuses:
        return "FAIL"
    if statuses == {"NOT_EVALUATED"} or (require_all_evaluated and "NOT_EVALUATED" in statuses):
        return "NOT_EVALUATED"
    return "PASS" if statuses <= {"PASS", "NOT_EVALUATED"} else "NOT_EVALUATED"
