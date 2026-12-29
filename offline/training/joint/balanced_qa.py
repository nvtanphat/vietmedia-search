"""Deterministic, zero-leakage balanced single/multi ViInfographicVQA corpus builder."""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _img_set(rows: list[dict[str, Any]]) -> set[str]:
    return {str(img) for r in rows for img in (r.get("image_paths") or [])}


def _collect_forbidden_imgs(forbidden_jsonls: list[Path]) -> set[str]:
    blocked: set[str] = set()
    for fp in forbidden_jsonls:
        if not fp.is_file():
            raise FileNotFoundError(f"Missing forbidden split file for leakage check: {fp}")
        blocked.update(_img_set(_load_jsonl(fp)))
    return blocked


def _partition_by_kind(
    rows: list[dict[str, Any]], forbidden_imgs: set[str]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    singles: list[dict[str, Any]] = []
    cross_m: list[dict[str, Any]] = []
    other_m: list[dict[str, Any]] = []
    for r in rows:
        imgs = r.get("image_paths") or []
        if not imgs or (set(imgs) & forbidden_imgs):
            continue
        if len(imgs) == 1:
            singles.append(r)
        elif "cross" in str(r.get("answer_source") or "").lower():
            cross_m.append(r)
        else:
            other_m.append(r)
    return singles, cross_m, other_m


def _sample_balanced_rows(
    singles: list[dict[str, Any]],
    cross_m: list[dict[str, Any]],
    other_m: list[dict[str, Any]],
    per_side: int,
    seed: int,
) -> tuple[list[dict[str, Any]], int, int, int]:
    rng = random.Random(seed)
    for bucket in (singles, cross_m, other_m):
        rng.shuffle(bucket)
    p_single = singles[:per_side]
    p_cross = cross_m[: min(len(cross_m), max(1, per_side // 3))]
    p_multi = [*p_cross, *other_m[: per_side - len(p_cross)]]
    combined = [*p_single, *p_multi]
    rng.shuffle(combined)
    return combined, len(p_single), len(p_multi), len(p_cross)


def build_balanced_train_split(
    eligible_jsonl: Path,
    forbidden_jsonls: list[Path],
    out_jsonl: Path,
    *,
    per_side_count: int = 1200,
    seed: int = 42,
) -> dict[str, Any]:
    """Build deterministic 50/50 single/multi training JSONL prioritizing Cross-Image Synthesis."""
    forbidden = _collect_forbidden_imgs(forbidden_jsonls)
    singles, cross_m, other_m = _partition_by_kind(_load_jsonl(eligible_jsonl), forbidden)
    combined, n_s, n_m, n_c = _sample_balanced_rows(singles, cross_m, other_m, per_side_count, seed)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    body = "\n".join(json.dumps(r, ensure_ascii=False) for r in combined) + "\n"
    out_jsonl.write_text(body, encoding="utf-8")
    overlap = len(_img_set(combined) & forbidden)
    if overlap != 0:
        raise RuntimeError(f"Leakage detected in balanced split: overlap={overlap}")
    dist = dict(Counter(str(r.get("answer_source") or "unknown") for r in combined))
    return {
        "out_jsonl": str(out_jsonl),
        "total": len(combined),
        "single": n_s,
        "multi": n_m,
        "cross_image": n_c,
        "forbidden_img_overlap": overlap,
        "answer_source_dist": dist,
        "sha256": hashlib.sha256(body.encode("utf-8")).hexdigest(),
    }
