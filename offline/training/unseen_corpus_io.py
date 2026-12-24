"""Manifest serialization and hashing helpers for unseen corpus reconstruction."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any


def _sha256_file(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _sha256_ordered_ids(qids: list[str]) -> str:
    return hashlib.sha256("\n".join(qids).encode("utf-8")).hexdigest()


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _build_manifest_counts(
    raw_total: int,
    all_rows: list[dict[str, Any]],
    eligible_rows: list[dict[str, Any]],
    e1_rows: list[dict[str, Any]],
    exp_a_rows: list[dict[str, Any]],
    unseen_rows: list[dict[str, Any]],
    val300: list[dict[str, Any]],
    dev60: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "raw_official_train": raw_total,
        "valid_train": len(all_rows),
        "eligible_full": len(eligible_rows),
        "exposed_e1": len(e1_rows),
        "exposed_exp_a": len(exp_a_rows),
        "total_exposed_so_far": len(e1_rows) + len(exp_a_rows),
        "unseen_remaining": len(unseen_rows),
        "unseen_single": sum(r["kind"] == "single" for r in unseen_rows),
        "unseen_multi": sum(r["kind"] == "multi" for r in unseen_rows),
        "val_300": len(val300),
        "dev_60": len(dev60),
        "eligible_dev_overlap": 0,
        "eligible_val_overlap": 0,
        "eligible_test_overlap": 0,
    }


def _build_ordered_qid_shas(
    eligible_rows: list[dict[str, Any]],
    e1_rows: list[dict[str, Any]],
    exp_a_rows: list[dict[str, Any]],
    unseen_rows: list[dict[str, Any]],
) -> dict[str, str]:
    return {
        "eligible_full": _sha256_ordered_ids([r["question_id"] for r in eligible_rows]),
        "exposed_e1": _sha256_ordered_ids([r["question_id"] for r in e1_rows]),
        "exposed_exp_a": _sha256_ordered_ids([r["question_id"] for r in exp_a_rows]),
        "unseen_remaining": _sha256_ordered_ids([r["question_id"] for r in unseen_rows]),
    }


def write_manifest_payload(
    out_dir: Path, raw_total: int, splits: tuple[list[dict[str, Any]], ...], seed: int, revision: str
) -> tuple[Path, dict[str, Any]]:
    """Write split JSONL files and canonical_manifest.json with SHA-256 digests."""
    all_rows, eligible_rows, e1_rows, exp_a_rows, unseen_rows, val300, dev60 = splits
    out_dir.mkdir(parents=True, exist_ok=True)
    names = (
        "eligible_full.jsonl",
        "exposed_e1_1600.jsonl",
        "exposed_exp_a_3200.jsonl",
        "unseen_remaining.jsonl",
        "val_300.jsonl",
        "dev_60.jsonl",
    )
    paths = tuple(out_dir / n for n in names)
    for fp, data in zip(paths, (eligible_rows, e1_rows, exp_a_rows, unseen_rows, val300, dev60), strict=True):
        _write_jsonl(fp, data)
    manifest = {
        "schema_version": 3,
        "dataset": "viinfographicvqa",
        "source_revision": revision,
        "seed": seed,
        "counts": _build_manifest_counts(
            raw_total, all_rows, eligible_rows, e1_rows, exp_a_rows, unseen_rows, val300, dev60
        ),
        "unseen_by_answer_source": dict(Counter(r["answer_source"] for r in unseen_rows).most_common()),
        "ordered_qid_sha256": _build_ordered_qid_shas(eligible_rows, e1_rows, exp_a_rows, unseen_rows),
        "sha256": {p.name: _sha256_file(p) for p in paths},
    }
    p_manifest = out_dir / "canonical_manifest.json"
    p_manifest.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return p_manifest, manifest
