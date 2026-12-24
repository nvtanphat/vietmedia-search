"""I/O, union-find grouping, and manifest helpers for ViInfographicVQA QLoRA corpus."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from .audit_io import sha256_file

SCHEMA_VERSION = 1


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def rejection_reason(
    r: dict[str, Any],
    raw_dir: Path,
    img_hashes: dict[str, str],
    test_imgs: set[str],
    test_qids: set[tuple[str, str]],
    test_shas: set[str],
) -> str | None:
    if (r["kind"], r["question_id"]) in test_qids:
        return "excluded_test_qid"
    if not (r["question"] and r["answer"] and r["image_paths"]):
        return "excluded_empty_field"
    paths = r["image_paths"]
    if test_imgs.intersection(paths):
        return "excluded_test_image_ref"
    if any(img_hashes.get(p) in test_shas for p in paths):
        return "excluded_test_sha256"
    if any(not (raw_dir / p).is_file() for p in paths):
        return "excluded_missing_image"
    return None


def filter_valid_train(
    train_records: list[dict[str, Any]],
    raw_dir: Path,
    img_hashes: dict[str, str],
    test_imgs: set[str],
    test_qids: set[tuple[str, str]],
    test_shas: set[str],
) -> tuple[list[dict[str, Any]], defaultdict[str, int]]:
    counts: defaultdict[str, int] = defaultdict(int)
    valid_train: list[dict[str, Any]] = []
    for r in train_records:
        counts["source_total"] += 1
        counts["source_single" if r["kind"] == "single" else "source_multi"] += 1
        if reason := rejection_reason(r, raw_dir, img_hashes, test_imgs, test_qids, test_shas):
            counts[reason] += 1
        else:
            valid_train.append(r)
    return valid_train, counts


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


class UnionFind:
    def __init__(self) -> None:
        self.parent: dict[str, str] = {}

    def find(self, x: str) -> str:
        if x not in self.parent:
            self.parent[x] = x
            return x
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def load_manifest_hashes(manifest_path: Path | None) -> dict[str, str]:
    """Load precomputed ViInfographicVQA image SHA-256 hashes from G0 manifest if available."""
    hashes: dict[str, str] = {}
    if not manifest_path or not manifest_path.is_file() or manifest_path.suffix != ".parquet":
        return hashes
    try:
        import pyarrow.parquet as pq  # type: ignore[import-not-found]

        table = pq.read_table(manifest_path, columns=["dataset", "upstream_id", "sha256"])
        for row in table.to_pylist():
            if row.get("dataset") == "viinfographicvqa" and row.get("sha256"):
                hashes[str(row["upstream_id"])] = str(row["sha256"])
    except ImportError:
        return hashes
    return hashes


def build_corpus_counts(
    train_sft: list[dict[str, Any]],
    pilot: list[dict[str, Any]],
    dev_sft: list[dict[str, Any]],
    single_elig: list[dict[str, Any]],
    multi_elig: list[dict[str, Any]],
    elig_imgs: set[str],
    dev_imgs: set[str],
    test_imgs: set[str],
    legacy_dev_ids: set[tuple[str, str]],
    counts: defaultdict[str, int],
) -> dict[str, Any]:
    return {
        **dict(counts),
        "dev_total": len(dev_sft),
        "dev_single": sum(r["kind"] == "single" for r in dev_sft),
        "dev_multi": sum(r["kind"] == "multi" for r in dev_sft),
        "dev_legacy_included": sum((r["kind"], r["question_id"]) in legacy_dev_ids for r in dev_sft),
        "eligible_train_total": len(train_sft),
        "eligible_train_single": len(single_elig),
        "eligible_train_multi": len(multi_elig),
        "pilot_total": len(pilot),
        "pilot_single": sum(r["kind"] == "single" for r in pilot),
        "pilot_multi": sum(r["kind"] == "multi" for r in pilot),
        "unique_eligible_train_images": len(elig_imgs),
        "unique_dev_images": len(dev_imgs),
        "train_dev_image_overlap": len(elig_imgs & dev_imgs),
        "train_test_image_overlap": len(elig_imgs & test_imgs),
    }


def write_corpus_outputs(
    out_dir: Path,
    train_sft: list[dict[str, Any]],
    pilot: list[dict[str, Any]],
    dev_sft: list[dict[str, Any]],
    single_elig: list[dict[str, Any]],
    multi_elig: list[dict[str, Any]],
    elig_imgs: set[str],
    dev_imgs: set[str],
    test_imgs: set[str],
    legacy_dev_ids: set[tuple[str, str]],
    counts: defaultdict[str, int],
    seed: int,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(out_dir / "train_eligible.jsonl", train_sft)
    write_jsonl(out_dir / "train_pilot_1600.jsonl", pilot)
    write_jsonl(out_dir / "dev_60.jsonl", dev_sft)
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "dataset": "viinfographicvqa",
        "revision": "db06072eb8a65c0fd1ab37e8f1c7a30307baa9c2",
        "seed": seed,
        "counts": build_corpus_counts(
            train_sft, pilot, dev_sft, single_elig, multi_elig, elig_imgs, dev_imgs, test_imgs, legacy_dev_ids, counts
        ),
        "sha256": {
            fn: sha256_file(out_dir / fn) for fn in ("train_eligible.jsonl", "train_pilot_1600.jsonl", "dev_60.jsonl")
        },
        "provenance_notes": [
            "No bounding boxes, evidence coordinates, or reasoning traces were fabricated.",
            "Only official train partitions (single_train.json, multi_train.json) were used.",
            "All dev and frozen-test image groups and exact SHA-256 matches were excluded from training.",
        ],
    }
    write_json(out_dir / "training_manifest.json", manifest)
    return manifest
