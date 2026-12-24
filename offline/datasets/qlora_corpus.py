#!/usr/bin/env python3
"""Prepare audited, leak-free ViInfographicVQA QLoRA SFT corpus and 60-sample dev suite.

Enforces:
- Zero overlap with frozen test (question_id, image_path, and exact SHA-256).
- Image-group separation via connected components across single & multi-image references.
- Zero fabricated bounding boxes, coordinates, citations, or reasoning traces.
- Preserves Vietnamese Unicode NFC text and answer semantics.
"""

from __future__ import annotations

import argparse
import json
import random
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Any

from .corpus_io import (
    SCHEMA_VERSION,
    UnionFind,
    filter_valid_train,
    load_json,
    load_manifest_hashes,
    write_corpus_outputs,
)

SEED = 42


def _norm_nfc(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).split()).strip()


def _normalize_record(row: dict[str, Any], kind: str) -> dict[str, Any]:
    img_paths = [row["image_path"]] if kind == "single" else list(row["image_paths"])
    return {
        "question_id": str(row["question_id"]),
        "kind": kind,
        "image_paths": img_paths,
        "question": _norm_nfc(str(row.get("question", ""))),
        "answer": _norm_nfc(str(row.get("answer", ""))),
        "image_type": str(row.get("image_type", "")),
        "answer_source": str(row.get("answer_source", "")),
    }


def _to_sft_record(rec: dict[str, Any], split: str) -> dict[str, Any]:
    """Single canonical internal training record schema (answer-level Vietnamese QA).

    Model-specific chat templates are generated at the collator boundary.
    Never fabricates claim-level citations, bounding boxes, or reasoning traces.
    """
    return {
        "schema_version": SCHEMA_VERSION,
        "dataset": "viinfographicvqa",
        "split": split,
        "question_id": rec["question_id"],
        "kind": rec["kind"],
        "image_paths": rec["image_paths"],
        "question": rec["question"],
        "answer": rec["answer"],
        "supervision_type": "answer_level_vi_qa",
    }


def _pick_dev_for_kind(
    pool: list[dict[str, Any]],
    uf: UnionFind,
    legacy_dev_ids: set[tuple[str, str]],
    dev_groups: set[str],
    dev_per_kind: int,
    rng: random.Random,
) -> list[dict[str, Any]]:
    picked: list[dict[str, Any]] = []
    for r in pool:
        if (r["kind"], r["question_id"]) in legacy_dev_ids:
            picked.append(r)
            dev_groups.add(uf.find(r["image_paths"][0]))
    others = [r for r in pool if (r["kind"], r["question_id"]) not in legacy_dev_ids]
    rng.shuffle(others)
    for r in others:
        if len(picked) >= dev_per_kind:
            break
        grp = uf.find(r["image_paths"][0])
        if grp not in dev_groups:
            picked.append(r)
            dev_groups.add(grp)
    return picked


def _is_eligible_train(
    r: dict[str, Any],
    uf: UnionFind,
    dev_qids: set[tuple[str, str]],
    dev_groups: set[str],
    dev_shas: set[str],
    img_hashes: dict[str, str],
    counts: defaultdict[str, int],
) -> bool:
    if (r["kind"], r["question_id"]) in dev_qids:
        counts["excluded_dev_qid"] += 1
        return False
    if uf.find(r["image_paths"][0]) in dev_groups:
        counts["excluded_dev_image_group"] += 1
        return False
    if dev_shas and any(img_hashes.get(p) in dev_shas for p in r["image_paths"]):
        counts["excluded_dev_sha256"] += 1
        return False
    return True


def _select_dev_and_eligible(
    valid_train: list[dict[str, Any]],
    uf: UnionFind,
    img_hashes: dict[str, str],
    legacy_dev_ids: set[tuple[str, str]],
    dev_per_kind: int,
    seed: int,
    counts: defaultdict[str, int],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rng = random.Random(seed)
    dev_selected: list[dict[str, Any]] = []
    dev_groups: set[str] = set()
    for kind in ("single", "multi"):
        pool = [r for r in valid_train if r["kind"] == kind]
        dev_selected.extend(_pick_dev_for_kind(pool, uf, legacy_dev_ids, dev_groups, dev_per_kind, rng))
    dev_qids = {(r["kind"], r["question_id"]) for r in dev_selected}
    dev_shas = {img_hashes[p] for r in dev_selected for p in r["image_paths"] if p in img_hashes}
    eligible = [r for r in valid_train if _is_eligible_train(r, uf, dev_qids, dev_groups, dev_shas, img_hashes, counts)]
    return dev_selected, eligible


def _sample_pilot(
    train_sft: list[dict[str, Any]], pilot_per_kind: int, seed: int
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    single_elig = [r for r in train_sft if r["kind"] == "single"]
    multi_elig = [r for r in train_sft if r["kind"] == "multi"]
    rng_pilot = random.Random(seed + 1)
    rng_pilot.shuffle(single_elig)
    rng_pilot.shuffle(multi_elig)
    pilot = single_elig[:pilot_per_kind] + multi_elig[:pilot_per_kind]
    rng_pilot.shuffle(pilot)
    return pilot, single_elig, multi_elig


def _load_records_by_split(data_dir: Path, split: str) -> list[dict[str, Any]]:
    return [
        _normalize_record(r, kind) for kind in ("single", "multi") for r in load_json(data_dir / f"{kind}_{split}.json")
    ]


def _build_uf_and_legacy_dev(
    train_records: list[dict[str, Any]],
    existing_dev_report: Path | None,
) -> tuple[UnionFind, set[tuple[str, str]]]:
    uf = UnionFind()
    for r in train_records:
        for p in r["image_paths"][1:]:
            uf.union(r["image_paths"][0], p)
    legacy_dev_ids: set[tuple[str, str]] = set()
    if existing_dev_report and existing_dev_report.is_file():
        rep = load_json(existing_dev_report)
        legacy_dev_ids = {(str(p["kind"]), str(p["question_id"])) for p in rep.get("predictions", [])}
    return uf, legacy_dev_ids


def _build_test_exclusions(
    test_records: list[dict[str, Any]], img_hashes: dict[str, str]
) -> tuple[set[str], set[tuple[str, str]], set[str]]:
    test_imgs = {p for r in test_records for p in r["image_paths"]}
    test_qids = {(r["kind"], r["question_id"]) for r in test_records}
    test_shas = {img_hashes[p] for p in test_imgs if p in img_hashes}
    return test_imgs, test_qids, test_shas


def _prepare_sft_splits(
    valid_train: list[dict[str, Any]],
    uf: Any,
    img_hashes: dict[str, str],
    legacy_dev_ids: set[str],
    dev_per_kind: int,
    seed: int,
    counts: dict[str, int],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], set[str], set[str]]:
    dev_selected, eligible_train = _select_dev_and_eligible(
        valid_train, uf, img_hashes, legacy_dev_ids, dev_per_kind, seed, counts
    )
    train_sft = [_to_sft_record(r, split="train") for r in eligible_train]
    dev_sft = [_to_sft_record(r, split="dev") for r in dev_selected]
    elig_imgs = {p for r in eligible_train for p in r["image_paths"]}
    dev_imgs = {p for r in dev_selected for p in r["image_paths"]}
    return train_sft, dev_sft, elig_imgs, dev_imgs


def build_corpus(
    raw_dir: Path,
    out_dir: Path,
    existing_dev_report: Path | None = None,
    g0_manifest: Path | None = None,
    dev_per_kind: int = 30,
    pilot_per_kind: int = 800,
    seed: int = SEED,
) -> dict[str, Any]:
    """Build leak-free train/pilot/dev JSONL splits and SHA-256 manifest."""
    data_dir = raw_dir / "data"
    train_records = _load_records_by_split(data_dir, "train")
    test_records = _load_records_by_split(data_dir, "test")
    img_hashes = load_manifest_hashes(g0_manifest)
    test_imgs, test_qids, test_shas = _build_test_exclusions(test_records, img_hashes)
    uf, legacy_dev_ids = _build_uf_and_legacy_dev(train_records, existing_dev_report)
    valid_train, counts = filter_valid_train(train_records, raw_dir, img_hashes, test_imgs, test_qids, test_shas)
    train_sft, dev_sft, elig_imgs, dev_imgs = _prepare_sft_splits(
        valid_train, uf, img_hashes, legacy_dev_ids, dev_per_kind, seed, counts
    )
    pilot, single_elig, multi_elig = _sample_pilot(train_sft, pilot_per_kind, seed)
    assert not (elig_imgs & test_imgs), "Train/test image leakage detected"
    assert not (elig_imgs & dev_imgs), "Train/dev image leakage detected"
    return write_corpus_outputs(
        out_dir,
        train_sft,
        pilot,
        dev_sft,
        single_elig,
        multi_elig,
        elig_imgs,
        dev_imgs,
        test_imgs,
        legacy_dev_ids,
        counts,
        seed,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw/viinfographicvqa"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/prepared/qlora_viinfographic"))
    parser.add_argument(
        "--existing-dev-report",
        type=Path,
        default=Path("runs/a8ba7ecf09424e89/output/vms-output/qa_dev_report.json"),
    )
    parser.add_argument(
        "--g0-manifest",
        type=Path,
        default=Path("runs/g0_audit/manifest.parquet"),
    )
    parser.add_argument("--dev-per-kind", type=int, default=30)
    parser.add_argument("--pilot-per-kind", type=int, default=800)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args(argv)
    manifest = build_corpus(
        raw_dir=args.raw_dir,
        out_dir=args.out_dir,
        existing_dev_report=args.existing_dev_report,
        g0_manifest=args.g0_manifest,
        dev_per_kind=args.dev_per_kind,
        pilot_per_kind=args.pilot_per_kind,
        seed=args.seed,
    )
    print(json.dumps(manifest["counts"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
