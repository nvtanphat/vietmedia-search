"""Prepare Experiment A corpus: metadata-complete, image-group isolated val_300 + type-aware train_exp_a_4800.

Preserves official ViInfographicVQA metadata (answer_source, image_type, element, image_group_id)
and enforces strict connected-component image-group isolation across:
  - official test (never touched for training/validation)
  - dev_60 (historical regression split)
  - val_300 (independent checkpoint-selection split, disjoint from E1/E2 pilot groups too)
  - train_exp_a_4800 (4,800 unique QA pairs, 3x E1 coverage, stratified by official answer_source)
"""
from __future__ import annotations

import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

SEED = 42
DATASET_REV = "db06072eb8a65c0fd1ab37e8f1c7a30307baa9c2"
RAW_DATA_DIR = Path("data/raw/viinfographicvqa/data")
PREV_PREP_DIR = Path("data/prepared/qlora_viinfographic")
OUT_DIR = Path("data/prepared/exp_a_viinfographic")


def _sha256_file(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _build_union_find(rows: list[dict[str, Any]]) -> dict[str, str]:
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        while parent.get(x, x) != x:
            parent[x] = parent.get(parent[x], parent[x])
            x = parent[x]
        return parent.setdefault(x, x)

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for r in rows:
        imgs = r["image_paths"]
        first = imgs[0]
        find(first)
        for im in imgs[1:]:
            union(first, im)
    return {k: find(k) for k in list(parent.keys())}


def _stratified_pick(
    rows: list[dict[str, Any]],
    total_target: int,
    quotas: dict[str, int],
    rng: random.Random,
) -> list[dict[str, Any]]:
    by_src: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_src[r["answer_source"]].append(r)
    for lst in by_src.values():
        rng.shuffle(lst)

    picked: list[dict[str, Any]] = []
    used_qids: set[str] = set()
    for src, q in quotas.items():
        for r in by_src.get(src, [])[:q]:
            picked.append(r)
            used_qids.add(r["question_id"])
    # Fill remainder randomly if any bucket was slightly smaller than quota.
    if len(picked) < total_target:
        leftover = [r for r in rows if r["question_id"] not in used_qids]
        rng.shuffle(leftover)
        picked.extend(leftover[: total_target - len(picked)])
    rng.shuffle(picked)
    return picked[:total_target]


def main() -> None:
    rng = random.Random(SEED)
    single_raw = json.loads((RAW_DATA_DIR / "single_train.json").read_text(encoding="utf-8"))
    multi_raw = json.loads((RAW_DATA_DIR / "multi_train.json").read_text(encoding="utf-8"))
    single_test = json.loads((RAW_DATA_DIR / "single_test.json").read_text(encoding="utf-8"))
    multi_test = json.loads((RAW_DATA_DIR / "multi_test.json").read_text(encoding="utf-8"))

    test_imgs: set[str] = set()
    for r in single_test:
        test_imgs.add(str(r["image_path"]).replace("\\", "/"))
    for r in multi_test:
        for im in r.get("image_paths", []):
            test_imgs.add(str(im).replace("\\", "/"))

    dev60 = _load_jsonl(PREV_PREP_DIR / "dev_60.jsonl")
    pilot1600 = _load_jsonl(PREV_PREP_DIR / "train_pilot_1600.jsonl")
    dev60_imgs = {im for r in dev60 for im in r["image_paths"]}
    pilot_imgs = {im for r in pilot1600 for im in r["image_paths"]}

    all_rows: list[dict[str, Any]] = []
    for kind, src_rows in (("single", single_raw), ("multi", multi_raw)):
        for r in src_rows:
            imgs = [str(r["image_path"]).replace("\\", "/")] if kind == "single" else [str(p).replace("\\", "/") for p in r.get("image_paths", [])]
            q = str(r.get("question", "")).strip()
            a = str(r.get("answer", "")).strip()
            if not imgs or not q or not a:
                continue
            el = r.get("element")
            if isinstance(el, list):
                el_str = ", ".join(str(x) for x in el)
            else:
                el_str = str(el) if el is not None else ""
            all_rows.append(
                {
                    "schema_version": 2,
                    "dataset": "viinfographicvqa",
                    "source_revision": DATASET_REV,
                    "question_id": f"{kind}::{r['question_id']}",
                    "raw_question_id": str(r["question_id"]),
                    "kind": kind,
                    "image_paths": imgs,
                    "question": q,
                    "answer": a,
                    "answer_source": str(r.get("answer_source") or "unknown"),
                    "image_type": str(r.get("image_type") or "unknown"),
                    "element": el_str,
                    "supervision_type": "answer_level_vi_qa",
                }
            )

    uf = _build_union_find(all_rows)
    for r in all_rows:
        r["image_group_id"] = hashlib.sha1(uf[r["image_paths"][0]].encode("utf-8")).hexdigest()[:12]

    dev60_groups = {uf[im] for im in dev60_imgs if im in uf}
    pilot_groups = {uf[im] for im in pilot_imgs if im in uf}
    test_groups = {uf[im] for im in test_imgs if im in uf}

    # Independent val_300: disjoint from dev_60, pilot_1600, and official test groups!
    val_pool_single = [r for r in all_rows if r["kind"] == "single" and uf[r["image_paths"][0]] not in (dev60_groups | pilot_groups | test_groups)]
    val_pool_multi = [r for r in all_rows if r["kind"] == "multi" and uf[r["image_paths"][0]] not in (dev60_groups | pilot_groups | test_groups)]

    val_single_quotas = {"image-span": 38, "question-span": 37, "multi-span": 38, "non-extractive": 37}
    val_multi_quotas = {"Multi-Image Spans": 70, "Non-Span": 45, "Cross-Image Synthesis": 35}

    # Pick val_300 at group granularity so no group splits across val_300 and train_exp_a_4800.
    val_single = _stratified_pick(val_pool_single, 150, val_single_quotas, rng)
    val_multi = _stratified_pick(val_pool_multi, 150, val_multi_quotas, rng)
    val_rows = val_single + val_multi
    for r in val_rows:
        r["split"] = "val_300"
    val_groups = {uf[im] for r in val_rows for im in r["image_paths"]}

    # Train pool: disjoint from val_300, dev_60, and official test groups.
    excluded_train_groups = val_groups | dev60_groups | test_groups
    train_pool_single = [r for r in all_rows if r["kind"] == "single" and uf[r["image_paths"][0]] not in excluded_train_groups]
    train_pool_multi = [r for r in all_rows if r["kind"] == "multi" and uf[r["image_paths"][0]] not in excluded_train_groups]

    # Slightly upweight weaker official answer_source buckets (multi-span, non-extractive, Cross-Image Synthesis).
    train_single_quotas = {"image-span": 500, "question-span": 500, "multi-span": 750, "non-extractive": 650}
    train_multi_quotas = {"Multi-Image Spans": 1150, "Non-Span": 650, "Cross-Image Synthesis": 600}

    train_single = _stratified_pick(train_pool_single, 2400, train_single_quotas, rng)
    train_multi = _stratified_pick(train_pool_multi, 2400, train_multi_quotas, rng)
    train_rows = train_single + train_multi
    rng.shuffle(train_rows)
    for r in train_rows:
        r["split"] = "train_exp_a_4800"

    train_imgs = {im for r in train_rows for im in r["image_paths"]}
    val_imgs = {im for r in val_rows for im in r["image_paths"]}
    assert not (train_imgs & val_imgs), "train/val image overlap!"
    assert not (train_imgs & dev60_imgs), "train/dev60 image overlap!"
    assert not (train_imgs & test_imgs), "train/test image overlap!"
    assert not (val_imgs & pilot_imgs), "val/pilot1600 image overlap!"
    assert not (val_imgs & dev60_imgs), "val/dev60 image overlap!"
    assert not (val_imgs & test_imgs), "val/test image overlap!"

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    p_val = OUT_DIR / "val_300.jsonl"
    p_train = OUT_DIR / "train_exp_a_4800.jsonl"
    _write_jsonl(p_val, val_rows)
    _write_jsonl(p_train, train_rows)

    manifest = {
        "schema_version": 2,
        "dataset": "viinfographicvqa",
        "source_revision": DATASET_REV,
        "seed": SEED,
        "counts": {
            "source_total": len(single_raw) + len(multi_raw),
            "valid_total": len(all_rows),
            "val_300_total": len(val_rows),
            "val_300_single": len(val_single),
            "val_300_multi": len(val_multi),
            "train_exp_a_total": len(train_rows),
            "train_exp_a_single": len(train_single),
            "train_exp_a_multi": len(train_multi),
            "train_unique_images": len(train_imgs),
            "val_unique_images": len(val_imgs),
            "train_val_overlap": len(train_imgs & val_imgs),
            "train_dev60_overlap": len(train_imgs & dev60_imgs),
            "train_test_overlap": len(train_imgs & test_imgs),
            "val_pilot_overlap": len(val_imgs & pilot_imgs),
        },
        "train_answer_source_dist": dict(Counter(r["answer_source"] for r in train_rows).most_common()),
        "val_answer_source_dist": dict(Counter(r["answer_source"] for r in val_rows).most_common()),
        "sha256": {
            "val_300.jsonl": _sha256_file(p_val),
            "train_exp_a_4800.jsonl": _sha256_file(p_train),
        },
    }
    p_manifest = OUT_DIR / "exp_a_manifest.json"
    p_manifest.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
