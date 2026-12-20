"""Canonical ViInfographicVQA corpus manifest builder (exact sample IDs & ordering SHA-256).

Reconstructs exact historical exposure of E1 (pilot_1600) and Experiment A (3,200 new samples),
excludes all connected image groups touching val_300, dev_60, and official test, and writes
immutable ordered manifests for full-corpus continuation training.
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
LEGACY_PREP_DIR = Path("data/prepared/qlora_viinfographic")
EXP_A_DIR = Path("data/prepared/exp_a_viinfographic")
OUT_DIR = Path("data/prepared/canonical_corpus")


def _sha256_file(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _sha256_ordered_ids(qids: list[str]) -> str:
    return hashlib.sha256("\n".join(qids).encode("utf-8")).hexdigest()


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
        find(imgs[0])
        for im in imgs[1:]:
            union(imgs[0], im)
    return {k: find(k) for k in list(parent.keys())}


def _stratified_pick(rows: list[dict[str, Any]], total: int, quotas: dict[str, int], rng: random.Random) -> list[dict[str, Any]]:
    by_src: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_src[r["answer_source"]].append(r)
    for lst in by_src.values():
        rng.shuffle(lst)
    picked: list[dict[str, Any]] = []
    used: set[str] = set()
    for src, q in quotas.items():
        for r in by_src.get(src, [])[:q]:
            picked.append(r)
            used.add(r["question_id"])
    if len(picked) < total:
        rest = [r for r in rows if r["question_id"] not in used]
        rng.shuffle(rest)
        picked.extend(rest[: total - len(picked)])
    rng.shuffle(picked)
    return picked[:total]


def main() -> None:
    single_raw = json.loads((RAW_DATA_DIR / "single_train.json").read_text(encoding="utf-8"))
    multi_raw = json.loads((RAW_DATA_DIR / "multi_train.json").read_text(encoding="utf-8"))
    single_test = json.loads((RAW_DATA_DIR / "single_test.json").read_text(encoding="utf-8"))
    multi_test = json.loads((RAW_DATA_DIR / "multi_test.json").read_text(encoding="utf-8"))

    test_imgs = {str(r["image_path"]).replace("\\", "/") for r in single_test}
    for r in multi_test:
        test_imgs.update(str(p).replace("\\", "/") for p in r.get("image_paths", []))

    dev60 = _load_jsonl(LEGACY_PREP_DIR / "dev_60.jsonl")
    pilot1600 = _load_jsonl(LEGACY_PREP_DIR / "train_pilot_1600.jsonl")
    val300 = _load_jsonl(EXP_A_DIR / "val_300.jsonl")

    dev60_imgs = {im for r in dev60 for im in r["image_paths"]}
    pilot_imgs = {im for r in pilot1600 for im in r["image_paths"]}
    val_imgs = {im for r in val300 for im in r["image_paths"]}

    all_rows: list[dict[str, Any]] = []
    for kind, src_rows in (("single", single_raw), ("multi", multi_raw)):
        for r in src_rows:
            imgs = [str(r["image_path"]).replace("\\", "/")] if kind == "single" else [str(p).replace("\\", "/") for p in r.get("image_paths", [])]
            q = str(r.get("question", "")).strip()
            a = str(r.get("answer", "")).strip()
            if not imgs or not q or not a:
                continue
            el = r.get("element")
            el_str = ", ".join(str(x) for x in el) if isinstance(el, list) else (str(el) if el is not None else "")
            all_rows.append(
                {
                    "schema_version": 2,
                    "dataset": "viinfographicvqa",
                    "source_revision": DATASET_REV,
                    "question_id": f"{kind}::{r['question_id']}",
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

    dev_groups = {uf[im] for im in dev60_imgs if im in uf}
    val_groups = {uf[im] for im in val_imgs if im in uf}
    test_groups = {uf[im] for im in test_imgs if im in uf}
    pilot_groups = {uf[im] for im in pilot_imgs if im in uf}

    excl_groups = dev_groups | val_groups | test_groups
    eligible_rows = [r for r in all_rows if uf[r["image_paths"][0]] not in excl_groups]

    # Exact E1 (1,600) exposure IDs
    e1_qids = {f"{r['kind']}::{str(r['question_id']).split(':')[-1]}" for r in pilot1600}
    e1_rows = [r for r in eligible_rows if r["question_id"] in e1_qids]

    # Exact Experiment A (3,200 new samples) reconstruction matching exp_a_train_and_eval.py SEED=42
    rng = random.Random(SEED)
    # Mirror val_300 draws so RNG state matches exp_a_train_and_eval.py identically.
    val_excl = dev_groups | pilot_groups | test_groups
    _ = _stratified_pick([r for r in all_rows if r["kind"] == "single" and uf[r["image_paths"][0]] not in val_excl], 150, {"image-span": 38, "question-span": 37, "multi-span": 38, "non-extractive": 37}, rng)
    _ = _stratified_pick([r for r in all_rows if r["kind"] == "multi" and uf[r["image_paths"][0]] not in val_excl], 150, {"Multi-Image Spans": 70, "Non-Span": 45, "Cross-Image Synthesis": 35}, rng)
    tr_excl = val_groups | dev_groups | pilot_groups | test_groups
    exp_a_s = _stratified_pick([r for r in all_rows if r["kind"] == "single" and uf[r["image_paths"][0]] not in tr_excl], 1600, {"image-span": 320, "question-span": 320, "multi-span": 520, "non-extractive": 440}, rng)
    exp_a_m = _stratified_pick([r for r in all_rows if r["kind"] == "multi" and uf[r["image_paths"][0]] not in tr_excl], 1600, {"Multi-Image Spans": 760, "Non-Span": 440, "Cross-Image Synthesis": 400}, rng)
    exp_a_rows = exp_a_s + exp_a_m
    rng.shuffle(exp_a_rows)
    exp_a_qids = {r["question_id"] for r in exp_a_rows}

    exposed_qids = e1_qids | exp_a_qids
    unseen_rows = [r for r in eligible_rows if r["question_id"] not in exposed_qids]
    # Deterministic, shuffled order for continuation training (single/multi interleaved).
    order_rng = random.Random(SEED)
    order_rng.shuffle(unseen_rows)

    eligible_imgs = {im for r in eligible_rows for im in r["image_paths"]}
    assert not (eligible_imgs & dev60_imgs)
    assert not (eligible_imgs & val_imgs)
    assert not (eligible_imgs & test_imgs)
    assert not (e1_qids & exp_a_qids)
    assert len(eligible_rows) == len(e1_rows) + len(exp_a_rows) + len(unseen_rows)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    p_eligible = OUT_DIR / "eligible_full.jsonl"
    p_e1 = OUT_DIR / "exposed_e1_1600.jsonl"
    p_expa = OUT_DIR / "exposed_exp_a_3200.jsonl"
    p_unseen = OUT_DIR / "unseen_remaining.jsonl"
    p_val = OUT_DIR / "val_300.jsonl"
    p_dev = OUT_DIR / "dev_60.jsonl"
    for fp, data in (
        (p_eligible, eligible_rows),
        (p_e1, e1_rows),
        (p_expa, exp_a_rows),
        (p_unseen, unseen_rows),
        (p_val, val300),
        (p_dev, dev60),
    ):
        _write_jsonl(fp, data)

    manifest = {
        "schema_version": 3,
        "dataset": "viinfographicvqa",
        "source_revision": DATASET_REV,
        "seed": SEED,
        "counts": {
            "raw_official_train": len(single_raw) + len(multi_raw),
            "valid_train": len(all_rows),
            "eligible_full": len(eligible_rows),
            "exposed_e1": len(e1_rows),
            "exposed_exp_a": len(exp_a_rows),
            "total_exposed_so_far": len(e1_rows) + len(exp_a_rows),
            "unseen_remaining": len(unseen_rows),
            "unseen_single": sum(1 for r in unseen_rows if r["kind"] == "single"),
            "unseen_multi": sum(1 for r in unseen_rows if r["kind"] == "multi"),
            "val_300": len(val300),
            "dev_60": len(dev60),
            "eligible_dev_overlap": 0,
            "eligible_val_overlap": 0,
            "eligible_test_overlap": 0,
        },
        "unseen_by_answer_source": dict(Counter(r["answer_source"] for r in unseen_rows).most_common()),
        "ordered_qid_sha256": {
            "eligible_full": _sha256_ordered_ids([r["question_id"] for r in eligible_rows]),
            "exposed_e1": _sha256_ordered_ids([r["question_id"] for r in e1_rows]),
            "exposed_exp_a": _sha256_ordered_ids([r["question_id"] for r in exp_a_rows]),
            "unseen_remaining": _sha256_ordered_ids([r["question_id"] for r in unseen_rows]),
        },
        "file_sha256": {
            p.name: _sha256_file(p) for p in (p_eligible, p_e1, p_expa, p_unseen, p_val, p_dev)
        },
    }
    p_manifest = OUT_DIR / "canonical_manifest.json"
    p_manifest.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
