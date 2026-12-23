"""Deterministic reconstruction of canonical ViInfographicVQA splits and unseen corpus.

Enables reproducible full-corpus continuation training on any host (local or cloud)
from the pinned Hugging Face annotation JSONs plus dev_60.jsonl and train_pilot_1600.jsonl,
verifying zero connected-image-group overlap with dev_60, val_300, and official test.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

SEED = 42
DATASET_REPO = "duytranus/ViInfographicVQA"
DATASET_REV = "db06072eb8a65c0fd1ab37e8f1c7a30307baa9c2"
ANNOTATION_FILES = (
    "data/single_train.json",
    "data/multi_train.json",
    "data/single_test.json",
    "data/multi_test.json",
)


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


def _stratified_pick(
    rows: list[dict[str, Any]],
    total: int,
    quotas: dict[str, int],
    rng: random.Random,
) -> list[dict[str, Any]]:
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


def download_viinfographic_annotations(
    dest_dir: Path,
    revision: str = DATASET_REV,
    *,
    include_images: bool = False,
) -> Path:
    """Download pinned ViInfographicVQA annotation JSONs (and optionally all images) from HF Hub."""
    from huggingface_hub import hf_hub_download, snapshot_download

    if include_images:
        snapshot_download(
            repo_id=DATASET_REPO,
            repo_type="dataset",
            revision=revision,
            local_dir=str(dest_dir),
            allow_patterns=["data/*.json", "images/*"],
        )
        return dest_dir / "data"

    data_dir = dest_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    for rel in ANNOTATION_FILES:
        hf_hub_download(
            repo_id=DATASET_REPO,
            repo_type="dataset",
            filename=rel,
            revision=revision,
            local_dir=str(dest_dir),
        )
    return data_dir


def _normalize_raw_splits(
    single_raw: list[dict[str, Any]], multi_raw: list[dict[str, Any]], revision: str
) -> list[dict[str, Any]]:
    all_rows: list[dict[str, Any]] = []
    for kind, src_rows in (("single", single_raw), ("multi", multi_raw)):
        for r in src_rows:
            imgs = (
                [str(r["image_path"]).replace("\\", "/")]
                if kind == "single"
                else [str(p).replace("\\", "/") for p in r.get("image_paths", [])]
            )
            q, a = str(r.get("question", "")).strip(), str(r.get("answer", "")).strip()
            if not imgs or not q or not a:
                continue
            el = r.get("element")
            el_str = ", ".join(str(x) for x in el) if isinstance(el, list) else (str(el) if el is not None else "")
            all_rows.append(
                {
                    "schema_version": 2,
                    "dataset": "viinfographicvqa",
                    "source_revision": revision,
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
    return all_rows


def _partition_unseen_splits(
    all_rows: list[dict[str, Any]],
    uf: dict[str, str],
    dev_groups: set[str],
    pilot_groups: set[str],
    test_groups: set[str],
    pilot1600: list[dict[str, Any]],
    val300_path: Path | None,
    seed: int,
) -> tuple[
    list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]
]:
    rng = random.Random(seed)
    val_excl = dev_groups | pilot_groups | test_groups
    val_s = _stratified_pick(
        [r for r in all_rows if r["kind"] == "single" and uf[r["image_paths"][0]] not in val_excl],
        150,
        {"image-span": 38, "question-span": 37, "multi-span": 38, "non-extractive": 37},
        rng,
    )
    val_m = _stratified_pick(
        [r for r in all_rows if r["kind"] == "multi" and uf[r["image_paths"][0]] not in val_excl],
        150,
        {"Multi-Image Spans": 70, "Non-Span": 45, "Cross-Image Synthesis": 35},
        rng,
    )
    val300 = _load_jsonl(val300_path) if val300_path is not None else (val_s + val_m)
    val_groups = {uf[im] for r in val300 for im in r["image_paths"] if im in uf}
    excl_groups = dev_groups | val_groups | test_groups
    eligible_rows = [r for r in all_rows if uf[r["image_paths"][0]] not in excl_groups]
    e1_qids = {f"{r['kind']}::{str(r['question_id']).split(':')[-1]}" for r in pilot1600}
    e1_rows = [r for r in eligible_rows if r["question_id"] in e1_qids]

    tr_excl = val_groups | dev_groups | pilot_groups | test_groups
    exp_a_s = _stratified_pick(
        [r for r in all_rows if r["kind"] == "single" and uf[r["image_paths"][0]] not in tr_excl],
        1600,
        {"image-span": 320, "question-span": 320, "multi-span": 520, "non-extractive": 440},
        rng,
    )
    exp_a_m = _stratified_pick(
        [r for r in all_rows if r["kind"] == "multi" and uf[r["image_paths"][0]] not in tr_excl],
        1600,
        {"Multi-Image Spans": 760, "Non-Span": 440, "Cross-Image Synthesis": 400},
        rng,
    )
    exp_a_rows = exp_a_s + exp_a_m
    rng.shuffle(exp_a_rows)
    exp_a_qids = {r["question_id"] for r in exp_a_rows}
    if e1_qids & exp_a_qids:
        raise RuntimeError("Overlap detected between E1 and Experiment A exposed question IDs")
    unseen_rows = [r for r in eligible_rows if r["question_id"] not in (e1_qids | exp_a_qids)]
    random.Random(seed).shuffle(unseen_rows)
    return val300, eligible_rows, e1_rows, exp_a_rows, unseen_rows


def build_canonical_unseen_manifest(
    raw_data_dir: Path,
    dev60_path: Path,
    pilot1600_path: Path,
    out_dir: Path,
    *,
    val300_path: Path | None = None,
    seed: int = SEED,
    revision: str = DATASET_REV,
) -> tuple[Path, dict[str, Any]]:
    """Reconstruct exact eligible/exposed/unseen splits and write canonical_manifest.json."""
    single_raw = json.loads((raw_data_dir / "single_train.json").read_text(encoding="utf-8"))
    multi_raw = json.loads((raw_data_dir / "multi_train.json").read_text(encoding="utf-8"))
    single_test = json.loads((raw_data_dir / "single_test.json").read_text(encoding="utf-8"))
    multi_test = json.loads((raw_data_dir / "multi_test.json").read_text(encoding="utf-8"))

    test_imgs = {str(r["image_path"]).replace("\\", "/") for r in single_test}
    for r in multi_test:
        test_imgs.update(str(p).replace("\\", "/") for p in r.get("image_paths", []))
    dev60, pilot1600 = _load_jsonl(dev60_path), _load_jsonl(pilot1600_path)
    dev60_imgs = {im for r in dev60 for im in r["image_paths"]}
    pilot_imgs = {im for r in pilot1600 for im in r["image_paths"]}

    all_rows = _normalize_raw_splits(single_raw, multi_raw, revision)
    uf = _build_union_find(all_rows)
    for r in all_rows:
        r["image_group_id"] = hashlib.sha1(uf[r["image_paths"][0]].encode("utf-8")).hexdigest()[:12]

    dev_groups = {uf[im] for im in dev60_imgs if im in uf}
    pilot_groups = {uf[im] for im in pilot_imgs if im in uf}
    test_groups = {uf[im] for im in test_imgs if im in uf}
    val300, eligible_rows, e1_rows, exp_a_rows, unseen_rows = _partition_unseen_splits(
        all_rows, uf, dev_groups, pilot_groups, test_groups, pilot1600, val300_path, seed
    )

    val_imgs = {im for r in val300 for im in r["image_paths"]}
    eligible_imgs = {im for r in eligible_rows for im in r["image_paths"]}
    if (eligible_imgs & dev60_imgs) or (eligible_imgs & val_imgs) or (eligible_imgs & test_imgs):
        raise RuntimeError("Leakage detected between eligible training images and dev/val/test")
    if len(eligible_rows) != len(e1_rows) + len(exp_a_rows) + len(unseen_rows):
        raise RuntimeError("Eligible partition count mismatch")

    out_dir.mkdir(parents=True, exist_ok=True)
    paths = (
        out_dir / "eligible_full.jsonl",
        out_dir / "exposed_e1_1600.jsonl",
        out_dir / "exposed_exp_a_3200.jsonl",
        out_dir / "unseen_remaining.jsonl",
        out_dir / "val_300.jsonl",
        out_dir / "dev_60.jsonl",
    )
    for fp, data in zip(paths, (eligible_rows, e1_rows, exp_a_rows, unseen_rows, val300, dev60), strict=True):
        _write_jsonl(fp, data)

    manifest = {
        "schema_version": 3,
        "dataset": "viinfographicvqa",
        "source_revision": revision,
        "seed": seed,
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
        "sha256": {p.name: _sha256_file(p) for p in paths},
    }
    p_manifest = out_dir / "canonical_manifest.json"
    p_manifest.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return p_manifest, manifest
