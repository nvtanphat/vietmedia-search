"""Deterministic reconstruction of canonical ViInfographicVQA splits and unseen corpus.

Enables reproducible full-corpus continuation training on any host (local or cloud)
from the pinned Hugging Face annotation JSONs plus dev_60.jsonl and train_pilot_1600.jsonl,
verifying zero connected-image-group overlap with dev_60, val_300, and official test.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

from .unseen_corpus_io import write_manifest_payload

SEED = 42
DATASET_REPO = "duytranus/ViInfographicVQA"
DATASET_REV = "db06072eb8a65c0fd1ab37e8f1c7a30307baa9c2"
ANNOTATION_FILES = (
    "data/single_train.json",
    "data/multi_train.json",
    "data/single_test.json",
    "data/multi_test.json",
)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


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


def _format_element_str(el: Any) -> str:
    if isinstance(el, list):
        return ", ".join(str(x) for x in el)
    return str(el) if el is not None else ""


def _normalize_single_raw_row(r: dict[str, Any], kind: str, revision: str) -> dict[str, Any] | None:
    if kind == "single":
        imgs = [str(r["image_path"]).replace("\\", "/")]
    else:
        imgs = [str(p).replace("\\", "/") for p in r.get("image_paths", [])]
    q, a = str(r.get("question", "")).strip(), str(r.get("answer", "")).strip()
    if not imgs or not q or not a:
        return None
    return {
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
        "element": _format_element_str(r.get("element")),
        "supervision_type": "answer_level_vi_qa",
    }


def _normalize_raw_splits(
    single_raw: list[dict[str, Any]], multi_raw: list[dict[str, Any]], revision: str
) -> list[dict[str, Any]]:
    all_rows: list[dict[str, Any]] = []
    for kind, src_rows in (("single", single_raw), ("multi", multi_raw)):
        for r in src_rows:
            row = _normalize_single_raw_row(r, kind, revision)
            if row is not None:
                all_rows.append(row)
    return all_rows


def _pick_by_kind_and_excl(
    all_rows: list[dict[str, Any]],
    uf: dict[str, str],
    excl: set[str],
    single_n: int,
    single_q: dict[str, int],
    multi_n: int,
    multi_q: dict[str, int],
    rng: random.Random,
) -> list[dict[str, Any]]:
    s_pool = [r for r in all_rows if r["kind"] == "single" and uf[r["image_paths"][0]] not in excl]
    m_pool = [r for r in all_rows if r["kind"] == "multi" and uf[r["image_paths"][0]] not in excl]
    return _stratified_pick(s_pool, single_n, single_q, rng) + _stratified_pick(m_pool, multi_n, multi_q, rng)


def _select_val_and_exposed_qids(
    all_rows: list[dict[str, Any]],
    uf: dict[str, str],
    dev_groups: set[str],
    pilot_groups: set[str],
    test_groups: set[str],
    pilot1600: list[dict[str, Any]],
    val300_path: Path | None,
    rng: random.Random,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], set[str], list[dict[str, Any]]]:
    val_picked = _pick_by_kind_and_excl(
        all_rows,
        uf,
        dev_groups | pilot_groups | test_groups,
        150,
        {"image-span": 38, "question-span": 37, "multi-span": 38, "non-extractive": 37},
        150,
        {"Multi-Image Spans": 70, "Non-Span": 45, "Cross-Image Synthesis": 35},
        rng,
    )
    val300 = _load_jsonl(val300_path) if val300_path is not None else val_picked
    val_groups = _collect_image_groups(val300, uf)
    eligible_rows = [r for r in all_rows if uf[r["image_paths"][0]] not in (dev_groups | val_groups | test_groups)]
    e1_qids = {f"{r['kind']}::{str(r['question_id']).split(':')[-1]}" for r in pilot1600}
    e1_rows = [r for r in eligible_rows if r["question_id"] in e1_qids]
    exp_a_rows = _pick_by_kind_and_excl(
        all_rows,
        uf,
        val_groups | dev_groups | pilot_groups | test_groups,
        1600,
        {"image-span": 320, "question-span": 320, "multi-span": 520, "non-extractive": 440},
        1600,
        {"Multi-Image Spans": 760, "Non-Span": 440, "Cross-Image Synthesis": 400},
        rng,
    )
    rng.shuffle(exp_a_rows)
    return val300, eligible_rows, e1_qids, e1_rows, exp_a_rows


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
    val300, eligible_rows, e1_qids, e1_rows, exp_a_rows = _select_val_and_exposed_qids(
        all_rows, uf, dev_groups, pilot_groups, test_groups, pilot1600, val300_path, random.Random(seed)
    )
    exp_a_qids = {r["question_id"] for r in exp_a_rows}
    if e1_qids & exp_a_qids:
        raise RuntimeError("Overlap detected between E1 and Experiment A exposed question IDs")
    seen_qids = e1_qids | exp_a_qids
    unseen_rows = [r for r in eligible_rows if r["question_id"] not in seen_qids]
    random.Random(seed).shuffle(unseen_rows)
    return val300, eligible_rows, e1_rows, exp_a_rows, unseen_rows


def _collect_image_groups(rows: list[dict[str, Any]], uf: dict[str, str]) -> set[str]:
    groups: set[str] = set()
    for r in rows:
        for im in r["image_paths"]:
            if im in uf:
                groups.add(uf[im])
    return groups


def _collect_paths(rows: list[dict[str, Any]]) -> set[str]:
    return {im for r in rows for im in r["image_paths"]}


def _validate_zero_leakage(
    eligible_rows: list[dict[str, Any]],
    e1_rows: list[dict[str, Any]],
    exp_a_rows: list[dict[str, Any]],
    unseen_rows: list[dict[str, Any]],
    dev60: list[dict[str, Any]],
    val300: list[dict[str, Any]],
    test_imgs: set[str],
) -> None:
    eligible_imgs = _collect_paths(eligible_rows)
    if (
        (eligible_imgs & _collect_paths(dev60))
        or (eligible_imgs & _collect_paths(val300))
        or (eligible_imgs & test_imgs)
    ):
        raise RuntimeError("Leakage detected between eligible training images and dev/val/test")
    if len(eligible_rows) != len(e1_rows) + len(exp_a_rows) + len(unseen_rows):
        raise RuntimeError("Eligible partition count mismatch")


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
    test_imgs.update(str(p).replace("\\", "/") for r in multi_test for p in r.get("image_paths", []))
    dev60, pilot1600 = _load_jsonl(dev60_path), _load_jsonl(pilot1600_path)
    all_rows = _normalize_raw_splits(single_raw, multi_raw, revision)
    uf = _build_union_find(all_rows)
    for r in all_rows:
        r["image_group_id"] = hashlib.sha1(uf[r["image_paths"][0]].encode("utf-8")).hexdigest()[:12]
    val300, eligible_rows, e1_rows, exp_a_rows, unseen_rows = _partition_unseen_splits(
        all_rows,
        uf,
        _collect_image_groups(dev60, uf),
        _collect_image_groups(pilot1600, uf),
        {uf[im] for im in test_imgs if im in uf},
        pilot1600,
        val300_path,
        seed,
    )
    _validate_zero_leakage(eligible_rows, e1_rows, exp_a_rows, unseen_rows, dev60, val300, test_imgs)
    splits = (all_rows, eligible_rows, e1_rows, exp_a_rows, unseen_rows, val300, dev60)
    return write_manifest_payload(out_dir, len(single_raw) + len(multi_raw), splits, seed, revision)
