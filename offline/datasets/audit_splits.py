"""Per-dataset split auditing and cross-split leakage detection."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

from .audit_io import (
    inspect_image_header,
    load_json,
    normalize_vi_text,
    probe_media_ffprobe,
    sha256_file,
    split_and_dedup_captions,
)

PINNED_DATASETS: dict[str, dict[str, Any]] = {
    "openviic": {
        "source": "https://github.com/nghiangh/UIT-OpenViIC-dataset",
        "revision": "official-gdrive-json-v1",
        "task": "image_retrieval",
        "rights_status": "unreviewed",
        "external_api_rights": "not_applicable",
    },
    "msvd_vi": {
        "source": "https://huggingface.co/datasets/NTQAI/MSVD-Video-Captioning-Vi",
        "revision": "aebe0f58168ce426ead23bb41c87dee3e6e1dd37",
        "task": "clip_retrieval",
        "rights_status": "unreviewed",
        "external_api_rights": "not_applicable",
    },
    "viinfographicvqa": {
        "source": "https://huggingface.co/datasets/duytranus/ViInfographicVQA",
        "revision": "db06072eb8a65c0fd1ab37e8f1c7a30307baa9c2",
        "task": "grounded_qa",
        "rights_status": "unreviewed",
        "external_api_rights": "unreviewed",
    },
}


def _build_image_manifest_entry(
    dataset: str, img_path: Path, upstream_id: str, split: str, rights_status: str, caption_count: int = 0
) -> tuple[dict[str, Any], int, int]:
    exists = img_path.is_file()
    decode_status = inspect_image_header(img_path) if exists else "missing"
    entry = {
        "dataset": dataset,
        "dataset_version": PINNED_DATASETS[dataset]["revision"],
        "upstream_id": upstream_id,
        "source_group": upstream_id,
        "split": split,
        "license_status": rights_status,
        "sha256": sha256_file(img_path) if exists else None,
        "size": img_path.stat().st_size if exists else 0,
        "local_path": str(img_path) if exists else "",
        "duration_ms": None,
        "has_video": False,
        "has_audio": False,
        "decode_status": decode_status,
        "caption_count": caption_count,
    }
    return entry, int(not exists), int(exists and decode_status != "ok")


def _append_caption_samples(
    dataset: str,
    split: str,
    doc_id: str,
    caps: list[dict[str, str]],
    qrels: list[dict[str, str]],
    caption_samples: list[dict[str, Any]],
) -> None:
    for idx, cap in enumerate(caps):
        qrels.append(
            {
                "query_id": f"{dataset}:{split}:{doc_id}:c{idx}",
                "doc_id": doc_id,
                "relevance": "1",
                "dataset": dataset,
                "split": split,
            }
        )
        caption_samples.append(
            {"dataset": dataset, "split": split, "id": doc_id, "raw": cap["raw"], "normalized": cap["normalized"]}
        )


def audit_openviic(raw_dir: Path, rights_status: str) -> dict[str, Any]:
    """Audit UIT-OpenViIC split JSONs (train/dev/test) and referenced image files."""
    manifest, qrels, caption_samples, splits = [], [], [], {}
    missing = decode_failed = 0
    for split in ("train", "dev", "test"):
        json_path = raw_dir / f"{split}.json"
        if not json_path.is_file():
            continue
        data = load_json(json_path)
        split_ids = sorted(data.keys())
        for img_name in split_ids:
            entry = data[img_name]
            caps = split_and_dedup_captions(img_name, list(entry["captions"] if isinstance(entry, dict) else entry))
            _append_caption_samples("openviic", split, img_name, caps, qrels, caption_samples)
            m_entry, miss, fail = _build_image_manifest_entry(
                "openviic", raw_dir / "images" / img_name, img_name, split, rights_status, len(caps)
            )
            missing += miss
            decode_failed += fail
            manifest.append(m_entry)
        splits[split] = split_ids
    return {
        "dataset": "openviic",
        "present": bool(splits),
        "manifest": manifest,
        "qrels": qrels,
        "splits": splits,
        "caption_samples": caption_samples,
        "missing_count": missing,
        "decode_failed_count": decode_failed,
    }


def _audit_msvd_row(
    raw_dir: Path, row: dict[str, Any], rights_status: str
) -> tuple[dict[str, Any], list[dict[str, str]], dict[str, int]]:
    video_rel, split = row["video"], row.get("split", "unsplit")
    video_path = raw_dir / video_rel
    exists = video_path.is_file()
    probe = (
        probe_media_ffprobe(video_path)
        if exists
        else {"decode_status": "missing", "duration_ms": None, "has_video": None, "has_audio": None}
    )
    caps = split_and_dedup_captions(video_rel, list(row.get("captions", [])))
    entry = {
        "dataset": "msvd_vi",
        "dataset_version": PINNED_DATASETS["msvd_vi"]["revision"],
        "upstream_id": video_rel,
        "source_group": row.get("url") or video_rel,
        "split": split,
        "license_status": rights_status,
        "sha256": sha256_file(video_path) if exists else None,
        "size": video_path.stat().st_size if exists else 0,
        "local_path": str(video_path) if exists else "",
        "duration_ms": probe["duration_ms"],
        "has_video": probe["has_video"],
        "has_audio": probe["has_audio"],
        "decode_status": probe["decode_status"],
        "caption_count": len(caps),
    }
    flags = {
        "missing": int(not exists),
        "decode_failed": int(exists and probe["decode_status"] not in ("ok", "ffprobe_unavailable")),
        "no_audio": int(probe.get("has_audio") is False),
    }
    return entry, caps, flags


def audit_msvd_vi(raw_dir: Path, rights_status: str) -> dict[str, Any]:
    """Audit MSVD-Vi rows JSON (exported from train.parquet) and video clips."""
    rows_path = raw_dir / "rows.json"
    if not rows_path.is_file():
        return {
            "dataset": "msvd_vi",
            "present": False,
            "manifest": [],
            "qrels": [],
            "splits": {},
            "caption_samples": [],
            "missing_count": 0,
            "decode_failed_count": 0,
        }
    manifest, qrels, caption_samples = [], [], []
    splits: dict[str, list[str]] = defaultdict(list)
    missing = decode_failed = no_audio = 0
    for row in load_json(rows_path):
        entry, caps, flags = _audit_msvd_row(raw_dir, row, rights_status)
        _append_caption_samples("msvd_vi", entry["split"], entry["upstream_id"], caps, qrels, caption_samples)
        splits[entry["split"]].append(entry["upstream_id"])
        manifest.append(entry)
        missing, decode_failed, no_audio = (
            missing + flags["missing"],
            decode_failed + flags["decode_failed"],
            no_audio + flags["no_audio"],
        )
    return {
        "dataset": "msvd_vi",
        "present": True,
        "manifest": manifest,
        "qrels": qrels,
        "splits": dict(splits),
        "caption_samples": caption_samples,
        "missing_count": missing,
        "decode_failed_count": decode_failed,
        "no_audio_count": no_audio,
    }


def _append_vi_img_entry(
    raw_dir: Path,
    img_ref: str,
    split: str,
    rights_status: str,
    seen_images: dict[str, dict[str, Any]],
    manifest: list[dict[str, Any]],
    splits: dict[str, list[str]],
) -> tuple[int, int]:
    if img_ref in seen_images:
        return 0, 0
    entry, miss, fail = _build_image_manifest_entry(
        "viinfographicvqa", raw_dir / img_ref, img_ref, split, rights_status
    )
    seen_images[img_ref] = entry
    manifest.append(entry)
    splits[split].append(img_ref)
    return miss, fail


def _audit_vi_split(
    raw_dir: Path,
    kind: str,
    split: str,
    rights_status: str,
    seen_images: dict[str, dict[str, Any]],
    manifest: list[dict[str, Any]],
    qrels: list[dict[str, str]],
    qa_samples: dict[str, list[dict[str, Any]]],
    splits: dict[str, list[str]],
) -> tuple[int, int]:
    missing = decode_failed = 0
    for row in load_json(raw_dir / "data" / f"{kind}_{split}.json"):
        qid = str(row["question_id"])
        img_refs = [row["image_path"]] if kind == "single" else list(row["image_paths"])
        for img_ref in img_refs:
            qrels.append(
                {
                    "query_id": f"viinfographicvqa:{kind}:{split}:{qid}",
                    "doc_id": img_ref,
                    "relevance": "1",
                    "dataset": "viinfographicvqa",
                    "split": split,
                }
            )
            miss, fail = _append_vi_img_entry(raw_dir, img_ref, split, rights_status, seen_images, manifest, splits)
            missing += miss
            decode_failed += fail
        qa_samples[kind].append(
            {
                "question_id": qid,
                "split": split,
                "question": normalize_vi_text(str(row["question"])),
                "answer": normalize_vi_text(str(row["answer"])),
                "image_count": len(img_refs),
            }
        )
    return missing, decode_failed


def audit_viinfographicvqa(raw_dir: Path, rights_status: str) -> dict[str, Any]:
    """Audit ViInfographicVQA single/multi train & test JSONs and referenced images."""
    manifest, qrels, seen_images = [], [], {}
    qa_samples: dict[str, list[dict[str, Any]]] = {"single": [], "multi": []}
    splits: dict[str, list[str]] = defaultdict(list)
    missing = decode_failed = 0
    present = False
    for kind in ("single", "multi"):
        for split in ("train", "test"):
            if (raw_dir / "data" / f"{kind}_{split}.json").is_file():
                present = True
                miss, fail = _audit_vi_split(
                    raw_dir, kind, split, rights_status, seen_images, manifest, qrels, qa_samples, splits
                )
                missing, decode_failed = missing + miss, decode_failed + fail
    return {
        "dataset": "viinfographicvqa",
        "present": present,
        "manifest": manifest,
        "qrels": qrels,
        "splits": dict(splits),
        "qa_samples": qa_samples,
        "missing_count": missing,
        "decode_failed_count": decode_failed,
    }


def detect_cross_split_leakage(manifest: list[dict[str, Any]]) -> dict[str, Any]:
    """Detect exact SHA-256 and source_group overlaps across splits within each dataset."""
    out: dict[str, Any] = {}
    for key, prefix in (("sha256", "exact_sha256"), ("source_group", "source_group")):
        by_key: dict[tuple[str, str], set[str]] = defaultdict(set)
        for row in manifest:
            if row.get(key):
                by_key[(row["dataset"], row[key])].add(row["split"])
        leaks = [
            {"dataset": ds, key: val, "splits": sorted(sps)}
            for (ds, val), sps in sorted(by_key.items())
            if len(sps) > 1
        ]
        out[f"{prefix}_cross_split_count"], out[f"{prefix}_cross_split"] = len(leaks), leaks[:50]
    return out
