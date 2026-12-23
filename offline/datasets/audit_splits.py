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


def audit_openviic(raw_dir: Path, rights_status: str) -> dict[str, Any]:
    """Audit UIT-OpenViIC split JSONs (train/dev/test) and referenced image files."""
    manifest: list[dict[str, Any]] = []
    qrels: list[dict[str, str]] = []
    caption_samples: list[dict[str, Any]] = []
    splits: dict[str, list[str]] = {}
    missing = decode_failed = 0

    for split in ("train", "dev", "test"):
        json_path = raw_dir / f"{split}.json"
        if not json_path.is_file():
            continue
        data = load_json(json_path)
        split_ids: list[str] = []
        for img_name in sorted(data.keys()):
            split_ids.append(img_name)
            img_path = raw_dir / "images" / img_name
            exists = img_path.is_file()
            file_sha = sha256_file(img_path) if exists else None
            size = img_path.stat().st_size if exists else 0
            decode_status = inspect_image_header(img_path) if exists else "missing"
            missing += int(not exists)
            decode_failed += int(exists and decode_status != "ok")
            entry = data[img_name]
            raw_caps_list = entry["captions"] if isinstance(entry, dict) else entry
            caps = split_and_dedup_captions(img_name, list(raw_caps_list))
            for idx, cap in enumerate(caps):
                qrels.append(
                    {
                        "query_id": f"openviic:{split}:{img_name}:c{idx}",
                        "doc_id": img_name,
                        "relevance": "1",
                        "dataset": "openviic",
                        "split": split,
                    }
                )
                caption_samples.append(
                    {
                        "dataset": "openviic",
                        "split": split,
                        "id": img_name,
                        "raw": cap["raw"],
                        "normalized": cap["normalized"],
                    }
                )
            manifest.append(
                {
                    "dataset": "openviic",
                    "dataset_version": PINNED_DATASETS["openviic"]["revision"],
                    "upstream_id": img_name,
                    "source_group": img_name,
                    "split": split,
                    "license_status": rights_status,
                    "sha256": file_sha,
                    "size": size,
                    "local_path": str(img_path) if exists else "",
                    "duration_ms": None,
                    "has_video": False,
                    "has_audio": False,
                    "decode_status": decode_status,
                    "caption_count": len(caps),
                }
            )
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
    rows = load_json(rows_path)
    manifest: list[dict[str, Any]] = []
    qrels: list[dict[str, str]] = []
    caption_samples: list[dict[str, Any]] = []
    splits: dict[str, list[str]] = defaultdict(list)
    missing = decode_failed = no_audio_count = 0

    for row in rows:
        video_rel = row["video"]
        source_url = row.get("url") or video_rel
        split = row.get("split", "unsplit")
        raw_caps = list(row.get("captions", []))
        video_path = raw_dir / video_rel
        exists = video_path.is_file()
        file_sha = sha256_file(video_path) if exists else None
        size = video_path.stat().st_size if exists else 0
        probe = (
            probe_media_ffprobe(video_path)
            if exists
            else {"decode_status": "missing", "duration_ms": None, "has_video": None, "has_audio": None}
        )
        missing += int(not exists)
        decode_failed += int(exists and probe["decode_status"] not in ("ok", "ffprobe_unavailable"))
        no_audio_count += int(probe.get("has_audio") is False)
        caps = split_and_dedup_captions(video_rel, raw_caps)
        for idx, cap in enumerate(caps):
            qrels.append(
                {
                    "query_id": f"msvd_vi:{split}:{video_rel}:c{idx}",
                    "doc_id": video_rel,
                    "relevance": "1",
                    "dataset": "msvd_vi",
                    "split": split,
                }
            )
            caption_samples.append(
                {
                    "dataset": "msvd_vi",
                    "split": split,
                    "id": video_rel,
                    "raw": cap["raw"],
                    "normalized": cap["normalized"],
                }
            )
        splits[split].append(video_rel)
        manifest.append(
            {
                "dataset": "msvd_vi",
                "dataset_version": PINNED_DATASETS["msvd_vi"]["revision"],
                "upstream_id": video_rel,
                "source_group": source_url,
                "split": split,
                "license_status": rights_status,
                "sha256": file_sha,
                "size": size,
                "local_path": str(video_path) if exists else "",
                "duration_ms": probe["duration_ms"],
                "has_video": probe["has_video"],
                "has_audio": probe["has_audio"],
                "decode_status": probe["decode_status"],
                "caption_count": len(caps),
            }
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
        "no_audio_count": no_audio_count,
    }


def audit_viinfographicvqa(raw_dir: Path, rights_status: str) -> dict[str, Any]:
    """Audit ViInfographicVQA single/multi train & test JSONs and referenced images."""
    manifest: list[dict[str, Any]] = []
    qrels: list[dict[str, str]] = []
    qa_samples: dict[str, list[dict[str, Any]]] = {"single": [], "multi": []}
    splits: dict[str, list[str]] = defaultdict(list)
    seen_images: dict[str, dict[str, Any]] = {}
    missing = decode_failed = 0
    present = False

    for kind in ("single", "multi"):
        for split in ("train", "test"):
            json_path = raw_dir / "data" / f"{kind}_{split}.json"
            if not json_path.is_file():
                continue
            present = True
            for row in load_json(json_path):
                qid = str(row["question_id"])
                question = normalize_vi_text(str(row["question"]))
                answer = normalize_vi_text(str(row["answer"]))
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
                    if img_ref not in seen_images:
                        img_path = raw_dir / img_ref
                        exists = img_path.is_file()
                        file_sha = sha256_file(img_path) if exists else None
                        size = img_path.stat().st_size if exists else 0
                        decode_status = inspect_image_header(img_path) if exists else "missing"
                        missing += int(not exists)
                        decode_failed += int(exists and decode_status != "ok")
                        entry = {
                            "dataset": "viinfographicvqa",
                            "dataset_version": PINNED_DATASETS["viinfographicvqa"]["revision"],
                            "upstream_id": img_ref,
                            "source_group": img_ref,
                            "split": split,
                            "license_status": rights_status,
                            "sha256": file_sha,
                            "size": size,
                            "local_path": str(img_path) if exists else "",
                            "duration_ms": None,
                            "has_video": False,
                            "has_audio": False,
                            "decode_status": decode_status,
                            "caption_count": 0,
                        }
                        seen_images[img_ref] = entry
                        manifest.append(entry)
                        splits[split].append(img_ref)
                qa_samples[kind].append(
                    {
                        "question_id": qid,
                        "split": split,
                        "question": question,
                        "answer": answer,
                        "image_count": len(img_refs),
                    }
                )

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
    sha_splits: dict[tuple[str, str], set[str]] = defaultdict(set)
    group_splits: dict[tuple[str, str], set[str]] = defaultdict(set)
    for row in manifest:
        ds, sp = row["dataset"], row["split"]
        if row.get("sha256"):
            sha_splits[(ds, row["sha256"])].add(sp)
        if row.get("source_group"):
            group_splits[(ds, row["source_group"])].add(sp)
    exact_leaks = [
        {"dataset": ds, "sha256": h, "splits": sorted(sps)}
        for (ds, h), sps in sorted(sha_splits.items())
        if len(sps) > 1
    ]
    group_leaks = [
        {"dataset": ds, "source_group": g, "splits": sorted(sps)}
        for (ds, g), sps in sorted(group_splits.items())
        if len(sps) > 1
    ]
    return {
        "exact_sha256_cross_split_count": len(exact_leaks),
        "exact_sha256_cross_split": exact_leaks[:50],
        "source_group_cross_split_count": len(group_leaks),
        "source_group_cross_split": group_leaks[:50],
    }
