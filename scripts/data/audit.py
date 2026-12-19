#!/usr/bin/env python3
"""G0 (NB00) Data Engineering & Audit for VietMedia Search.

Covers the three pinned MVP datasets defined in docs/IMPLEMENTATION_SPEC.md v1.4:
- openviic (UIT-OpenViIC image retrieval)
- msvd_vi (MSVD-Vi clip retrieval)
- viinfographicvqa (ViInfographicVQA single/multi-image QA)

Can run locally against prepared raw directories or as a Kaggle CPU entrypoint
via scripts/kaggle_cli.py (single-file compatible, stdlib core).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import re
import shutil
import subprocess
import time
import unicodedata
import urllib.error
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any

SEED = 42
SCHEMA_VERSION = 1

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
        "task": "gemini_qa",
        "rights_status": "unreviewed",
        "external_api_rights": "unreviewed",
    },
}

_HTML_PREFIX_RE = re.compile(rb"^\s*(?:<!doctype\s+html|<html\b|<head\b)", re.IGNORECASE)
_WS_RE = re.compile(r"\s+")


def normalize_vi_text(text: str) -> str:
    """Normalize Vietnamese text with Unicode NFC while preserving accents."""
    nfc = unicodedata.normalize("NFC", text)
    return _WS_RE.sub(" ", nfc).strip()


def split_and_dedup_captions(
    item_id: str,
    raw_captions: list[str],
) -> list[dict[str, str]]:
    """Split multiline captions, normalize NFC, and dedup by (item_id, normalized)."""
    seen: set[tuple[str, str]] = set()
    records: list[dict[str, str]] = []
    for raw in raw_captions:
        for line in raw.splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            norm = normalize_vi_text(stripped)
            key = (item_id, norm.lower())
            if key in seen:
                continue
            seen.add(key)
            records.append({"raw": stripped, "normalized": norm})
    return records


def is_probably_html(data: bytes) -> bool:
    """Detect login or virus-scan HTML responses masquerading as binary downloads."""
    return bool(_HTML_PREFIX_RE.match(data[:256]))


def download_file(
    url: str,
    dest: Path,
    expected_sha256: str | None = None,
    retries: int = 3,
    timeout: int = 60,
) -> Path:
    """Download a file with retry, HTTP Range resume, HTML rejection, and optional SHA-256 check."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    last_exc: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            existing = part.stat().st_size if part.is_file() else 0
            headers = {"User-Agent": "vietmedia-search-g0/1.0"}
            if existing > 0:
                headers["Range"] = f"bytes={existing}-"
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                status = getattr(resp, "status", 200)
                mode = "ab" if (existing > 0 and status == 206) else "wb"
                if mode == "wb":
                    existing = 0
                first_chunk = resp.read(65536)
                if mode == "wb" and is_probably_html(first_chunk):
                    raise ValueError(f"HTML response received instead of binary file from {url}")
                with part.open(mode) as f:
                    if first_chunk:
                        f.write(first_chunk)
                    while True:
                        chunk = resp.read(65536)
                        if not chunk:
                            break
                        f.write(chunk)
            if expected_sha256 and sha256_file(part) != expected_sha256:
                part.unlink(missing_ok=True)
                raise ValueError(f"SHA-256 mismatch for downloaded file {dest.name}")
            part.replace(dest)
            return dest
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
            last_exc = exc
            if isinstance(exc, ValueError):
                raise
            if attempt < retries:
                time.sleep(min(2**attempt, 8))
    raise RuntimeError(f"Failed to download {url} after {retries} attempts: {last_exc}")


def sha256_file(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def probe_media_ffprobe(path: Path) -> dict[str, Any]:
    """Probe duration and video/audio streams using ffprobe when available."""
    if not shutil.which("ffprobe"):
        return {"decode_status": "ffprobe_unavailable", "duration_ms": None, "has_video": None, "has_audio": None}
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(path),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"decode_status": f"probe_error:{type(exc).__name__}", "duration_ms": None, "has_video": None, "has_audio": None}
    if proc.returncode != 0:
        return {"decode_status": "decode_failed", "duration_ms": None, "has_video": None, "has_audio": None}
    try:
        info = json.loads(proc.stdout)
    except json.JSONDecodeError:
        return {"decode_status": "decode_failed", "duration_ms": None, "has_video": None, "has_audio": None}
    streams = info.get("streams", [])
    has_video = any(s.get("codec_type") == "video" for s in streams)
    has_audio = any(s.get("codec_type") == "audio" for s in streams)
    raw_duration = info.get("format", {}).get("duration")
    duration_ms = int(round(float(raw_duration) * 1000)) if raw_duration is not None else None
    return {
        "decode_status": "ok" if (has_video or has_audio) else "no_streams",
        "duration_ms": duration_ms,
        "has_video": has_video,
        "has_audio": has_audio,
    }


def inspect_image_header(path: Path) -> str:
    """Validate basic image file magic bytes and reject HTML error pages."""
    try:
        head = path.read_bytes()[:32]
    except OSError:
        return "read_error"
    if not head:
        return "empty_file"
    if is_probably_html(head):
        return "html_not_media"
    if head.startswith(b"\xff\xd8\xff") or head.startswith(b"\x89PNG\r\n\x1a\n") or head.startswith(b"RIFF"):
        return "ok"
    return "unknown_magic"


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def audit_openviic(raw_dir: Path, rights_status: str) -> dict[str, Any]:
    """Audit UIT-OpenViIC split JSONs (train/dev/test) and referenced image files."""
    manifest: list[dict[str, Any]] = []
    qrels: list[dict[str, str]] = []
    caption_samples: list[dict[str, Any]] = []
    splits: dict[str, list[str]] = {}
    missing = 0
    decode_failed = 0

    for split in ("train", "dev", "test"):
        json_path = raw_dir / f"{split}.json"
        if not json_path.is_file():
            continue
        data = _load_json(json_path)
        split_ids: list[str] = []
        for img_name, raw_caps in sorted(data.items()):
            split_ids.append(img_name)
            img_path = raw_dir / "images" / img_name
            exists = img_path.is_file()
            file_sha = sha256_file(img_path) if exists else None
            size = img_path.stat().st_size if exists else 0
            decode_status = inspect_image_header(img_path) if exists else "missing"
            if not exists:
                missing += 1
            elif decode_status != "ok":
                decode_failed += 1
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
    rows = _load_json(rows_path)
    manifest: list[dict[str, Any]] = []
    qrels: list[dict[str, str]] = []
    caption_samples: list[dict[str, Any]] = []
    splits: dict[str, list[str]] = defaultdict(list)
    missing = 0
    decode_failed = 0
    no_audio_count = 0

    for row in rows:
        video_rel = row["video"]
        source_url = row.get("url") or video_rel
        split = row.get("split", "unsplit")
        # Never use row["prompts"] as search queries (spec section 2.3).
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
        if not exists:
            missing += 1
        elif probe["decode_status"] not in ("ok", "ffprobe_unavailable"):
            decode_failed += 1
        if probe.get("has_audio") is False:
            no_audio_count += 1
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
    missing = 0
    decode_failed = 0
    present = False

    for kind in ("single", "multi"):
        for split in ("train", "test"):
            json_path = raw_dir / "data" / f"{kind}_{split}.json"
            if not json_path.is_file():
                continue
            present = True
            rows = _load_json(json_path)
            for row in rows:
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
                        if not exists:
                            missing += 1
                        elif decode_status != "ok":
                            decode_failed += 1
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
        ds = row["dataset"]
        sp = row["split"]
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


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _write_manifest_table(out_dir: Path, rows: list[dict[str, Any]]) -> str:
    """Write manifest.parquet if pyarrow is installed, otherwise manifest.jsonl."""
    try:
        import pyarrow as pa  # type: ignore[import-not-found]
        import pyarrow.parquet as pq  # type: ignore[import-not-found]

        out_path = out_dir / "manifest.parquet"
        table = pa.Table.from_pylist(rows) if rows else pa.table({})
        pq.write_table(table, out_path)
        return "manifest.parquet"
    except ImportError:
        out_path = out_dir / "manifest.jsonl"
        with out_path.open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        return "manifest.jsonl"


def _write_qrels(path: Path, qrels: list[dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["query_id", "doc_id", "relevance", "dataset", "split"],
            delimiter="\t",
        )
        writer.writeheader()
        writer.writerows(qrels)


def _write_license_register(path: Path, dataset_plan: dict[str, dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["dataset", "source", "revision", "task", "rights_status", "external_api_rights"],
        )
        writer.writeheader()
        for ds_id, meta in sorted(dataset_plan.items()):
            writer.writerow(
                {
                    "dataset": ds_id,
                    "source": meta.get("source", ""),
                    "revision": meta.get("revision", ""),
                    "task": meta.get("task", ""),
                    "rights_status": meta.get("rights_status", "unreviewed"),
                    "external_api_rights": meta.get("external_api_rights", "unreviewed"),
                }
            )


def _write_dataset_card(path: Path, report: dict[str, Any]) -> None:
    lines = [
        "# VietMedia Search — G0 Dataset Card",
        "",
        f"- Gate status: **{report['gate_status']}**",
        f"- Seed: `{SEED}`",
        "",
        "| Dataset | Present | Items | Missing | Decode Failed | Rights | External API |",
        "|---|---|---:|---:|---:|---|---|",
    ]
    for ds_id, info in sorted(report["datasets"].items()):
        lines.append(
            f"| {ds_id} | {info['present']} | {info['item_count']} | {info['missing_count']} "
            f"| {info['decode_failed_count']} | {info['rights_status']} | {info['external_api_rights']} |"
        )
    if report["blockers"]:
        lines.extend(["", "## Blockers", ""])
        for b in report["blockers"]:
            lines.append(f"- {b}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_audit(raw_root: Path, out_dir: Path, dataset_plan_path: Path | None = None) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    plan = {k: dict(v) for k, v in PINNED_DATASETS.items()}
    if dataset_plan_path and dataset_plan_path.is_file():
        loaded = _load_json(dataset_plan_path)
        for item in loaded.get("datasets", []):
            ds_id = item.get("id")
            if ds_id in plan:
                plan[ds_id].update(
                    rights_status=item.get("rights_status", plan[ds_id]["rights_status"]),
                    external_api_rights=item.get("external_api_rights", plan[ds_id]["external_api_rights"]),
                )

    results = {
        "openviic": audit_openviic(raw_root / "openviic", plan["openviic"]["rights_status"]),
        "msvd_vi": audit_msvd_vi(raw_root / "msvd_vi", plan["msvd_vi"]["rights_status"]),
        "viinfographicvqa": audit_viinfographicvqa(
            raw_root / "viinfographicvqa", plan["viinfographicvqa"]["rights_status"]
        ),
    }

    all_manifest: list[dict[str, Any]] = []
    all_qrels: list[dict[str, str]] = []
    all_splits: dict[str, dict[str, list[str]]] = {}
    caption_pool: list[dict[str, Any]] = []
    qa_pool: dict[str, list[dict[str, Any]]] = {"single": [], "multi": []}
    blockers: list[str] = []
    dataset_summary: dict[str, Any] = {}

    for ds_id, res in results.items():
        all_manifest.extend(res["manifest"])
        all_qrels.extend(res["qrels"])
        all_splits[ds_id] = res["splits"]
        if "caption_samples" in res:
            caption_pool.extend(res["caption_samples"])
        if "qa_samples" in res:
            for k in ("single", "multi"):
                qa_pool[k].extend(res["qa_samples"][k])
        item_count = len(res["manifest"])
        error_rate = (
            (res["missing_count"] + res["decode_failed_count"]) / item_count if item_count else 1.0
        )
        rights = plan[ds_id]["rights_status"]
        ext_rights = plan[ds_id]["external_api_rights"]
        dataset_summary[ds_id] = {
            "present": res["present"],
            "item_count": item_count,
            "qrel_count": len(res["qrels"]),
            "missing_count": res["missing_count"],
            "decode_failed_count": res["decode_failed_count"],
            "error_rate": round(error_rate, 6),
            "rights_status": rights,
            "external_api_rights": ext_rights,
        }
        if not res["present"]:
            blockers.append(f"{ds_id}: dataset not present in {raw_root / ds_id}")
        elif error_rate > 0.01:
            blockers.append(f"{ds_id}: error rate {error_rate:.2%} exceeds 1% threshold")
        if rights == "unreviewed":
            blockers.append(f"{ds_id}: rights_status is unreviewed")
        if ds_id == "viinfographicvqa" and ext_rights == "unreviewed":
            blockers.append(f"{ds_id}: external_api_rights (Gemini) is unreviewed")

    leakage = detect_cross_split_leakage(all_manifest)
    if leakage["exact_sha256_cross_split_count"] > 0:
        blockers.append(
            f"cross-split exact SHA-256 leakage detected: {leakage['exact_sha256_cross_split_count']}"
        )
    if leakage["source_group_cross_split_count"] > 0:
        blockers.append(
            f"cross-split source_group leakage detected: {leakage['source_group_cross_split_count']}"
        )

    rng = random.Random(SEED)
    review_samples = {
        "caption_pairs": rng.sample(caption_pool, min(20, len(caption_pool))),
        "qa_single": rng.sample(qa_pool["single"], min(10, len(qa_pool["single"]))),
        "qa_multi": rng.sample(qa_pool["multi"], min(10, len(qa_pool["multi"]))),
    }

    manifest_file = _write_manifest_table(out_dir, all_manifest)
    _write_json(out_dir / "split_manifest.json", {"schema_version": SCHEMA_VERSION, "splits": all_splits})
    _write_qrels(out_dir / "qrels.tsv", all_qrels)
    _write_license_register(out_dir / "license_register.csv", plan)

    report = {
        "schema_version": SCHEMA_VERSION,
        "gate": "G0",
        "gate_status": "PASS" if not blockers else "BLOCKED",
        "seed": SEED,
        "manifest_file": manifest_file,
        "datasets": dataset_summary,
        "leakage": leakage,
        "blockers": blockers,
        "review_samples": review_samples,
    }
    _write_json(out_dir / "reports" / "data_audit.json", report)
    _write_dataset_card(out_dir / "dataset_card.md", report)

    artifact_rels = [
        "reports/data_audit.json",
        manifest_file,
        "split_manifest.json",
        "qrels.tsv",
        "license_register.csv",
        "dataset_card.md",
    ]
    hashes = {rel: sha256_file(out_dir / rel) for rel in artifact_rels}
    sums_lines = [f"{digest}  {rel}" for rel, digest in sorted(hashes.items())]
    (out_dir / "SHA256SUMS").write_text("\n".join(sums_lines) + "\n", encoding="utf-8")

    # Emit Kaggle controller manifest & SUCCESS marker when running via scripts/kaggle_cli.py
    if os.environ.get("VMS_RUN_ID") and os.environ.get("VMS_SOURCE_SHA256"):
        hashes["SHA256SUMS"] = sha256_file(out_dir / "SHA256SUMS")
        ctrl_manifest = {
            "schema_version": SCHEMA_VERSION,
            "kind": "g0_data_audit",
            "stage": os.environ.get("VMS_STAGE", "nb00"),
            "run_id": os.environ["VMS_RUN_ID"],
            "source_sha256": os.environ["VMS_SOURCE_SHA256"],
            "gate_status": report["gate_status"],
            "files": hashes,
        }
        _write_json(out_dir / "manifest.json", ctrl_manifest)
        (out_dir / "SUCCESS").write_text(os.environ["VMS_RUN_ID"] + "\n", encoding="utf-8")

    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--raw-root",
        type=Path,
        default=Path(os.environ.get("VMS_RAW_DATA_DIR", "data/raw")),
        help="Root directory containing openviic/, msvd_vi/, viinfographicvqa/",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(os.environ.get("VMS_OUTPUT_DIR", "runs/g0_audit")),
        help="Output directory for G0 audit artifacts",
    )
    parser.add_argument(
        "--dataset-plan",
        type=Path,
        default=Path("configs/datasets.plan.json"),
        help="Optional path to datasets.plan.json for rights status",
    )
    args = parser.parse_args(argv)
    report = run_audit(args.raw_root, args.output_dir, args.dataset_plan)
    print(f"G0 data audit finished: gate_status={report['gate_status']} blockers={len(report['blockers'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
