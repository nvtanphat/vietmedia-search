"""Dataset probing, downloading, and target parsing helpers for GATE V3-3 video moments."""

from __future__ import annotations

import json
import tarfile
import zipfile
from pathlib import Path
from typing import Any

VIDEO_EXTS = (".mp4", ".avi", ".mkv", ".mov", ".webm")


def _extract_captions(rec: dict[str, Any]) -> list[str]:
    caps = rec.get("captions")
    if isinstance(caps, list):
        return [str(c).strip() for c in caps if str(c).strip()]
    single = rec.get("caption_vi") or rec.get("caption")
    return [str(single).strip()] if single and str(single).strip() else []


def index_msvd_captions(ann_path: Path) -> dict[str, list[str]]:
    """Index MSVD-Vi caption lists by video stem from rows.json or annotations.json."""
    raw = json.loads(ann_path.read_text(encoding="utf-8"))
    records = raw if isinstance(raw, list) else raw.get("annotations", [])
    cap_by_vid: dict[str, list[str]] = {}
    for rec in records:
        if not isinstance(rec, dict):
            continue
        vid = Path(str(rec.get("video_id") or rec.get("video") or rec.get("id") or "")).stem
        caps = _extract_captions(rec)
        if vid and caps:
            cap_by_vid.setdefault(vid, []).extend(caps)
    return cap_by_vid


def probe_moment_dataset() -> dict[str, Any]:
    """Probe public HF datasets for compact paired timestamp annotations + raw video archives."""
    from huggingface_hub import HfApi

    api = HfApi()
    last_err = "none"
    try:
        files = set(api.list_repo_files(repo_id="yeliudev/VideoMind-Dataset", repo_type="dataset"))
        if "tacos/test.jsonl" in files and "tacos/videos_3fps_480_noaudio.tar.gz" in files:
            return {
                "status": "available_with_video",
                "repo_id": "yeliudev/VideoMind-Dataset",
                "subset": "tacos",
                "ann_files": ["tacos/test.jsonl"],
                "video_files": ["tacos/videos_3fps_480_noaudio.tar.gz"],
            }
        last_err = "tacos_files_missing_in_VideoMind"
    except Exception as exc:
        last_err = f"VideoMind-Dataset: {str(exc)[:120]}"
    return {"status": "blocked", "reason": f"no_compact_raw_video_moment_dataset ({last_err})"}


def _read_ann_records(ann_path: Path) -> list[dict[str, Any]]:
    raw = ann_path.read_text(encoding="utf-8")
    parsed = (
        [json.loads(ln) for ln in raw.splitlines() if ln.strip()]
        if ann_path.suffix == ".jsonl"
        else list(json.loads(raw))
    )
    return [
        it
        for it in parsed
        if isinstance(it, dict)
        and it.get("query")
        and (it.get("relevant_windows") or it.get("timestamps") or it.get("span"))
    ]


def _extract_archive(archive_path: Path, dest: Path) -> None:
    if archive_path.suffix == ".zip":
        with zipfile.ZipFile(archive_path) as zf:
            zf.extractall(dest)
        return
    if archive_path.name.endswith((".tar.gz", ".tgz")):
        with tarfile.open(archive_path, "r:gz") as tf:
            tf.extractall(dest, filter="data")


def _first_match(names: list[str], suffixes: tuple[str, ...]) -> str | None:
    return next((f for f in names if f.endswith(suffixes)), None)


def download_moment_assets(probe: dict[str, Any], work_dir: Path, max_clips: int) -> tuple[list[dict[str, Any]], Path]:
    """Download annotation and raw video archive (.zip or .tar.gz) for a probed HF moment dataset."""
    from huggingface_hub import hf_hub_download

    dest = work_dir / "moments"
    dest.mkdir(parents=True, exist_ok=True)
    ann_name = _first_match(list(probe.get("ann_files") or []), (".json", ".jsonl"))
    if probe.get("status") != "available_with_video" or ann_name is None:
        return [], dest
    repo_id = str(probe["repo_id"])
    ann_path = Path(hf_hub_download(repo_id=repo_id, repo_type="dataset", filename=ann_name, local_dir=str(dest)))
    vid_name = _first_match(list(probe.get("video_files") or []), (".zip", ".tar.gz", ".tgz"))
    if vid_name is not None:
        existing_vids = [p for p in dest.rglob("*") if p.is_file() and p.suffix.lower() in VIDEO_EXTS]
        if not existing_vids:
            ap = Path(hf_hub_download(repo_id=repo_id, repo_type="dataset", filename=vid_name, local_dir=str(dest)))
            _extract_archive(ap, dest)
    return _read_ann_records(ann_path)[:max_clips], dest


def load_local_moment_assets(moments_dir: Path, max_clips: int) -> tuple[dict[str, Any], list[dict[str, Any]], Path]:
    """Load local moment annotation records from a pre-staged directory."""
    ann_files = sorted(moments_dir.rglob("*.jsonl")) + sorted(moments_dir.rglob("*.json"))
    items = _read_ann_records(ann_files[0])[:max_clips] if ann_files else []
    return {"status": "local_dir", "path": str(moments_dir)}, items, moments_dir


def _extract_target(item: dict[str, Any], by_stem: dict[str, Path]) -> tuple[Path, str, str, int, int] | None:
    vid = Path(str(item.get("vid") or item.get("video") or item.get("video_id") or "")).stem
    vp = by_stem.get(vid)
    wins = item.get("relevant_windows") or item.get("timestamps") or [item.get("span")]
    if vp is None or not wins or not wins[0]:
        return None
    return (vp, vid, str(item["query"]), int(float(wins[0][0]) * 1000), int(float(wins[0][1]) * 1000))


def resolve_moment_targets(items: list[dict[str, Any]], video_dir: Path) -> list[tuple[Path, str, str, int, int]]:
    """Pair annotation items with existing raw video files and [start_ms, end_ms] spans."""
    by_stem: dict[str, Path] = {}
    for p in video_dir.rglob("*"):
        if p.is_file() and p.suffix.lower() in VIDEO_EXTS:
            by_stem[p.stem] = p
            if p.stem.endswith("-cam-002"):
                by_stem.setdefault(p.stem[: -len("-cam-002")], p)
    return [t for item in items if (t := _extract_target(item, by_stem)) is not None]
