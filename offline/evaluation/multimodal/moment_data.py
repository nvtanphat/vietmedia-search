"""Dataset loading, multi-window target parsing, and locked MSVD-Vi split helpers for V3.1 video eval."""

from __future__ import annotations

import json
import tarfile
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from offline.evaluation.retrieval_eval import load_msvd_queries, split_msvd_by_url_group

VIDEO_EXTS = (".mp4", ".avi", ".mkv", ".mov", ".webm")


@dataclass(frozen=True)
class MomentEvalTarget:
    """Single moment localization evaluation item preserving ALL valid GT windows."""

    video_path: Path
    video_id: str
    query: str
    gt_windows_ms: list[tuple[int, int]]
    ocr_by_seg: dict[str, str] | None = None
    asr_by_seg: dict[str, str] | None = None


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


def load_msvd_locked_split(
    msvd_dir: Path,
    *,
    split: str = "test",
    seed: int = 42,
    dev_ratio: float = 0.15,
    test_ratio: float = 0.15,
) -> tuple[list[str], list[Path], list[str], list[str], dict[str, set[str]]]:
    """Load exact locked URL-grouped MSVD-Vi split (dev=188/940, test=175/875)."""
    rows = json.loads((msvd_dir / "rows.json").read_text(encoding="utf-8"))
    train_rows, dev_rows, test_rows = split_msvd_by_url_group(
        rows, seed=seed, dev_ratio=dev_ratio, test_ratio=test_ratio
    )
    chosen = {"train": train_rows, "dev": dev_rows, "test": test_rows}.get(split)
    if chosen is None:
        raise ValueError(f"Unsupported MSVD-Vi split: {split!r}")
    doc_ids, qids, qtexts, qrels = load_msvd_queries(chosen, max_captions_per_clip=5)
    video_paths = [msvd_dir / str(d) for d in doc_ids]
    return doc_ids, video_paths, qids, qtexts, qrels


def probe_moment_dataset(*, split: str = "test") -> dict[str, Any]:
    """Probe public BSD-3-Clause VideoMind-Dataset for TACoS annotations + raw video archive."""
    from huggingface_hub import HfApi

    ann_rel = f"tacos/{split}.jsonl"
    api = HfApi()
    last_err = "none"
    try:
        files = set(api.list_repo_files(repo_id="yeliudev/VideoMind-Dataset", repo_type="dataset"))
        if ann_rel in files and "tacos/videos_3fps_480_noaudio.tar.gz" in files:
            return {
                "status": "available_with_video",
                "repo_id": "yeliudev/VideoMind-Dataset",
                "license": "bsd-3-clause",
                "subset": "tacos",
                "split": split,
                "ann_files": [ann_rel],
                "video_files": ["tacos/videos_3fps_480_noaudio.tar.gz"],
            }
        last_err = f"{ann_rel}_missing_in_VideoMind"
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


def _maybe_extract_video_archive(repo_id: str, vid_name: str | None, dest: Path) -> None:
    if vid_name is None:
        return
    if any(p.is_file() and p.suffix.lower() in VIDEO_EXTS for p in dest.rglob("*")):
        return
    from huggingface_hub import hf_hub_download

    ap = Path(hf_hub_download(repo_id=repo_id, repo_type="dataset", filename=vid_name, local_dir=str(dest)))
    _extract_archive(ap, dest)


def download_moment_assets(
    probe: dict[str, Any], work_dir: Path, max_clips: int | None
) -> tuple[list[dict[str, Any]], Path]:
    """Download annotation and raw video archive (.zip or .tar.gz) for a probed HF moment dataset."""
    from huggingface_hub import hf_hub_download

    dest = work_dir / "moments"
    dest.mkdir(parents=True, exist_ok=True)
    ann_name = _first_match(list(probe.get("ann_files") or []), (".json", ".jsonl"))
    if probe.get("status") != "available_with_video" or ann_name is None:
        return [], dest
    repo_id = str(probe["repo_id"])
    ann_path = Path(hf_hub_download(repo_id=repo_id, repo_type="dataset", filename=ann_name, local_dir=str(dest)))
    _maybe_extract_video_archive(
        repo_id, _first_match(list(probe.get("video_files") or []), (".zip", ".tar.gz", ".tgz")), dest
    )
    recs = _read_ann_records(ann_path)
    return (recs[:max_clips] if max_clips is not None else recs), dest


def _pick_split_ann(cands: list[Path], split: str | None) -> Path | None:
    if not cands:
        return None
    if not split:
        return cands[0]
    exact = [p for p in cands if p.stem.lower() == split.lower()]
    return (exact or [p for p in cands if split.lower() in p.name.lower()] or cands)[0]


def load_local_moment_assets(
    moments_dir: Path, max_clips: int | None, *, split: str | None = None
) -> tuple[dict[str, Any], list[dict[str, Any]], Path]:
    """Load local moment annotation records filtered by split name when specified."""
    cands = sorted(moments_dir.rglob("*.jsonl")) + sorted(moments_dir.rglob("*.json"))
    ann_file = _pick_split_ann(cands, split)
    recs = _read_ann_records(ann_file) if ann_file is not None else []
    items = recs[:max_clips] if max_clips is not None else recs
    return (
        {"status": "local_dir", "path": str(moments_dir), "ann_file": str(ann_file) if ann_file else None},
        items,
        moments_dir,
    )


def _build_video_stem_map(video_dir: Path) -> dict[str, Path]:
    by_stem: dict[str, Path] = {}
    for p in video_dir.rglob("*"):
        if p.is_file() and p.suffix.lower() in VIDEO_EXTS:
            by_stem[p.stem] = p
            if p.stem.endswith("-cam-002"):
                by_stem.setdefault(p.stem[: -len("-cam-002")], p)
    return by_stem


def _parse_windows_ms(item: dict[str, Any]) -> list[tuple[int, int]]:
    raw_wins = item.get("relevant_windows") or item.get("timestamps") or [item.get("span")]
    out: list[tuple[int, int]] = []
    for win in raw_wins or []:
        if isinstance(win, (list, tuple)) and len(win) >= 2:
            s_ms, e_ms = int(round(float(win[0]) * 1000.0)), int(round(float(win[1]) * 1000.0))
            if e_ms > s_ms >= 0:
                out.append((s_ms, e_ms))
    return out


def resolve_moment_eval_targets(items: list[dict[str, Any]], video_dir: Path) -> list[MomentEvalTarget]:
    """Pair annotation items with raw videos while preserving ALL valid ground-truth windows."""
    by_stem = _build_video_stem_map(video_dir)
    out: list[MomentEvalTarget] = []
    for item in items:
        vid = Path(str(item.get("vid") or item.get("video") or item.get("video_id") or "")).stem
        vp = by_stem.get(vid)
        wins = _parse_windows_ms(item)
        if vp is not None and wins:
            out.append(MomentEvalTarget(vp, vid, str(item["query"]), wins))
    return out


def resolve_moment_targets(items: list[dict[str, Any]], video_dir: Path) -> list[tuple[Path, str, str, int, int]]:
    """Backwards-compatible wrapper returning first window tuples for legacy callers."""
    return [
        (t.video_path, t.video_id, t.query, t.gt_windows_ms[0][0], t.gt_windows_ms[0][1])
        for t in resolve_moment_eval_targets(items, video_dir)
    ]
