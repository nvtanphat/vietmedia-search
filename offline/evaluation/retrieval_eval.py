"""Shared Retrieval evaluator: dataset loading, encoding, metrics, reporting, and manifest integrity.

Reused identically across baselines, dev evaluation, cross-dataset transfer, and locked G4 frozen test.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from src.vietmedia.retrieval.engine import (
    aggregate_frame_embeddings,
    validate_unique_ids,
)


def extract_unique_captions(captions: list[str], limit: int = 5) -> list[str]:
    """Split multiline captions, collapse whitespace, and deduplicate case-insensitively."""
    seen: set[str] = set()
    out: list[str] = []
    for raw in captions:
        for line in str(raw).splitlines():
            txt = " ".join(line.strip().split())
            if txt and txt.lower() not in seen:
                seen.add(txt.lower())
                out.append(txt)
                if len(out) >= limit:
                    return out
    return out


def _row_group(r: dict[str, Any]) -> str:
    return str(r.get("url") or r["video"])


def split_msvd_by_url_group(
    rows: list[dict[str, Any]],
    *,
    seed: int = 42,
    dev_ratio: float = 0.15,
    test_ratio: float = 0.15,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Canonical source-URL-grouped deterministic split matching G2/G3/G4 locked MSVD-Vi protocol."""
    urls = sorted({_row_group(r) for r in rows})
    random.Random(seed).shuffle(urls)
    n_dev, n_test = int(dev_ratio * len(urls)), int(test_ratio * len(urls))
    dev_urls, test_urls = set(urls[:n_dev]), set(urls[n_dev : n_dev + n_test])
    dev_rows = [r for r in rows if _row_group(r) in dev_urls]
    test_rows = [r for r in rows if _row_group(r) in test_urls]
    train_rows = [r for r in rows if _row_group(r) not in dev_urls and _row_group(r) not in test_urls]
    return train_rows, dev_rows, test_rows


from .retrieval_metrics import (
    compute_similarity_matrix,
    evaluate_rankings,
)

_DEV_FORBIDDEN_ENVS = ("VMS_OPENVIIC_TEST_ROOT", "VMS_MSVD_TEST_ROOT", "VMS_VQA_TEST_ROOT", "VMS_RELEASE_LOCK_PATH")
_FROZEN_FORBIDDEN_ENVS = ("VMS_OPENVIIC_DEV_ROOT", "VMS_EVAL_ADAPTER", "VMS_EVAL_ADAPTER_SHA256")


def _reject_forbidden_envs(environ: Mapping[str, str], keys: tuple[str, ...], mode_label: str) -> None:
    for key in keys:
        if environ.get(key, "").strip():
            raise ValueError(f"Forbidden env {key!r} in {mode_label}")


def assert_eval_isolation(
    *,
    mode: str,
    stage: str,
    frozen_mode: str = "frozen",
    expected_frozen_stage: str,
    env: Mapping[str, str] | None = None,
) -> None:
    """Fail closed against mixing dev/transfer inputs, unlocked adapters, and frozen test splits."""
    environ = os.environ if env is None else env
    norm_mode = mode.strip().lower()
    if norm_mode == frozen_mode:
        if stage != expected_frozen_stage:
            raise ValueError(f"Frozen mode requires stage={expected_frozen_stage!r}, got {stage!r}")
        if not environ.get("VMS_RELEASE_LOCK_PATH", "").strip():
            raise ValueError("Frozen evaluation strictly requires VMS_RELEASE_LOCK_PATH")
        _reject_forbidden_envs(environ, _FROZEN_FORBIDDEN_ENVS, "frozen evaluation mode")
        return
    if stage == expected_frozen_stage or stage.startswith("frozen-"):
        raise ValueError(f"Non-frozen mode {norm_mode!r} cannot run under frozen stage {stage!r}")
    _reject_forbidden_envs(environ, _DEV_FORBIDDEN_ENVS, f"non-frozen evaluation mode {norm_mode!r}")


def sha256_file(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def write_eval_manifest(
    out_dir: Path,
    *,
    kind: str,
    stage: str,
    run_id: str,
    source_sha256: str,
    file_paths: list[Path],
    extra_meta: dict[str, Any] | None = None,
) -> Path:
    """Write schema_version=2 manifest with SHA-256 checksums + SUCCESS marker atomically at the end."""
    files = {p.relative_to(out_dir).as_posix(): sha256_file(p) for p in file_paths}
    manifest: dict[str, Any] = {
        "schema_version": 2,
        "kind": kind,
        "stage": stage,
        "run_id": run_id,
        "source_sha256": source_sha256,
        **(extra_meta or {}),
        "files": files,
    }
    mp = out_dir / "manifest.json"
    write_json(mp, manifest)
    (out_dir / "SUCCESS").write_text(f"{run_id}\n", encoding="utf-8")
    return mp


def load_openviic_split(
    split_json: Path,
    image_root: Path,
    *,
    require_existing_images: bool = False,
) -> tuple[list[str], list[Path], list[str], list[str], dict[str, set[str]], dict[str, set[str]]]:
    """Load UIT-OpenViIC split returning (doc_ids, img_paths, qids, qtexts, t2i_qrels, i2t_qrels)."""
    data = json.loads(split_json.read_text(encoding="utf-8"))
    doc_ids: list[str] = []
    img_paths: list[Path] = []
    qids: list[str] = []
    qtexts: list[str] = []
    t2i_qrels: dict[str, set[str]] = {}
    i2t_qrels: dict[str, set[str]] = {}

    for iid in sorted(data.keys()):
        p = image_root / iid
        if require_existing_images and not p.is_file():
            continue
        entry = data[iid]
        raw_list = entry["captions"] if isinstance(entry, dict) else entry
        doc_ids.append(iid)
        img_paths.append(p)
        seen: set[str] = set()
        for idx, raw in enumerate(raw_list):
            for line in str(raw).splitlines():
                txt = " ".join(line.strip().split())
                if txt and txt.lower() not in seen:
                    seen.add(txt.lower())
                    qid = f"{iid}::c{idx}::{len(seen)}"
                    qids.append(qid)
                    qtexts.append(txt)
                    t2i_qrels[qid] = {iid}
                    i2t_qrels.setdefault(iid, set()).add(qid)

    validate_unique_ids(doc_ids, "openviic_doc_ids")
    return doc_ids, img_paths, qids, qtexts, t2i_qrels, i2t_qrels


def load_msvd_queries(
    rows: list[dict[str, Any]],
    *,
    max_captions_per_clip: int = 5,
) -> tuple[list[str], list[str], list[str], dict[str, set[str]]]:
    """Build deterministic MSVD-Vi retrieval queries using canonical unique caption extraction."""
    doc_ids = [str(r["video"]) for r in rows]
    validate_unique_ids(doc_ids, "msvd_doc_ids")
    qids: list[str] = []
    qtexts: list[str] = []
    qrels: dict[str, set[str]] = {}
    for r in rows:
        vid = str(r["video"])
        for idx, txt in enumerate(extract_unique_captions(r.get("captions", []), limit=max_captions_per_clip), start=1):
            qid = f"{vid}::q{idx}"
            qids.append(qid)
            qtexts.append(txt)
            qrels[qid] = {vid}
    return doc_ids, qids, qtexts, qrels


def evaluate_image_retrieval(
    encoder: Any,
    doc_ids: list[str],
    image_paths: list[Path],
    qids: list[str],
    qtexts: list[str],
    t2i_qrels: dict[str, set[str]],
    *,
    i2t_qrels: dict[str, set[str]] | None = None,
) -> dict[str, Any]:
    """Run exact cosine T2I (and optional I2T) evaluation through a shared encoder."""
    img_mat = encoder.encode_images(image_paths)
    txt_mat = encoder.encode_texts(qtexts)
    sim = compute_similarity_matrix(txt_mat, img_mat)
    t2i, _ = evaluate_rankings(sim, qids, doc_ids, t2i_qrels)
    out: dict[str, Any] = {"text_to_image": t2i, "docs": len(doc_ids), "queries": len(qids)}
    if i2t_qrels is not None:
        i2t, _ = evaluate_rankings(sim.T, doc_ids, qids, i2t_qrels)
        out["image_to_text"] = i2t
    return out


def evaluate_video_retrieval(
    encoder: Any,
    doc_ids: list[str],
    video_paths: list[Path],
    qids: list[str],
    qtexts: list[str],
    t2v_qrels: dict[str, set[str]],
    *,
    num_frames: int = 4,
    pooling: str = "mean",
) -> dict[str, Any]:
    """Run exact cosine T2V clip-level evaluation through a shared encoder."""
    frame_embs = encoder.encode_videos(video_paths, num_frames=num_frames)
    clip_mat = np.stack([aggregate_frame_embeddings(frame_embs[i], method=pooling) for i in range(len(doc_ids))])
    txt_mat = encoder.encode_texts(qtexts)
    sim = compute_similarity_matrix(txt_mat, clip_mat)
    t2v, _ = evaluate_rankings(sim, qids, doc_ids, t2v_qrels)
    return {
        "text_to_video": t2v,
        "docs": len(doc_ids),
        "queries": len(qids),
        "num_frames": num_frames,
        "pooling": pooling,
    }
