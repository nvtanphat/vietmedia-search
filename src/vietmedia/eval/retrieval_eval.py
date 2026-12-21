"""Shared Retrieval evaluator: dataset loading, encoding, metrics, reporting, and manifest integrity.

Reused identically across baselines, dev evaluation, cross-dataset transfer, and locked G4 frozen test.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from src.vietmedia.retrieval.engine import (
    extract_unique_captions,
    validate_unique_ids,
)

from .retrieval_metrics import (
    aggregate_frame_embeddings,
    compute_similarity_matrix,
    evaluate_rankings,
)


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
    return {"text_to_video": t2v, "docs": len(doc_ids), "queries": len(qids), "num_frames": num_frames, "pooling": pooling}
