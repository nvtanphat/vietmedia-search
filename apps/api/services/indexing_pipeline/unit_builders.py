"""Optional V3 image-region and hierarchical video segment builders."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from apps.api.db import AssetVersion
from apps.api.services.indexing_batch import PreparedSegmentUnit
from apps.api.storage import QdrantStore
from src.vietmedia.perception import build_video_hierarchy, generate_multiscale_regions
from src.vietmedia.retrieval import aggregate_frame_embeddings


def _shot_units(
    shots: list[Any], keyframes: list[Any], kf_vecs: np.ndarray, thumb_key: str, global_vec: np.ndarray
) -> list[PreparedSegmentUnit]:
    kf_pos = {kf.unit_key: idx for idx, kf in enumerate(keyframes)}
    out: list[PreparedSegmentUnit] = []
    for s_idx, shot in enumerate(shots):
        s_key = f"shot_{s_idx}"
        child_idxs = [kf_pos[kf.unit_key] for kf in keyframes if kf.shot_unit_key == s_key]
        s_vec = aggregate_frame_embeddings(kf_vecs[child_idxs], method="mean") if child_idxs else global_vec
        out.append(
            PreparedSegmentUnit(
                unit_key=s_key,
                kind="shot",
                start_ms=shot.start_ms,
                end_ms=max(shot.start_ms + 1, shot.end_ms),
                parent_unit_key="global",
                thumbnail_key=thumb_key,
                vectors={QdrantStore.VECTOR_NAME_VISUAL: s_vec},
            )
        )
    return out


def build_hierarchical_video_units(
    runtime: Any,
    asset_id: str,
    raw_path: Path,
    thumb_key: str,
    global_vec: np.ndarray,
    global_pts: list[int],
    dur_ms: int,
) -> list[PreparedSegmentUnit]:
    """Emit global clip + lossless shot + keyframe PreparedSegmentUnits for V3 video indexing."""
    hier = build_video_hierarchy(raw_path, asset_id, global_num_frames=runtime.lock_spec.retrieval.num_video_frames)
    kf_imgs = [kf.image for kf in hier.keyframes]
    kf_vecs = runtime.encode_pil_images(kf_imgs) if kf_imgs else np.zeros((0, global_vec.size), dtype=np.float32)
    root = PreparedSegmentUnit(
        unit_key="global",
        kind="clip",
        start_ms=0,
        end_ms=max(1, dur_ms or hier.duration_ms),
        thumbnail_key=thumb_key,
        metadata={"frame_pts_ms": global_pts},
        vectors={QdrantStore.VECTOR_NAME_VISUAL: global_vec},
    )
    shots = _shot_units(hier.shots, hier.keyframes, kf_vecs, thumb_key, global_vec)
    kfs = [
        PreparedSegmentUnit(
            unit_key=kf.unit_key,
            kind="keyframe",
            start_ms=kf.timestamp_ms,
            end_ms=kf.timestamp_ms + 1000,
            parent_unit_key=kf.shot_unit_key,
            thumbnail_key=thumb_key,
            vectors={QdrantStore.VECTOR_NAME_VISUAL: np.asarray(kf_vecs[idx], dtype=np.float32)},
        )
        for idx, kf in enumerate(hier.keyframes)
    ]
    return [root, *shots, *kfs]


def build_region_image_units(runtime: Any, version: AssetVersion, raw_path: Path) -> list[PreparedSegmentUnit]:
    """Batch-encode whole image plus overlapping multi-scale regions in one inference call."""
    from PIL import Image

    pil_img = Image.open(raw_path).convert("RGB")
    regions = generate_multiscale_regions(pil_img)
    vecs = runtime.encode_pil_images([pil_img, *[r.image for r in regions]])
    root = PreparedSegmentUnit(
        unit_key="global",
        kind="image",
        thumbnail_key=version.blob_key,
        vectors={QdrantStore.VECTOR_NAME_VISUAL: np.asarray(vecs[0], dtype=np.float32)},
        ocr_source_path=raw_path,
    )
    children = [
        PreparedSegmentUnit(
            unit_key=reg.unit_key,
            kind="image_region",
            bbox=list(reg.bbox_norm),
            parent_unit_key="global",
            thumbnail_key=version.blob_key,
            metadata={"scale_label": reg.scale_label},
            vectors={QdrantStore.VECTOR_NAME_VISUAL: np.asarray(vecs[idx], dtype=np.float32)},
        )
        for idx, reg in enumerate(regions, start=1)
    ]
    return [root, *children]
