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


def _keyframe_end_ms(idx: int, keyframes: list[Any], duration_ms: int) -> int:
    cur_ms = int(keyframes[idx].timestamp_ms)
    if idx + 1 < len(keyframes):
        return max(cur_ms + 1, int(keyframes[idx + 1].timestamp_ms))
    return max(cur_ms + 1, int(duration_ms))


def _coverage_metadata(hier: Any) -> dict[str, Any]:
    cov = hier.coverage
    if cov is None:
        return {}
    return {
        "decoded_duration_ms": cov.decoded_duration_ms,
        "coverage_ratio": cov.coverage_ratio,
        "is_complete": cov.is_complete,
        "unprocessed_ranges_ms": cov.unprocessed_ranges_ms,
        "sampling_strategy": cov.sampling_strategy,
    }


def _build_keyframe_units(
    keyframes: list[Any], kf_vecs: np.ndarray, thumb_key: str, final_dur: int
) -> list[PreparedSegmentUnit]:
    return [
        PreparedSegmentUnit(
            unit_key=kf.unit_key,
            kind="keyframe",
            start_ms=kf.timestamp_ms,
            end_ms=_keyframe_end_ms(idx, keyframes, final_dur),
            parent_unit_key=kf.shot_unit_key,
            thumbnail_key=thumb_key,
            vectors={QdrantStore.VECTOR_NAME_VISUAL: np.asarray(kf_vecs[idx], dtype=np.float32)},
        )
        for idx, kf in enumerate(keyframes)
    ]


def build_hierarchical_video_units(
    runtime: Any,
    asset_id: str,
    raw_path: Path,
    thumb_key: str,
    global_vec: np.ndarray,
    global_pts: list[int],
    dur_ms: int,
) -> list[PreparedSegmentUnit]:
    """Emit full-coverage global clip + shot + uniform/motion keyframe PreparedSegmentUnits."""
    hier = build_video_hierarchy(
        raw_path,
        asset_id,
        max_scan_frames=None,
        dedup_delta=0.0,
        uniform_stride_s=2.0,
        global_num_frames=runtime.lock_spec.retrieval.num_video_frames,
    )
    kf_imgs = [kf.image for kf in hier.keyframes]
    kf_vecs = runtime.encode_pil_images(kf_imgs) if kf_imgs else np.zeros((0, global_vec.size), dtype=np.float32)
    final_dur = max(1, dur_ms or hier.duration_ms)
    root = PreparedSegmentUnit(
        unit_key="global",
        kind="clip",
        start_ms=0,
        end_ms=final_dur,
        thumbnail_key=thumb_key,
        metadata={"frame_pts_ms": global_pts, **_coverage_metadata(hier)},
        vectors={QdrantStore.VECTOR_NAME_VISUAL: global_vec},
    )
    shots = _shot_units(hier.shots, hier.keyframes, kf_vecs, thumb_key, global_vec)
    kfs = _build_keyframe_units(hier.keyframes, kf_vecs, thumb_key, final_dur)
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
