"""Bounded batched encoding and per-segment thumbnail helpers for video/image indexing."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from apps.api.config import Settings
from apps.api.db import Asset, AssetVersion
from apps.api.services.indexing_batch import PreparedSegmentUnit
from apps.api.services.indexing_pipeline.audio_units import attach_audio_artifacts_to_root, build_audio_track_units
from apps.api.services.indexing_store import sha256_bytes
from apps.api.storage import ObjectStore, QdrantStore, build_object_key
from src.vietmedia.perception import generate_multiscale_regions, iter_selected_keyframes, plan_video_hierarchy
from src.vietmedia.retrieval import aggregate_frame_embeddings, sample_uniform_frames_with_timestamps

EMBED_IMAGE_BATCH_SIZE = 12


def encode_images_batched(runtime: Any, images: list[Any], *, batch_size: int = EMBED_IMAGE_BATCH_SIZE) -> np.ndarray:
    """Encode arbitrary PIL image lists in bounded <= 16 batches preserving exact order."""
    if not images:
        empty: np.ndarray = np.zeros((0, int(runtime.embedding_dim)), dtype=np.float32)
        return empty
    step = max(1, min(int(batch_size), 16))
    chunks = [
        np.asarray(runtime.encode_pil_images(images[i : i + step]), dtype=np.float32)
        for i in range(0, len(images), step)
    ]
    out: np.ndarray = np.concatenate(chunks, axis=0)
    return out


def _save_and_upload_thumb(
    img: Any, store: Any, ws_id: str, asset_id: str, ver_sha: str, tmp_dir: Path, tag: str
) -> str:
    p = tmp_dir / f"thumb_{tag}.jpg"
    img.convert("RGB").save(p, format="JPEG", quality=85)
    key = build_object_key(ws_id, asset_id, ver_sha, "thumb", sha256_bytes(p.read_bytes()), "jpg")
    store.upload_file(p, key, "image/jpeg")
    return key


def _shot_units_from_vecs(
    shots: list[Any],
    shot_vecs: dict[str, list[np.ndarray]],
    shot_mid_thumb: dict[str, str],
    fallback_thumb: str,
    global_vec: np.ndarray,
) -> list[PreparedSegmentUnit]:
    out: list[PreparedSegmentUnit] = []
    for s_idx, shot in enumerate(shots):
        s_key = f"shot_{s_idx}"
        vecs = shot_vecs.get(s_key) or []
        s_vec = aggregate_frame_embeddings(np.stack(vecs, axis=0), method="mean") if vecs else global_vec
        out.append(
            PreparedSegmentUnit(
                unit_key=s_key,
                kind="shot",
                start_ms=shot.start_ms,
                end_ms=max(shot.start_ms + 1, shot.end_ms),
                parent_unit_key="global",
                thumbnail_key=shot_mid_thumb.get(s_key, fallback_thumb),
                vectors={QdrantStore.VECTOR_NAME_VISUAL: s_vec},
            )
        )
    return out


def _keyframe_end_map(kf_meta: list[Any], final_dur: int) -> dict[str, int]:
    return {
        kf.unit_key: (
            max(int(kf.timestamp_ms) + 1, int(kf_meta[i + 1].timestamp_ms))
            if i + 1 < len(kf_meta)
            else max(int(kf.timestamp_ms) + 1, int(final_dur))
        )
        for i, kf in enumerate(kf_meta)
    }


def _mid_key_by_shot(kf_meta: list[Any]) -> dict[str, str]:
    grouped: dict[str, list[str]] = {}
    for kf in kf_meta:
        grouped.setdefault(kf.shot_unit_key, []).append(kf.unit_key)
    return {sk: ks[len(ks) // 2] for sk, ks in grouped.items()}


def _stream_keyframe_batches(
    runtime: Any, raw_path: Path, asset_id: str, hier: Any, thumb_key: str, final_dur: int, pub: dict[str, Any]
) -> tuple[list[PreparedSegmentUnit], dict[str, list[np.ndarray]], dict[str, str]]:
    end_map, mid_keys = _keyframe_end_map(hier.keyframes, final_dur), _mid_key_by_shot(hier.keyframes)
    kf_units: list[PreparedSegmentUnit] = []
    shot_vecs: dict[str, list[np.ndarray]] = {}
    shot_thumbs: dict[str, str] = {}
    for batch in iter_selected_keyframes(
        raw_path, hier.keyframes, max_scan_frames=None, batch_size=EMBED_IMAGE_BATCH_SIZE
    ):
        vecs = encode_images_batched(runtime, [kf.image for kf in batch])
        thumbs = _upload_keyframe_thumbs(batch, asset_id, pub)
        for idx, kf in enumerate(batch):
            v = np.asarray(vecs[idx], dtype=np.float32)
            tkey = thumbs.get(kf.unit_key, thumb_key)
            shot_vecs.setdefault(kf.shot_unit_key, []).append(v)
            if mid_keys.get(kf.shot_unit_key) == kf.unit_key:
                shot_thumbs[kf.shot_unit_key] = tkey
            kf_units.append(
                PreparedSegmentUnit(
                    unit_key=kf.unit_key,
                    kind="keyframe",
                    start_ms=kf.timestamp_ms,
                    end_ms=end_map[kf.unit_key],
                    parent_unit_key=kf.shot_unit_key,
                    thumbnail_key=tkey,
                    vectors={QdrantStore.VECTOR_NAME_VISUAL: v},
                )
            )
    return kf_units, shot_vecs, shot_thumbs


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


def _upload_keyframe_thumbs(valid_kfs: list[Any], asset_id: str, pub: dict[str, Any]) -> dict[str, str]:
    store, tmp_dir = pub.get("store"), pub.get("tmp_dir")
    ws_id, ver_sha = str(pub.get("workspace_id") or ""), str(pub.get("version_sha256") or "")
    if store is None or tmp_dir is None or not ws_id or not ver_sha:
        return {}
    return {
        kf.unit_key: _save_and_upload_thumb(kf.image, store, ws_id, asset_id, ver_sha, tmp_dir, kf.unit_key)
        for kf in valid_kfs
    }


def build_hierarchical_video_units(
    runtime: Any,
    asset_id: str,
    raw_path: Path,
    thumb_key: str,
    global_vec: np.ndarray,
    global_pts: list[int],
    dur_ms: int,
    **pub: Any,
) -> list[PreparedSegmentUnit]:
    """Emit full-coverage global clip + shot + bounded-streamed keyframe units (O(batch_size) PIL RAM)."""
    hier = plan_video_hierarchy(
        raw_path,
        asset_id,
        max_scan_frames=None,
        dedup_delta=0.0,
        uniform_stride_s=2.0,
        global_num_frames=runtime.lock_spec.retrieval.num_video_frames,
    )
    final_dur = max(1, dur_ms or hier.duration_ms)
    kf_units, shot_vecs, shot_thumbs = _stream_keyframe_batches(
        runtime, raw_path, asset_id, hier, thumb_key, final_dur, pub
    )
    root = PreparedSegmentUnit(
        unit_key="global",
        kind="clip",
        start_ms=0,
        end_ms=final_dur,
        thumbnail_key=thumb_key,
        metadata={"frame_pts_ms": global_pts, **_coverage_metadata(hier)},
        vectors={QdrantStore.VECTOR_NAME_VISUAL: global_vec},
    )
    shots = _shot_units_from_vecs(hier.shots, shot_vecs, shot_thumbs, thumb_key, global_vec)
    return [root, *shots, *kf_units]


def _encode_global_video_thumb(
    store: ObjectStore, runtime: Any, asset: Asset, version: AssetVersion, raw_path: Path, tmp_dir: Path
) -> tuple[str, Path, np.ndarray, list[int]]:
    frames, pts_ms = sample_uniform_frames_with_timestamps(
        raw_path, num_frames=runtime.lock_spec.retrieval.num_video_frames
    )
    thumb_path = tmp_dir / "thumb.jpg"
    frames[0].save(thumb_path, format="JPEG", quality=88)
    key = build_object_key(
        asset.workspace_id, asset.id, version.sha256, "thumb", sha256_bytes(thumb_path.read_bytes()), "jpg"
    )
    store.upload_file(thumb_path, key, "image/jpeg")
    vec = np.asarray(
        aggregate_frame_embeddings(
            encode_images_batched(runtime, frames), method=runtime.lock_spec.retrieval.video_pooling
        ),
        dtype=np.float32,
    )
    return key, thumb_path, vec, pts_ms


def _video_visual_units(
    store: ObjectStore,
    runtime: Any,
    asset: Asset,
    version: AssetVersion,
    raw_path: Path,
    tmp_dir: Path,
    dur_ms: int,
    hierarchical_enabled: bool,
) -> list[PreparedSegmentUnit]:
    thumb_key, thumb_path, vec, pts_ms = _encode_global_video_thumb(store, runtime, asset, version, raw_path, tmp_dir)
    if hierarchical_enabled:
        return build_hierarchical_video_units(
            runtime,
            asset.id,
            raw_path,
            thumb_key,
            vec,
            pts_ms,
            dur_ms,
            store=store,
            workspace_id=asset.workspace_id,
            version_sha256=version.sha256,
            tmp_dir=tmp_dir,
        )
    end_ms = max(1, dur_ms or (pts_ms[-1] + 1000 if pts_ms else 1000))
    return [
        PreparedSegmentUnit(
            unit_key="global",
            kind="clip",
            start_ms=0,
            end_ms=end_ms,
            thumbnail_key=thumb_key,
            metadata={"frame_pts_ms": pts_ms},
            vectors={QdrantStore.VECTOR_NAME_VISUAL: vec},
            ocr_source_path=thumb_path,
        )
    ]


def prepare_video_units(
    store: ObjectStore,
    runtime: Any,
    asset: Asset,
    version: AssetVersion,
    meta: dict[str, Any],
    raw_path: Path,
    tmp_dir: Path,
    cfg: Settings | None = None,
    *,
    hierarchical_enabled: bool = False,
) -> tuple[list[PreparedSegmentUnit], dict[str, Any]]:
    """Build video global/hierarchical visual units and attach optional audio-track artifacts."""
    version.has_audio = bool(meta.get("has_audio_stream"))
    dur_ms = int(meta.get("duration_ms") or 0)
    limit_ms = int(getattr(cfg, "max_video_duration_ms", 30 * 60 * 1000)) if cfg is not None else 30 * 60 * 1000
    if dur_ms > limit_ms:
        raise ValueError(f"video_duration_exceeds_limit:{dur_ms}>{limit_ms}")
    version.duration_ms = dur_ms if dur_ms > 0 else None
    units = _video_visual_units(store, runtime, asset, version, raw_path, tmp_dir, dur_ms, hierarchical_enabled)
    aud_units, aud_arts, aud_meta = build_audio_track_units(
        runtime,
        raw_path,
        source_hash=version.sha256,
        has_audio_stream=meta.get("has_audio_stream"),
        duration_ms=dur_ms,
        parent_unit_key="global",
    )
    return attach_audio_artifacts_to_root(units, aud_units, aud_arts, aud_meta), aud_meta


def build_region_image_units(runtime: Any, version: AssetVersion, raw_path: Path) -> list[PreparedSegmentUnit]:
    """Batch-encode whole image plus overlapping multi-scale regions in bounded <= 12 batches."""
    from PIL import Image

    pil_img = Image.open(raw_path).convert("RGB")
    regions = generate_multiscale_regions(pil_img)
    vecs = encode_images_batched(runtime, [pil_img, *[r.image for r in regions]])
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
