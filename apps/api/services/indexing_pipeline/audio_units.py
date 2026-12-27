"""Canonical audio and video-audio-track ingestion segment/artifact builders."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from apps.api.services.indexing_batch import PreparedArtifactUnit, PreparedSegmentUnit
from apps.api.services.indexing_store import sha256_bytes
from apps.api.storage import QdrantStore
from src.vietmedia.perception.audio_clap import CLAP_MODEL_ID


def audio_feature_flags(runtime: Any) -> tuple[bool, bool]:
    """Return (asr_enabled, audio_clap_enabled) from active RuntimePolicy."""
    rp = getattr(runtime, "runtime_policy", None)
    fe = getattr(rp, "feature_extraction", None) if rp is not None else None
    if fe is None:
        return False, False
    return bool(getattr(fe, "asr_enabled", False)), bool(getattr(fe, "audio_clap_enabled", False))


def _asr_artifact_from_result(asr_res: dict[str, Any], source_hash: str) -> PreparedArtifactUnit | None:
    if asr_res.get("status") != "ok" or not (asr_res.get("text") or "").strip():
        return None
    chunks = list(asr_res.get("chunks") or [])
    return PreparedArtifactUnit(
        modality="asr",
        producer_version=str(asr_res.get("model_id") or "openai/whisper-large-v3-turbo"),
        source_hash=source_hash,
        text_content=str(asr_res["text"]).strip(),
        spans=chunks or None,
        metadata={"asr_status": "ok", "avg_confidence": asr_res.get("avg_confidence")},
        confidence=float(asr_res["avg_confidence"]) if asr_res.get("avg_confidence") is not None else None,
    )


def _clap_overlap_artifacts(
    asr_chunks: list[dict[str, Any]], source_hash: str, unit_key: str, s_ms: int, e_ms: int
) -> list[PreparedArtifactUnit]:
    overlap = [c for c in asr_chunks if int(c.get("end_ms", 0)) >= s_ms and int(c.get("start_ms", 0)) <= e_ms]
    txt = " ".join(str(c.get("text") or "").strip() for c in overlap).strip()
    if not txt:
        return []
    return [
        PreparedArtifactUnit(
            modality="asr",
            producer_version="openai/whisper-large-v3-turbo",
            source_hash=sha256_bytes(f"{source_hash}:{unit_key}".encode()),
            text_content=txt,
            spans=overlap,
        )
    ]


def _clap_chunk_units(
    clap_res: dict[str, Any],
    *,
    parent_unit_key: str | None,
    asr_chunks: list[dict[str, Any]],
    source_hash: str,
) -> list[PreparedSegmentUnit]:
    model_id = str(clap_res.get("model_id") or CLAP_MODEL_ID)
    out: list[PreparedSegmentUnit] = []
    for win in list(clap_res.get("windows") or []):
        s_ms = int(win["start_ms"])
        e_ms = max(s_ms + 1, int(win["end_ms"]))
        u_key = str(win["unit_key"])
        arts = _clap_overlap_artifacts(asr_chunks, source_hash, u_key, s_ms, e_ms)
        out.append(
            PreparedSegmentUnit(
                unit_key=u_key,
                kind="audio_chunk",
                start_ms=s_ms,
                end_ms=e_ms,
                parent_unit_key=parent_unit_key,
                metadata={"audio_status": "ok", "clap_model": model_id},
                vectors={QdrantStore.VECTOR_NAME_AUDIO: np.asarray(win["embedding"], dtype=np.float32)},
                artifacts=arts,
            )
        )
    return out


def _asr_only_units(
    asr_res: dict[str, Any], source_hash: str, dur_ms: int, parent_unit_key: str | None
) -> list[PreparedSegmentUnit]:
    chunks = list(asr_res.get("chunks") or [])
    if not chunks:
        return []
    out: list[PreparedSegmentUnit] = []
    for idx, ch in enumerate(chunks):
        s_ms = int(ch.get("start_ms", 0))
        e_ms = max(s_ms + 1, int(ch.get("end_ms", dur_ms or (s_ms + 1000))))
        txt = str(ch.get("text") or "").strip()
        if not txt:
            continue
        out.append(
            PreparedSegmentUnit(
                unit_key=f"aud_asr_{idx}",
                kind="audio_chunk",
                start_ms=s_ms,
                end_ms=e_ms,
                parent_unit_key=parent_unit_key,
                metadata={"audio_status": "ok"},
                artifacts=[
                    PreparedArtifactUnit(
                        modality="asr",
                        producer_version=str(asr_res.get("model_id") or "openai/whisper-large-v3-turbo"),
                        source_hash=sha256_bytes(f"{source_hash}:asr:{idx}".encode()),
                        text_content=txt,
                        spans=[ch],
                        confidence=float(ch["confidence"]) if ch.get("confidence") is not None else None,
                    )
                ],
            )
        )
    return out


def _decode_error_meta(asr_res: dict[str, Any], clap_res: dict[str, Any]) -> dict[str, Any] | None:
    for res in (asr_res, clap_res):
        if res.get("status") == "decode_error":
            return {"audio_status": "decode_error", "audio_error": str(res.get("error") or "decode_failed")}
    return None


def _audio_meta_summary(asr_res: dict[str, Any], clap_res: dict[str, Any], overall: str) -> dict[str, Any]:
    return {
        "audio_status": overall,
        "asr_status": asr_res.get("status", "disabled"),
        "clap_status": clap_res.get("status", "disabled"),
        "asr_avg_confidence": asr_res.get("avg_confidence"),
    }


def _collect_audio_units(
    asr_res: dict[str, Any], clap_res: dict[str, Any], source_hash: str, duration_ms: int, parent_unit_key: str | None
) -> list[PreparedSegmentUnit]:
    if clap_res.get("status") == "ok":
        chunks = list(asr_res.get("chunks") or [])
        return _clap_chunk_units(clap_res, parent_unit_key=parent_unit_key, asr_chunks=chunks, source_hash=source_hash)
    return _asr_only_units(asr_res, source_hash, duration_ms, parent_unit_key)


def _invoke_audio_extractors(
    runtime: Any, raw_path: Path, asr_on: bool, clap_on: bool, has_audio_stream: bool | None, duration_ms: int
) -> tuple[dict[str, Any], dict[str, Any]]:
    asr_res: dict[str, Any] = (
        runtime.transcribe_audio(raw_path, has_audio_stream=has_audio_stream, duration_ms=duration_ms) if asr_on else {}
    )
    clap_res: dict[str, Any] = runtime.encode_audio_windows(raw_path) if clap_on else {}
    return asr_res, clap_res


def _pick_overall_audio_status(
    asr_res: dict[str, Any], clap_res: dict[str, Any], units: list[PreparedSegmentUnit], asr_art: Any
) -> str:
    if units or asr_art:
        return "ok"
    for res in (asr_res, clap_res):
        if st := res.get("status"):
            return str(st)
    return "silence"


def build_audio_track_units(
    runtime: Any,
    raw_path: Path,
    *,
    source_hash: str,
    has_audio_stream: bool | None,
    duration_ms: int,
    parent_unit_key: str | None = None,
) -> tuple[list[PreparedSegmentUnit], list[PreparedArtifactUnit], dict[str, Any]]:
    """Run Whisper ASR and/or LAION-CLAP via runtime, distinguishing silence/no_audio/decode/low_conf."""
    asr_on, clap_on = audio_feature_flags(runtime)
    if has_audio_stream is False:
        return [], [], {"audio_status": "no_audio_stream"}
    if not asr_on and not clap_on:
        return [], [], {"audio_status": "feature_disabled"}
    asr_res, clap_res = _invoke_audio_extractors(runtime, raw_path, asr_on, clap_on, has_audio_stream, duration_ms)
    if err_meta := _decode_error_meta(asr_res, clap_res):
        return [], [], err_meta
    asr_art = _asr_artifact_from_result(asr_res, source_hash)
    units = _collect_audio_units(asr_res, clap_res, source_hash, duration_ms, parent_unit_key)
    overall = _pick_overall_audio_status(asr_res, clap_res, units, asr_art)
    return units, ([asr_art] if asr_art else []), _audio_meta_summary(asr_res, clap_res, overall)


def build_standalone_audio_units(
    runtime: Any, raw_path: Path, *, source_hash: str, has_audio_stream: bool | None, duration_ms: int
) -> tuple[list[PreparedSegmentUnit], dict[str, Any]]:
    """Build canonical segment units for a standalone audio asset (fail closed on disabled/invalid/no-stream)."""
    asr_on, clap_on = audio_feature_flags(runtime)
    if not asr_on and not clap_on:
        raise ValueError("audio_indexing_requires_asr_or_clap_enabled")
    units, root_arts, meta = build_audio_track_units(
        runtime,
        raw_path,
        source_hash=source_hash,
        has_audio_stream=has_audio_stream,
        duration_ms=duration_ms,
        parent_unit_key="global",
    )
    status = meta["audio_status"]
    if status == "decode_error":
        raise ValueError(f"audio_decode_error:{meta.get('audio_error', 'unknown')}")
    if status == "no_audio_stream":
        raise ValueError("audio_no_stream")
    safe_dur = max(1, duration_ms)
    root = PreparedSegmentUnit(
        unit_key="global",
        kind="audio_chunk",
        start_ms=0,
        end_ms=safe_dur,
        metadata=meta,
        artifacts=root_arts,
    )
    return [root, *units], meta


def attach_audio_artifacts_to_root(
    units: list[PreparedSegmentUnit],
    aud_units: list[PreparedSegmentUnit],
    aud_arts: list[PreparedArtifactUnit],
    aud_meta: dict[str, Any],
) -> list[PreparedSegmentUnit]:
    """Attach video-track ASR artifacts and audio metadata to the root clip segment without copying pipelines."""
    if units and (aud_arts or aud_meta):
        r0 = units[0]
        units[0] = PreparedSegmentUnit(
            unit_key=r0.unit_key,
            kind=r0.kind,
            start_ms=r0.start_ms,
            end_ms=r0.end_ms,
            bbox=r0.bbox,
            parent_unit_key=r0.parent_unit_key,
            thumbnail_key=r0.thumbnail_key,
            metadata={**(r0.metadata or {}), **aud_meta},
            vectors=r0.vectors,
            artifacts=[*r0.artifacts, *aud_arts],
            ocr_source_path=r0.ocr_source_path,
        )
    return [*units, *aud_units]
