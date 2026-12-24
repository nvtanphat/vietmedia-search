"""NB04 — Thin Kaggle orchestrator for derived features (real timestamps, shots, keyframes, audio probe).

No ground-truth accuracy claims for OCR/ASR/temporal segmentation without labeled GT.
Uses src.vietmedia.perception and src.vietmedia.retrieval.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from offline.evaluation import sha256_file, write_json
from src.vietmedia.perception import (
    VietnameseASRAdapter,
    probe_media_metadata,
    select_adaptive_keyframes,
)
from src.vietmedia.retrieval import sample_uniform_frames_with_timestamps


def _extract_clip_features(ms_root: Path, row: dict, asr: VietnameseASRAdapter, np_mod: Any) -> dict:
    vp = ms_root / row["video"]
    meta = probe_media_metadata(vp)
    frames_pil, timestamps_ms = sample_uniform_frames_with_timestamps(vp, num_frames=8)
    real_fps = float(meta["fps"]) if float(meta["fps"]) > 0 else 1.0
    segs = select_adaptive_keyframes(
        [np_mod.asarray(im) for im in frames_pil],
        fps=real_fps,
        clip_id=row["video"],
        max_keyframes=4,
        timestamps_ms=timestamps_ms,
    )
    asr_res = asr.transcribe(vp, has_audio_stream=meta["has_audio_stream"])
    return {
        "clip_id": row["video"],
        "probe_backend": meta["probe_backend"],
        "fps": meta["fps"],
        "duration_ms": meta["duration_ms"],
        "has_audio_stream": meta["has_audio_stream"],
        "segment_count": len(segs),
        "segments": [s.to_dict() for s in segs],
        "asr_status": asr_res["status"],
    }


def main() -> None:
    import numpy as np

    run_id, stage, source_sha = (
        os.environ["VMS_RUN_ID"],
        os.environ.get("VMS_STAGE", "nb04"),
        os.environ["VMS_SOURCE_SHA256"],
    )
    out = Path(os.environ["VMS_OUTPUT_DIR"])
    out.mkdir(parents=True, exist_ok=True)
    ms_root = Path(os.environ["VMS_MSVD_ROOT"])
    rows = json.loads((ms_root / "rows.json").read_text(encoding="utf-8"))[:20]
    asr = VietnameseASRAdapter()
    segments_out = [_extract_clip_features(ms_root, r, asr, np) for r in rows]
    rp = out / "derived_features_report.json"
    write_json(
        rp,
        {
            "schema_version": 2,
            "kind": "g3_nb04_derived_features_smoke",
            "stage": stage,
            "run_id": run_id,
            "core_sha256": os.environ.get("VMS_CORE_SHA256"),
            "clips_processed": len(segments_out),
            "note": "Real media metadata/timestamps via ffprobe/OpenCV; MSVD-Vi has no temporal/ASR ground truth.",
            "clips": segments_out,
        },
    )
    write_json(
        out / "manifest.json",
        {
            "schema_version": 1,
            "kind": "g3_nb04_derived_features_smoke",
            "stage": stage,
            "run_id": run_id,
            "source_sha256": source_sha,
            "files": {"derived_features_report.json": sha256_file(rp)},
        },
    )
    (out / "SUCCESS").write_text(run_id + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
