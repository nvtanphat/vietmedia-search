"""NB04 — Thin Kaggle orchestrator for derived features (real timestamps, shots, keyframes, audio probe).

No ground-truth accuracy claims for OCR/ASR/temporal segmentation without labeled GT.
Uses src.vietmedia.perception and src.vietmedia.retrieval.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from src.vietmedia.perception import (
    VietnameseASRAdapter,
    probe_media_metadata,
    select_adaptive_keyframes,
)
from src.vietmedia.retrieval import sample_uniform_frames


def _sha256_file(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main() -> None:
    import numpy as np

    run_id = os.environ["VMS_RUN_ID"]
    stage = os.environ.get("VMS_STAGE", "nb04")
    source_sha = os.environ["VMS_SOURCE_SHA256"]
    out = Path(os.environ["VMS_OUTPUT_DIR"])
    out.mkdir(parents=True, exist_ok=True)

    ms_root = Path(os.environ["VMS_MSVD_ROOT"])
    rows = json.loads((ms_root / "rows.json").read_text(encoding="utf-8"))[:20]

    asr = VietnameseASRAdapter()
    segments_out = []
    for r in rows:
        vp = ms_root / r["video"]
        meta = probe_media_metadata(vp)
        frames_pil = sample_uniform_frames(vp, num_frames=8)
        frames_np = [np.asarray(im) for im in frames_pil]
        dur_ms = int(meta["duration_ms"])
        if dur_ms > 0 and len(frames_np) > 1:
            timestamps_ms = [int(round(i * dur_ms / len(frames_np))) for i in range(len(frames_np))]
        elif dur_ms > 0:
            timestamps_ms = [0]
        else:
            timestamps_ms = None
        real_fps = float(meta["fps"]) if float(meta["fps"]) > 0 else 1.0
        segs = select_adaptive_keyframes(
            frames_np,
            fps=real_fps,
            clip_id=r["video"],
            max_keyframes=4,
            timestamps_ms=timestamps_ms,
        )
        asr_res = asr.transcribe(vp, has_audio_stream=meta["has_audio_stream"])
        segments_out.append(
            {
                "clip_id": r["video"],
                "probe_backend": meta["probe_backend"],
                "fps": meta["fps"],
                "duration_ms": meta["duration_ms"],
                "has_audio_stream": meta["has_audio_stream"],
                "segment_count": len(segs),
                "segments": [s.to_dict() for s in segs],
                "asr_status": asr_res["status"],
            }
        )

    rp = out / "derived_features_report.json"
    _write_json(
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
    _write_json(
        out / "manifest.json",
        {
            "schema_version": 1,
            "kind": "g3_nb04_derived_features_smoke",
            "stage": stage,
            "run_id": run_id,
            "source_sha256": source_sha,
            "files": {"derived_features_report.json": _sha256_file(rp)},
        },
    )
    (out / "SUCCESS").write_text(run_id + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
