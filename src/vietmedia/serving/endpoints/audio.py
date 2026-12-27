"""Single-GPU-owner Whisper Large V3 Turbo ASR and LAION-CLAP audio serving endpoints."""

from __future__ import annotations

import base64
import tempfile
import time
import wave
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import Depends, FastAPI, HTTPException, status
from pydantic import BaseModel, Field

from src.vietmedia.perception.audio_asr import UnifiedASRAdapter, extract_audio_wav_pcm
from src.vietmedia.perception.audio_clap import CLAP_SAMPLE_RATE, ClapAudioEncoder, slice_audio_windows
from src.vietmedia.serving.residency import ModelSlotSpec

DEFAULT_ASR_MODEL_ID = "openai/whisper-large-v3-turbo"
DEFAULT_ASR_MODEL_REVISION = "41f01f3fe87f28c78e2fbf8b568835947dd65ed9"
ASR_SLOT_VRAM_MB = 2200
CLAP_SLOT_VRAM_MB = 1400


class InternalAudioTranscribeRequest(BaseModel):
    audio_b64: str = Field(min_length=4, max_length=60_000_000)
    filename_ext: str = Field(default="wav", pattern="^[a-z0-9]{1,8}$")
    has_audio_stream: bool | None = None
    duration_ms: int = 0


class InternalAudioEmbedRequest(BaseModel):
    audio_b64: str = Field(min_length=4, max_length=60_000_000)
    filename_ext: str = Field(default="wav", pattern="^[a-z0-9]{1,8}$")
    window_s: float = Field(default=10.0, gt=0.5, le=60.0)
    stride_s: float = Field(default=5.0, gt=0.5, le=60.0)


class InternalAudioTextRequest(BaseModel):
    texts: list[str] = Field(min_length=1, max_length=32)


def _decode_audio_to_file(audio_b64: str, ext: str, dst_dir: Path) -> Path:
    try:
        raw = base64.b64decode(audio_b64.encode("ascii"), validate=True)
    except Exception as exc:
        raise ValueError("invalid_audio_base64") from exc
    if not raw:
        raise ValueError("empty_audio_payload")
    out = dst_dir / f"input.{ext}"
    out.write_bytes(raw)
    return out


def _feature_flag(runtime: Any, name: str) -> bool:
    rp = getattr(runtime, "runtime_policy", None)
    fe = getattr(rp, "feature_extraction", None) if rp is not None else None
    return bool(getattr(fe, name, False))


def _ensure_asr_slot(runtime: Any) -> UnifiedASRAdapter:
    if not _feature_flag(runtime, "asr_enabled"):
        raise RuntimeError("audio_asr_disabled_in_policy")
    spec = ModelSlotSpec("asr_whisper", "evictable", ASR_SLOT_VRAM_MB)

    def _evict() -> None:
        ad = getattr(runtime, "_asr", None)
        if ad is not None:
            ad.unload()
            runtime._asr = None

    runtime._residency.acquire(spec, _evict)
    if getattr(runtime, "_asr", None) is None:
        ad = UnifiedASRAdapter(
            DEFAULT_ASR_MODEL_ID,
            revision=DEFAULT_ASR_MODEL_REVISION,
            backend="transformers",
            device=runtime.settings.ai_device,
        )
        t0 = time.perf_counter()
        ad.load()
        runtime._tls.load_info = {"model_load_ms": (time.perf_counter() - t0) * 1000}
        runtime._asr = ad
    return runtime._asr  # type: ignore[no-any-return]


def _ensure_clap_slot(runtime: Any) -> ClapAudioEncoder:
    if not _feature_flag(runtime, "audio_clap_enabled"):
        raise RuntimeError("audio_clap_disabled_in_policy")
    spec = ModelSlotSpec("audio_clap", "evictable", CLAP_SLOT_VRAM_MB)

    def _evict() -> None:
        enc = getattr(runtime, "_clap", None)
        if enc is not None:
            enc.unload()
            runtime._clap = None

    runtime._residency.acquire(spec, _evict)
    if getattr(runtime, "_clap", None) is None:
        enc = ClapAudioEncoder(device=runtime.settings.ai_device)
        t0 = time.perf_counter()
        enc.load()
        runtime._tls.load_info = {"model_load_ms": (time.perf_counter() - t0) * 1000}
        runtime._clap = enc
    return runtime._clap  # type: ignore[no-any-return]


def _read_pcm16_mono(wav_path: Path) -> np.ndarray:
    with wave.open(str(wav_path), "rb") as wf:
        raw = wf.readframes(wf.getnframes())
        ch = max(1, wf.getnchannels())
    arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    out: np.ndarray = arr.reshape(-1, ch).mean(axis=1) if ch > 1 else arr
    return out


def transcribe_audio_with_residency(
    runtime: Any, audio_path: Path, *, has_audio_stream: bool | None = None, duration_ms: int = 0
) -> dict[str, Any]:
    """Extract 16 kHz mono WAV and run resident Whisper Large V3 Turbo inside DeadlineScheduler."""

    def _work() -> dict[str, Any]:
        with tempfile.TemporaryDirectory(prefix="vms_asr_") as td:
            wav_path = Path(td) / "a16k.wav"
            ext = extract_audio_wav_pcm(audio_path, wav_path, sample_rate=16000)
            if ext["status"] != "ok":
                return {**ext, "text": "", "chunks": [], "avg_confidence": 0.0, "rtf": 0.0}
            asr = _ensure_asr_slot(runtime)
            res = asr.transcribe(
                wav_path, has_audio_stream=has_audio_stream, duration_ms=duration_ms or ext["duration_ms"]
            )
            res["active_generation"] = runtime.active_generation
            res["model_id"] = asr.model_id
            return res

    budget = runtime._effective_budget_s(None, "asr_whisper") if hasattr(runtime, "_effective_budget_s") else 180.0
    is_hot = runtime.is_slot_resident("asr_whisper") if hasattr(runtime, "is_slot_resident") else False
    out: dict[str, Any] = (
        runtime._run_bounded(_work, timeout_s=budget, lane="qa", observe_cost=is_hot)
        if hasattr(runtime, "_run_bounded")
        else _work()
    )
    return out


def _embed_audio_windows_impl(runtime: Any, audio_path: Path, window_s: float, stride_s: float) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="vms_clap_rt_") as td:
        wav_path = Path(td) / "a48k.wav"
        ext = extract_audio_wav_pcm(audio_path, wav_path, sample_rate=CLAP_SAMPLE_RATE)
        if ext["status"] != "ok":
            return {
                "status": ext["status"],
                "error": ext.get("error"),
                "duration_ms": ext["duration_ms"],
                "windows": [],
            }
        wav = _read_pcm16_mono(wav_path)
    wins = slice_audio_windows(wav, sample_rate=CLAP_SAMPLE_RATE, window_s=window_s, stride_s=stride_s)
    if not wins:
        return {"status": "silence", "duration_ms": ext["duration_ms"], "windows": []}
    enc = _ensure_clap_slot(runtime)
    embs = enc.encode_audio_waveforms([w.waveform for w in wins], sample_rate=CLAP_SAMPLE_RATE)
    rows = [
        {"unit_key": w.unit_key, "start_ms": w.start_ms, "end_ms": w.end_ms, "embedding": embs[i].tolist()}
        for i, w in enumerate(wins)
    ]
    return {
        "status": "ok",
        "duration_ms": ext["duration_ms"],
        "embedding_dim": enc.embedding_dim,
        "model_id": enc.model_id,
        "active_generation": runtime.active_generation,
        "windows": rows,
    }


def embed_audio_with_residency(
    runtime: Any, audio_path: Path, *, window_s: float = 10.0, stride_s: float = 5.0
) -> dict[str, Any]:
    """Extract 48 kHz mono WAV, slice non-silent windows, and embed in 512-d CLAP space inside scheduler."""
    budget = runtime._effective_budget_s(None, "audio_clap") if hasattr(runtime, "_effective_budget_s") else 180.0
    is_hot = runtime.is_slot_resident("audio_clap") if hasattr(runtime, "is_slot_resident") else False
    work = lambda: _embed_audio_windows_impl(runtime, audio_path, window_s, stride_s)  # noqa: E731
    out: dict[str, Any] = (
        runtime._run_bounded(work, timeout_s=budget, lane="retrieval", observe_cost=is_hot)
        if hasattr(runtime, "_run_bounded")
        else work()
    )
    return out


def encode_audio_text_with_residency(runtime: Any, texts: list[str]) -> dict[str, Any]:
    """Encode acoustic text queries into separate 512-d LAION-CLAP space inside scheduler."""

    def _work() -> dict[str, Any]:
        enc = _ensure_clap_slot(runtime)
        embs = enc.encode_texts(texts)
        return {
            "embeddings": embs.tolist(),
            "embedding_dim": enc.embedding_dim,
            "model_id": enc.model_id,
            "active_generation": runtime.active_generation,
        }

    budget = runtime._effective_budget_s(None, "audio_clap") if hasattr(runtime, "_effective_budget_s") else 180.0
    is_hot = runtime.is_slot_resident("audio_clap") if hasattr(runtime, "is_slot_resident") else False
    out: dict[str, Any] = (
        runtime._run_bounded(_work, timeout_s=budget, lane="retrieval", observe_cost=is_hot)
        if hasattr(runtime, "_run_bounded")
        else _work()
    )
    return out


def _call_audio_op(fn: Any, call_bounded: Any) -> Any:
    try:
        return call_bounded(fn)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except RuntimeError as exc:
        msg = str(exc)
        if "disabled_in_policy" in msg:
            raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=msg) from exc
        raise


def register_audio_routes(app: FastAPI, auth_dep: Any, call_bounded: Any) -> None:
    """Attach single-GPU-owner Whisper ASR and LAION-CLAP routes to internal serving app."""

    @app.post("/internal/audio/transcribe", dependencies=[Depends(auth_dep)])
    def audio_transcribe(body: InternalAudioTranscribeRequest) -> dict[str, Any]:
        def _run() -> dict[str, Any]:
            with tempfile.TemporaryDirectory(prefix="vms_srv_asr_") as td:
                ap = _decode_audio_to_file(body.audio_b64, body.filename_ext, Path(td))
                return transcribe_audio_with_residency(
                    app.state.runtime, ap, has_audio_stream=body.has_audio_stream, duration_ms=body.duration_ms
                )

        out: dict[str, Any] = _call_audio_op(_run, call_bounded)
        return {**out, "active_generation": app.state.runtime.active_generation}

    @app.post("/internal/audio/embed", dependencies=[Depends(auth_dep)])
    def audio_embed(body: InternalAudioEmbedRequest) -> dict[str, Any]:
        def _run() -> dict[str, Any]:
            with tempfile.TemporaryDirectory(prefix="vms_srv_clap_") as td:
                ap = _decode_audio_to_file(body.audio_b64, body.filename_ext, Path(td))
                return embed_audio_with_residency(app.state.runtime, ap, window_s=body.window_s, stride_s=body.stride_s)

        out: dict[str, Any] = _call_audio_op(_run, call_bounded)
        return {**out, "active_generation": app.state.runtime.active_generation}

    @app.post("/internal/audio/embed-text", dependencies=[Depends(auth_dep)])
    def audio_embed_text(body: InternalAudioTextRequest) -> dict[str, Any]:
        out: dict[str, Any] = _call_audio_op(
            lambda: encode_audio_text_with_residency(app.state.runtime, body.texts), call_bounded
        )
        return out
