"""Unified Vietnamese ASR adapter (faster-whisper / PhoWhisper), audio extraction, and WER/CER."""

from __future__ import annotations

import math
import shutil
import subprocess
import time
import unicodedata
import wave
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from src.vietmedia.perception.media import detect_audio_stream


@dataclass(frozen=True)
class ASRChunk:
    """Timestamped speech transcription segment with confidence provenance."""

    start_ms: int
    end_ms: int
    text: str
    confidence: float
    no_speech_prob: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _read_wav_rms(wav_path: Path) -> tuple[float, int]:
    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)
    if not raw or sr <= 0:
        return 0.0, 0
    samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    rms = float(np.sqrt(np.mean(samples * samples))) if samples.size > 0 else 0.0
    return rms, int(round((n_frames / sr) * 1000.0))


def _safe_detect_audio(media_path: Path) -> tuple[bool | None, str | None]:
    try:
        return detect_audio_stream(media_path), None
    except (RuntimeError, OSError) as exc:
        return None, str(exc)[:200]


def _run_ffmpeg_wav(media_path: Path, out_wav: Path, sample_rate: int, timeout_s: float) -> dict[str, Any] | None:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        return {"status": "decode_error", "error": "ffmpeg_not_found", "duration_ms": 0, "rms": 0.0}
    cmd = [
        ffmpeg,
        "-y",
        "-i",
        str(media_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(int(sample_rate)),
        "-c:a",
        "pcm_s16le",
        "-f",
        "wav",
        str(out_wav),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=timeout_s)
    except subprocess.TimeoutExpired:
        return {"status": "decode_error", "error": f"ffmpeg_timeout:{timeout_s}s", "duration_ms": 0, "rms": 0.0}
    if proc.returncode != 0 or not out_wav.is_file():
        return {"status": "decode_error", "error": (proc.stderr or "ffmpeg_failed")[:200], "duration_ms": 0, "rms": 0.0}
    return None


def extract_audio_wav_pcm(
    media_path: Path,
    out_wav: Path,
    *,
    sample_rate: int = 16000,
    silence_rms_threshold: float = 0.0005,
    timeout_s: float = 120.0,
) -> dict[str, Any]:
    """Extract mono PCM16 WAV via FFmpeg at requested sample rate with explicit status and timeout checks."""
    if not media_path.is_file():
        return {"status": "decode_error", "error": f"file_not_found:{media_path}", "duration_ms": 0, "rms": 0.0}
    has_audio, probe_err = _safe_detect_audio(media_path)
    if probe_err is not None:
        return {"status": "decode_error", "error": probe_err, "duration_ms": 0, "rms": 0.0}
    if has_audio is False:
        return {"status": "no_audio_stream", "duration_ms": 0, "rms": 0.0}
    if err := _run_ffmpeg_wav(media_path, out_wav, sample_rate, timeout_s):
        return err
    rms, dur_ms = _read_wav_rms(out_wav)
    status = "silence" if (dur_ms <= 0 or rms < silence_rms_threshold) else "ok"
    return {"status": status, "wav_path": str(out_wav), "duration_ms": dur_ms, "rms": round(rms, 6)}


def extract_audio_wav_16k(
    media_path: Path,
    out_wav: Path,
    *,
    silence_rms_threshold: float = 0.0005,
) -> dict[str, Any]:
    """Extract mono 16 kHz PCM WAV via FFmpeg with explicit no-audio/decode/silence checks."""
    return extract_audio_wav_pcm(media_path, out_wav, sample_rate=16000, silence_rms_threshold=silence_rms_threshold)


def _levenshtein_seq(ref: list[str], hyp: list[str]) -> int:
    if not ref:
        return len(hyp)
    prev = list(range(len(hyp) + 1))
    for i, r_tok in enumerate(ref, start=1):
        curr = [i, *([0] * len(hyp))]
        for j, h_tok in enumerate(hyp, start=1):
            cost = 0 if r_tok == h_tok else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[-1]


def compute_wer_cer(reference: str, hypothesis: str) -> tuple[float, float]:
    """Compute NFC-normalized Vietnamese WER and CER."""
    ref_n = " ".join(unicodedata.normalize("NFC", reference).lower().split())
    hyp_n = " ".join(unicodedata.normalize("NFC", hypothesis).lower().split())
    ref_w, hyp_w = ref_n.split(), hyp_n.split()
    wer = _levenshtein_seq(ref_w, hyp_w) / max(1, len(ref_w))
    ref_c, hyp_c = list(ref_n.replace(" ", "")), list(hyp_n.replace(" ", ""))
    cer = _levenshtein_seq(ref_c, hyp_c) / max(1, len(ref_c))
    return round(wer, 6), round(cer, 6)


def _format_asr_result(
    chunks: list[ASRChunk],
    duration_ms: int,
    elapsed_s: float,
    *,
    min_confidence: float,
    max_no_speech_prob: float,
) -> dict[str, Any]:
    kept = [c for c in chunks if c.text and c.confidence >= min_confidence and c.no_speech_prob <= max_no_speech_prob]
    rtf = round(elapsed_s / max(0.001, duration_ms / 1000.0), 4) if duration_ms > 0 else 0.0
    if not kept:
        return {
            "status": "low_confidence",
            "text": "",
            "chunks": [],
            "avg_confidence": 0.0,
            "duration_ms": duration_ms,
            "rtf": rtf,
        }
    avg_conf = round(sum(c.confidence for c in kept) / len(kept), 4)
    return {
        "status": "ok",
        "text": " ".join(c.text for c in kept).strip(),
        "chunks": [c.to_dict() for c in kept],
        "avg_confidence": avg_conf,
        "duration_ms": duration_ms,
        "rtf": rtf,
    }


class UnifiedASRAdapter:
    """Lazy-loaded Vietnamese ASR adapter supporting faster-whisper (FP16) and HF transformers."""

    def __init__(
        self,
        model_id: str = "large-v3-turbo",
        *,
        revision: str | None = None,
        backend: str = "faster_whisper",
        device: str = "cuda",
        compute_type: str = "float16",
        language: str = "vi",
        min_confidence: float = 0.35,
        max_no_speech_prob: float = 0.85,
    ) -> None:
        if backend not in ("faster_whisper", "transformers"):
            raise ValueError(f"Unsupported ASR backend: {backend!r}")
        self.model_id = model_id
        self.revision = revision
        self.backend = backend
        self.device = device
        self.compute_type = compute_type
        self.language = language
        self.min_confidence = min_confidence
        self.max_no_speech_prob = max_no_speech_prob
        self._engine: Any = None

    def load(self) -> None:
        if self.backend == "faster_whisper":
            from faster_whisper import WhisperModel

            self._engine = WhisperModel(self.model_id, device=self.device, compute_type=self.compute_type)
            return
        import torch
        from transformers import pipeline

        dev_idx = 0 if self.device == "cuda" else -1
        torch_dtype = torch.float16 if self.device == "cuda" else torch.float32
        kw: dict[str, Any] = {"revision": self.revision} if self.revision else {}
        self._engine = pipeline(
            "automatic-speech-recognition",
            model=self.model_id,
            device=dev_idx,
            dtype=torch_dtype,
            **kw,
        )

    def unload(self) -> None:
        import gc

        self._engine = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def _load_wav_array_16k(self, audio_path: Path) -> Any:
        if audio_path.suffix.lower() != ".wav":
            return str(audio_path)
        import numpy as np

        with wave.open(str(audio_path), "rb") as wf:
            if wf.getframerate() != 16000 or wf.getsampwidth() != 2:
                return str(audio_path)
            raw = wf.readframes(wf.getnframes())
            ch = max(1, wf.getnchannels())
        arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        return arr.reshape(-1, ch).mean(axis=1) if ch > 1 else arr

    def _run_faster_whisper(self, audio_path: Path) -> tuple[list[ASRChunk], int]:
        inp = self._load_wav_array_16k(audio_path)
        segs, info = self._engine.transcribe(inp, language=self.language, vad_filter=True, beam_size=5)
        chunks = [
            ASRChunk(
                int(round(s.start * 1000.0)),
                int(round(s.end * 1000.0)),
                str(getattr(s, "text", "") or "").strip(),
                round(max(0.0, min(1.0, math.exp(float(getattr(s, "avg_logprob", -1.0) or -1.0)))), 4),
                round(float(getattr(s, "no_speech_prob", 0.0) or 0.0), 4),
            )
            for s in segs
        ]
        return chunks, int(round(float(getattr(info, "duration", 0.0) or 0.0) * 1000.0))

    def _parse_hf_chunk(self, ch: dict[str, Any]) -> tuple[ASRChunk, int]:
        ts = ch.get("timestamp") or (0.0, 0.0)
        s_ms = int(round(float(ts[0] or 0.0) * 1000.0))
        end_raw = ts[1] if ts[1] is not None else ts[0]
        e_ms = int(round(float(end_raw or 0.0) * 1000.0))
        return ASRChunk(s_ms, max(s_ms + 1, e_ms), str(ch.get("text") or "").strip(), 0.75, 0.0), e_ms

    def _run_transformers(self, audio_path: Path) -> tuple[list[ASRChunk], int]:
        inp = self._load_wav_array_16k(audio_path)
        res = self._engine(
            inp, return_timestamps=True, generate_kwargs={"language": self.language, "task": "transcribe"}
        )
        chunks: list[ASRChunk] = []
        max_end_ms = 0
        for ch in list(res.get("chunks") or []):
            parsed, e_ms = self._parse_hf_chunk(ch)
            max_end_ms = max(max_end_ms, e_ms)
            chunks.append(parsed)
        raw_text = str(res.get("text") or "").strip()
        if not chunks and raw_text:
            chunks.append(ASRChunk(0, 1000, raw_text, 0.75, 0.0))
        return chunks, max_end_ms

    def transcribe(
        self, audio_path: Path, *, has_audio_stream: bool | None = None, duration_ms: int = 0
    ) -> dict[str, Any]:
        if has_audio_stream is False or not audio_path.is_file():
            st = "no_audio_stream" if has_audio_stream is False else "decode_error"
            return {"status": st, "text": "", "chunks": [], "avg_confidence": 0.0, "duration_ms": 0, "rtf": 0.0}
        if self._engine is None:
            raise RuntimeError("Call load() before transcribe()")
        t0 = time.perf_counter()
        chunks, inferred_dur = (
            self._run_faster_whisper(audio_path)
            if self.backend == "faster_whisper"
            else self._run_transformers(audio_path)
        )
        return _format_asr_result(
            chunks,
            duration_ms or inferred_dur,
            time.perf_counter() - t0,
            min_confidence=self.min_confidence,
            max_no_speech_prob=self.max_no_speech_prob,
        )
