"""LAION-CLAP acoustic encoder (512-d separate space) and bounded audio windowing."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from src.vietmedia.perception.acoustic_query import (
    _VI_EN_ACOUSTIC_TERMS,
    strip_vi_diacritics,
    translate_acoustic_query_vi_to_en,
)
from src.vietmedia.retrieval.engine import validate_and_normalize_embeddings

__all__ = [
    "CLAP_EMBEDDING_DIM",
    "CLAP_MODEL_ID",
    "CLAP_MODEL_REVISION",
    "CLAP_SAMPLE_RATE",
    "MAX_AUDIO_LOAD_SECONDS",
    "AudioWindow",
    "ClapAudioEncoder",
    "_VI_EN_ACOUSTIC_TERMS",
    "_strip_vi_diacritics",
    "slice_audio_windows",
    "translate_acoustic_query_vi_to_en",
]

_strip_vi_diacritics = strip_vi_diacritics
CLAP_MODEL_ID = "laion/clap-htsat-unfused"
CLAP_MODEL_REVISION = "8fa0f1c6d0433df6e97c127f64b2a1d6c0dcda8a"
CLAP_EMBEDDING_DIM = 512
CLAP_SAMPLE_RATE = 48000
MAX_AUDIO_LOAD_SECONDS = 30 * 60


@dataclass(frozen=True)
class AudioWindow:
    """Sliding acoustic window preserving sample-accurate timestamps."""

    unit_key: str
    start_ms: int
    end_ms: int
    waveform: np.ndarray


def slice_audio_windows(
    waveform: np.ndarray,
    *,
    sample_rate: int = CLAP_SAMPLE_RATE,
    window_s: float = 10.0,
    stride_s: float = 5.0,
    silence_rms: float = 0.0005,
) -> list[AudioWindow]:
    """Slice mono float waveform into overlapping windows, dropping pure silence."""
    arr = np.asarray(waveform, dtype=np.float32).reshape(-1)
    if arr.size == 0 or sample_rate <= 0:
        return []
    win_n = max(1, int(round(window_s * sample_rate)))
    step_n = max(1, int(round(stride_s * sample_rate)))
    out: list[AudioWindow] = []
    idx = 0
    for start in range(0, arr.size, step_n):
        seg = arr[start : start + win_n]
        if seg.size == 0:
            break
        rms = float(np.sqrt(np.mean(seg * seg)))
        if rms >= silence_rms:
            s_ms = int(round((start / sample_rate) * 1000.0))
            e_ms = int(round(((start + seg.size) / sample_rate) * 1000.0))
            out.append(AudioWindow(f"aud_{idx}", s_ms, max(s_ms + 1, e_ms), seg))
            idx += 1
        if start + win_n >= arr.size:
            break
    return out


def _read_bounded_wav_bytes(wf: Any, max_seconds: float) -> tuple[bytes, int, int, int]:
    sr, ch, sw = wf.getframerate(), max(1, wf.getnchannels()), wf.getsampwidth()
    n_frames = wf.getnframes()
    if sr > 0 and n_frames / sr > max_seconds:
        raise ValueError(f"audio_duration_exceeds_limit:{n_frames / sr:.1f}>{max_seconds:.1f}")
    max_frames = int(max(1, max_seconds * max(sr, 1)))
    raw = wf.readframes(min(n_frames, max_frames)) if (sr == CLAP_SAMPLE_RATE and sw == 2) else b""
    return raw, sr, ch, sw


def _load_wav_48k_mono(
    audio_path: Path, tmp_dir: Path, *, max_seconds: float = MAX_AUDIO_LOAD_SECONDS
) -> np.ndarray | None:
    import wave

    from src.vietmedia.perception.audio_asr import extract_audio_wav_pcm

    wav_path = audio_path
    if audio_path.suffix.lower() != ".wav":
        ext = extract_audio_wav_pcm(audio_path, tmp_dir / "a48k.wav", sample_rate=CLAP_SAMPLE_RATE)
        if ext["status"] != "ok":
            return None
        wav_path = Path(ext["wav_path"])
    with wave.open(str(wav_path), "rb") as wf:
        raw, _sr, ch, _sw = _read_bounded_wav_bytes(wf, max_seconds)
    if not raw:
        ext = extract_audio_wav_pcm(audio_path, tmp_dir / "a48k.wav", sample_rate=CLAP_SAMPLE_RATE)
        if ext["status"] != "ok":
            return None
        with wave.open(ext["wav_path"], "rb") as wf2:
            raw, _sr2, ch, _sw2 = _read_bounded_wav_bytes(wf2, max_seconds)
    arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    out: np.ndarray = arr.reshape(-1, ch).mean(axis=1) if ch > 1 else arr
    return out


class ClapAudioEncoder:
    """Lazy-loaded LAION-CLAP encoder operating strictly in a separate 512-d acoustic vector space."""

    def __init__(
        self,
        model_id: str = CLAP_MODEL_ID,
        *,
        revision: str | None = CLAP_MODEL_REVISION,
        device: str = "cuda",
        embedding_dim: int = CLAP_EMBEDDING_DIM,
    ) -> None:
        self.model_id = model_id
        self.revision = revision if model_id == CLAP_MODEL_ID else None
        self.device = device
        self.embedding_dim = embedding_dim
        self.model: Any = None
        self.processor: Any = None

    def load(self) -> None:
        from transformers import ClapModel, ClapProcessor

        kw = {"revision": self.revision} if self.revision else {}
        self.processor = ClapProcessor.from_pretrained(self.model_id, **kw)
        self.model = ClapModel.from_pretrained(self.model_id, **kw).to(self.device)
        self.model.eval()

    def unload(self) -> None:
        import gc

        self.model = None
        self.processor = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def encode_audio_waveforms(
        self, waveforms: list[np.ndarray], *, sample_rate: int = CLAP_SAMPLE_RATE, batch_size: int = 16
    ) -> np.ndarray:
        """Encode mono waveforms into L2-normalized 512-d acoustic vectors."""
        if self.model is None or self.processor is None:
            raise RuntimeError("Call load() before encode_audio_waveforms()")
        if not waveforms:
            empty: np.ndarray = np.zeros((0, self.embedding_dim), dtype=np.float32)
            return empty
        import torch

        chunks: list[np.ndarray] = []
        for i in range(0, len(waveforms), batch_size):
            batch = [np.asarray(w, dtype=np.float32).reshape(-1) for w in waveforms[i : i + batch_size]]
            with torch.inference_mode():
                inp = self.processor(audio=batch, sampling_rate=sample_rate, return_tensors="pt").to(self.device)
                feats = self.model.get_audio_features(**inp)
                if hasattr(feats, "pooler_output") and feats.pooler_output is not None:
                    feats = feats.pooler_output
                chunks.append(feats.float().cpu().numpy())
        return validate_and_normalize_embeddings(np.concatenate(chunks, axis=0), expected_dim=self.embedding_dim)

    def encode_texts(self, texts: list[str], *, batch_size: int = 32) -> np.ndarray:
        """Encode text queries into L2-normalized 512-d acoustic space."""
        if self.model is None or self.processor is None:
            raise RuntimeError("Call load() before encode_texts()")
        if not texts:
            empty: np.ndarray = np.zeros((0, self.embedding_dim), dtype=np.float32)
            return empty
        import torch

        chunks: list[np.ndarray] = []
        for i in range(0, len(texts), batch_size):
            with torch.inference_mode():
                inp = self.processor(text=texts[i : i + batch_size], return_tensors="pt", padding=True).to(self.device)
                feats = self.model.get_text_features(**inp)
                if hasattr(feats, "pooler_output") and feats.pooler_output is not None:
                    feats = feats.pooler_output
                chunks.append(feats.float().cpu().numpy())
        return validate_and_normalize_embeddings(np.concatenate(chunks, axis=0), expected_dim=self.embedding_dim)

    def encode_audio_file_windows(
        self, audio_path: Path, *, window_s: float = 10.0, stride_s: float = 5.0
    ) -> tuple[list[AudioWindow], np.ndarray]:
        """Load mono 48 kHz waveform via FFmpeg/stdlib WAV (no librosa required), slice, and embed."""
        import tempfile

        with tempfile.TemporaryDirectory(prefix="vms_clap_") as td:
            wav = _load_wav_48k_mono(audio_path, Path(td))
        if wav is None:
            return [], np.zeros((0, self.embedding_dim), dtype=np.float32)
        windows = slice_audio_windows(wav, sample_rate=CLAP_SAMPLE_RATE, window_s=window_s, stride_s=stride_s)
        if not windows:
            return [], np.zeros((0, self.embedding_dim), dtype=np.float32)
        return windows, self.encode_audio_waveforms([w.waveform for w in windows], sample_rate=CLAP_SAMPLE_RATE)
