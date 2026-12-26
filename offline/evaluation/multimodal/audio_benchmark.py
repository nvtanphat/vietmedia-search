"""GATE V3-4 benchmark: Vietnamese ASR (PhoWhisper vs Whisper Turbo) + LAION-CLAP (real VI queries)."""

from __future__ import annotations

import gc
import io
import time
import wave
from pathlib import Path
from typing import Any

import numpy as np

from offline.evaluation.multimodal.audio_prompts import get_esc50_vi_query
from offline.evaluation.multimodal.common import paired_bootstrap_ci, peak_vram_mb, write_v3_report
from offline.evaluation.retrieval_metrics import compute_similarity_matrix, evaluate_rankings
from src.vietmedia.perception import (
    ClapAudioEncoder,
    UnifiedASRAdapter,
    compute_wer_cer,
    extract_audio_wav_16k,
    translate_acoustic_query_vi_to_en,
)


def _write_wav_from_array(path: Path, arr: np.ndarray, sr: int) -> None:
    pcm = np.clip(np.asarray(arr, dtype=np.float32), -1.0, 1.0)
    int16 = (pcm * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(int16.tobytes())


def _run_asr_edge_cases(tmp_dir: Path) -> dict[str, str]:
    silent_wav = tmp_dir / "silent.wav"
    _write_wav_from_array(silent_wav, np.zeros(16000, dtype=np.float32), 16000)
    corrupt_wav = tmp_dir / "corrupt.mp4"
    corrupt_wav.write_bytes(b"not-a-valid-media-stream")
    corrupt_status = extract_audio_wav_16k(corrupt_wav, tmp_dir / "c_out.wav")["status"]
    return {
        "no_audio_stream": UnifiedASRAdapter().transcribe(silent_wav, has_audio_stream=False)["status"],
        "silence": extract_audio_wav_16k(silent_wav, tmp_dir / "s_out.wav")["status"],
        "decode_error": corrupt_status,
        "missing_file": extract_audio_wav_16k(tmp_dir / "missing.mp4", tmp_dir / "m.wav")["status"],
        "audio_not_indexed": "audio_indexing_pipeline_not_enabled",
    }


def _eval_asr_model(
    adapter: UnifiedASRAdapter, samples: list[tuple[Path, str, int]], torch_mod: Any
) -> tuple[dict[str, Any], list[float], int]:
    if torch_mod.cuda.is_available():
        torch_mod.cuda.reset_peak_memory_stats()
    adapter.load()
    wers: list[float] = []
    cers: list[float] = []
    rtfs: list[float] = []
    low_conf = 0
    try:
        for wav_path, ref_txt, dur_ms in samples:
            res = adapter.transcribe(wav_path, has_audio_stream=True, duration_ms=dur_ms)
            if res.get("status") == "low_confidence":
                low_conf += 1
            wer, cer = compute_wer_cer(ref_txt, str(res.get("text") or ""))
            wers.append(wer)
            cers.append(cer)
            rtfs.append(float(res.get("rtf") or 0.0))
    finally:
        vram = peak_vram_mb(torch_mod)
        adapter.unload()
        gc.collect()
        if torch_mod.cuda.is_available():
            torch_mod.cuda.empty_cache()
    summary = {
        "model_id": adapter.model_id,
        "backend": adapter.backend,
        "n_samples": len(samples),
        "mean_wer": round(float(np.mean(wers)), 6),
        "mean_cer": round(float(np.mean(cers)), 6),
        "mean_rtf": round(float(np.mean(rtfs)), 6),
        "low_confidence_count": low_conf,
        "peak_vram": vram,
    }
    return summary, wers, low_conf


def _decode_audio_field(aud: Any) -> tuple[np.ndarray, int]:
    import soundfile as sf

    if isinstance(aud, dict) and aud.get("array") is not None:
        return np.asarray(aud["array"], dtype=np.float32), int(aud["sampling_rate"])
    if isinstance(aud, dict) and aud.get("bytes"):
        data, sr = sf.read(io.BytesIO(aud["bytes"]), dtype="float32")
        arr = data.mean(axis=1) if data.ndim > 1 else data
        return np.asarray(arr, dtype=np.float32), int(sr)
    if isinstance(aud, dict) and aud.get("path") and Path(str(aud["path"])).is_file():
        data, sr = sf.read(str(aud["path"]), dtype="float32")
        arr = data.mean(axis=1) if data.ndim > 1 else data
        return np.asarray(arr, dtype=np.float32), int(sr)
    raise ValueError(f"Unsupported audio column format: {type(aud).__name__}")


def _load_fleurs_samples(tmp_dir: Path, max_samples: int) -> list[tuple[Path, str, int]]:
    from datasets import Audio, load_dataset

    last_err: Exception | None = None
    for kwargs in (
        {"revision": "refs/convert/parquet"},
        {},
    ):
        try:
            ds = load_dataset("google/fleurs", "vi_vn", split="test", **kwargs)
            ds = ds.cast_column("audio", Audio(decode=False))
            samples: list[tuple[Path, str, int]] = []
            for idx in range(min(max_samples, len(ds))):
                row = ds[idx]
                arr, sr = _decode_audio_field(row["audio"])
                wav_p = tmp_dir / f"fleurs_{idx}.wav"
                _write_wav_from_array(wav_p, arr, sr)
                dur_ms = int(round((arr.size / max(1, sr)) * 1000.0))
                samples.append((wav_p, str(row["transcription"]), dur_ms))
            return samples
        except Exception as exc:
            last_err = exc
    raise RuntimeError(f"Failed to load google/fleurs vi_vn test split: {last_err}")


def _try_load_baseline_asr(
    samples: list[tuple[Path, str, int]], torch_mod: Any
) -> tuple[dict[str, Any], list[float], int, str]:
    try:
        res, wers, lc = _eval_asr_model(
            UnifiedASRAdapter("vinai/PhoWhisper-small", backend="transformers", device="cuda"), samples, torch_mod
        )
        return res, wers, lc, "vinai/PhoWhisper-small"
    except Exception as exc:
        if "gated" not in str(exc).lower() and "401" not in str(exc):
            raise
        res, wers, lc = _eval_asr_model(
            UnifiedASRAdapter("openai/whisper-small", backend="transformers", device="cuda"), samples, torch_mod
        )
        res["fallback_note"] = (
            "vinai/PhoWhisper-small gated (401 without HF_TOKEN); evaluated ungated openai/whisper-small"
        )
        return res, wers, lc, "openai/whisper-small (fallback: PhoWhisper-small gated)"


def _benchmark_fleurs_asr(tmp_dir: Path, max_samples: int, torch_mod: Any) -> dict[str, Any]:
    samples = _load_fleurs_samples(tmp_dir, max_samples)
    base_res, base_wers, base_lc, base_label = _try_load_baseline_asr(samples, torch_mod)
    turbo_res, turbo_wers, turbo_lc = _eval_asr_model(
        UnifiedASRAdapter("openai/whisper-large-v3-turbo", backend="transformers", device="cuda"),
        samples,
        torch_mod,
    )
    return {
        "dataset": "google/fleurs (vi_vn, test, CC-BY-4.0)",
        "baseline_model_used": base_label,
        "runtime_note": "faster_whisper (ctranslate2) requires libcublas.so.12 and is incompatible with CUDA 13.0; evaluated native PyTorch transformers FP16",
        "baseline_asr": base_res,
        "primary_whisper_large_v3_turbo": turbo_res,
        "low_confidence_counts": {"baseline": base_lc, "whisper_large_v3_turbo": turbo_lc},
        "paired_ci_wer_turbo_minus_baseline": paired_bootstrap_ci(base_wers, turbo_wers),
    }


def _build_esc50_prompts_and_qrels(
    fold5: list[dict[str, Any]],
) -> tuple[list[str], list[str], list[str], list[str], dict[str, set[str]]]:
    cats = sorted({str(r["category"]) for r in fold5})
    vi_p = [get_esc50_vi_query(c) for c in cats]
    en_p = [f"the sound of {c.replace('_', ' ')}" for c in cats]
    map_p = [translate_acoustic_query_vi_to_en(p) for p in vi_p]
    doc_ids = [f"esc_{i}" for i in range(len(fold5))]
    qrels = {cat: {doc_ids[i] for i, r in enumerate(fold5) if str(r["category"]) == cat} for cat in cats}
    return cats, vi_p, en_p, map_p, qrels


def _encode_esc50_with_clap(
    waveforms: list[np.ndarray], sample_rate: int, en_p: list[str], vi_p: list[str], map_p: list[str], torch_mod: Any
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, float]]:
    if torch_mod.cuda.is_available():
        torch_mod.cuda.reset_peak_memory_stats()
    clap = ClapAudioEncoder(device="cuda")
    clap.load()
    try:
        return (
            clap.encode_audio_waveforms(waveforms, sample_rate=sample_rate),
            clap.encode_texts(en_p),
            clap.encode_texts(vi_p),
            clap.encode_texts(map_p),
            peak_vram_mb(torch_mod),
        )
    finally:
        clap.unload()
        gc.collect()
        if torch_mod.cuda.is_available():
            torch_mod.cuda.empty_cache()


def _resample_waveforms(waveforms: list[np.ndarray], orig_sr: int, target_sr: int = 48000) -> list[np.ndarray]:
    if orig_sr == target_sr:
        return waveforms
    import librosa

    return [np.asarray(librosa.resample(w, orig_sr=orig_sr, target_sr=target_sr), dtype=np.float32) for w in waveforms]


def _benchmark_esc50_clap(max_clips: int, torch_mod: Any) -> dict[str, Any]:
    from datasets import Audio, load_dataset

    ds = load_dataset("ashraq/esc50", split="train").cast_column("audio", Audio(decode=False))
    fold5 = [row for row in ds if int(row["fold"]) == 5][:max_clips]
    cats, vi_p, en_p, map_p, qrels = _build_esc50_prompts_and_qrels(fold5)
    doc_ids = [f"esc_{i}" for i in range(len(fold5))]
    decoded = [_decode_audio_field(r["audio"]) for r in fold5]
    sr = decoded[0][1]
    waveforms = _resample_waveforms([w for w, _sr in decoded], sr, 48000)
    a_vecs, t_en, t_vi, t_map, vram = _encode_esc50_with_clap(waveforms, 48000, en_p, vi_p, map_p, torch_mod)
    en_sum, _ = evaluate_rankings(compute_similarity_matrix(t_en, a_vecs), cats, doc_ids, qrels, ks=(1, 5, 10))
    vi_sum, _ = evaluate_rankings(compute_similarity_matrix(t_vi, a_vecs), cats, doc_ids, qrels, ks=(1, 5, 10))
    map_sum, _ = evaluate_rankings(compute_similarity_matrix(t_map, a_vecs), cats, doc_ids, qrels, ks=(1, 5, 10))
    return {
        "dataset": "ashraq/esc50 (fold 5, CC-BY-NC-4.0)",
        "num_clips": len(fold5),
        "num_categories": len(cats),
        "sample_real_vi_queries": dict(zip(cats[:5], vi_p[:5], strict=True)),
        "text_to_audio_en": en_sum,
        "text_to_audio_real_vi": vi_sum,
        "text_to_audio_mapped_vi_en": map_sum,
        "peak_vram": vram,
    }


def run_v3_audio_benchmark(out_dir: Path, *, max_asr_samples: int = 100, max_clap_clips: int = 200) -> dict[str, Any]:
    """Run GATE V3-4 Vietnamese ASR + ESC-50 CLAP benchmarks with authentic VI queries."""
    import torch

    t0 = time.perf_counter()
    tmp_dir = out_dir / "audio_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    edge_cases = _run_asr_edge_cases(tmp_dir)
    asr_res = _benchmark_fleurs_asr(tmp_dir, max_asr_samples, torch)
    clap_res = _benchmark_esc50_clap(max_clap_clips, torch)
    payload = {
        "gate": "V3-4",
        "edge_cases": edge_cases,
        "asr_benchmark": asr_res,
        "clap_benchmark": clap_res,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    write_v3_report(out_dir, "v3_audio_benchmark.json", payload)
    return payload
