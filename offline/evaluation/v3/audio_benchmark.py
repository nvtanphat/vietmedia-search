"""GATE V3-4 Kaggle T4 benchmark: Vietnamese ASR (PhoWhisper vs Whisper Turbo) + LAION-CLAP."""

from __future__ import annotations

import gc
import time
import wave
from pathlib import Path
from typing import Any

import numpy as np

from offline.evaluation.retrieval_metrics import compute_similarity_matrix, evaluate_rankings
from offline.evaluation.v3.common import paired_bootstrap_ci, peak_vram_mb, write_v3_report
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
    return {
        "missing_file": extract_audio_wav_16k(tmp_dir / "missing.mp4", tmp_dir / "m.wav")["status"],
        "silence_wav": extract_audio_wav_16k(silent_wav, tmp_dir / "s_out.wav")["status"],
        "no_audio_flag": UnifiedASRAdapter().transcribe(silent_wav, has_audio_stream=False)["status"],
    }


def _eval_asr_model(
    adapter: UnifiedASRAdapter, samples: list[tuple[Path, str, int]], torch_mod: Any
) -> tuple[dict[str, Any], list[float]]:
    if torch_mod.cuda.is_available():
        torch_mod.cuda.reset_peak_memory_stats()
    adapter.load()
    wers: list[float] = []
    cers: list[float] = []
    rtfs: list[float] = []
    try:
        for wav_path, ref_txt, dur_ms in samples:
            res = adapter.transcribe(wav_path, has_audio_stream=True, duration_ms=dur_ms)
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
        "peak_vram": vram,
    }
    return summary, wers


def _benchmark_fleurs_asr(tmp_dir: Path, max_samples: int, torch_mod: Any) -> dict[str, Any]:
    from datasets import load_dataset

    ds = load_dataset("google/fleurs", "vi_vn", split="test")
    samples: list[tuple[Path, str, int]] = []
    for idx in range(min(max_samples, len(ds))):
        row = ds[idx]
        aud = row["audio"]
        wav_p = tmp_dir / f"fleurs_{idx}.wav"
        arr = np.asarray(aud["array"], dtype=np.float32)
        sr = int(aud["sampling_rate"])
        _write_wav_from_array(wav_p, arr, sr)
        dur_ms = int(round((arr.size / max(1, sr)) * 1000.0))
        samples.append((wav_p, str(row["transcription"]), dur_ms))
    base_res, base_wers = _eval_asr_model(
        UnifiedASRAdapter("vinai/PhoWhisper-small", backend="transformers", device="cuda"), samples, torch_mod
    )
    turbo_res, turbo_wers = _eval_asr_model(
        UnifiedASRAdapter("large-v3-turbo", backend="faster_whisper", device="cuda", compute_type="float16"),
        samples,
        torch_mod,
    )
    return {
        "dataset": "google/fleurs (vi_vn, test, CC-BY-4.0)",
        "baseline_phowhisper_small": base_res,
        "primary_whisper_large_v3_turbo": turbo_res,
        "paired_ci_wer_turbo_minus_pho": paired_bootstrap_ci(base_wers, turbo_wers),
    }


def _build_esc50_prompts_and_qrels(
    fold5: list[dict[str, Any]],
) -> tuple[list[str], list[str], list[str], list[str], dict[str, set[str]]]:
    cats = sorted({str(r["category"]) for r in fold5})
    vi_p = [f"tiếng {c.replace('_', ' ')}" for c in cats]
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


def _benchmark_esc50_clap(max_clips: int, torch_mod: Any) -> dict[str, Any]:
    from datasets import load_dataset

    ds = load_dataset("ashraq/esc50", split="train")
    fold5 = [row for row in ds if int(row["fold"]) == 5][:max_clips]
    cats, vi_p, en_p, map_p, qrels = _build_esc50_prompts_and_qrels(fold5)
    doc_ids = [f"esc_{i}" for i in range(len(fold5))]
    waveforms = [np.asarray(r["audio"]["array"], dtype=np.float32) for r in fold5]
    sr = int(fold5[0]["audio"]["sampling_rate"])
    a_vecs, t_en, t_vi, t_map, vram = _encode_esc50_with_clap(waveforms, sr, en_p, vi_p, map_p, torch_mod)
    en_sum, _ = evaluate_rankings(compute_similarity_matrix(t_en, a_vecs), cats, doc_ids, qrels, ks=(1, 5, 10))
    vi_sum, _ = evaluate_rankings(compute_similarity_matrix(t_vi, a_vecs), cats, doc_ids, qrels, ks=(1, 5, 10))
    map_sum, _ = evaluate_rankings(compute_similarity_matrix(t_map, a_vecs), cats, doc_ids, qrels, ks=(1, 5, 10))
    return {
        "dataset": "ashraq/esc50 (fold 5, CC-BY-NC-4.0)",
        "num_clips": len(fold5),
        "num_categories": len(cats),
        "text_to_audio_en": en_sum,
        "text_to_audio_raw_vi": vi_sum,
        "text_to_audio_mapped_vi_en": map_sum,
        "peak_vram": vram,
    }


def run_v3_audio_benchmark(out_dir: Path, *, max_asr_samples: int = 100, max_clap_clips: int = 200) -> dict[str, Any]:
    """Run GATE V3-4 Vietnamese ASR + ESC-50 CLAP benchmarks on Kaggle T4."""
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
