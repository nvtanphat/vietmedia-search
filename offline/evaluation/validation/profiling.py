"""Single-T4 memory profiling and request-cost profiling (S1)."""

from __future__ import annotations

import concurrent.futures
import gc
import time
from typing import Any

from PIL import Image

from offline.training import collect_per_device_vram
from src.vietmedia.grounding import EvidenceItem
from src.vietmedia.serving.runtime import AIRuntime

from .common import latency_stats


def alloc_gpu_mem_mb(torch_mod: Any) -> dict[str, float]:
    return {
        f"cuda:{i}": round(torch_mod.cuda.memory_allocated(i) / (1024 * 1024), 1)
        for i in range(torch_mod.cuda.device_count())
    }


def total_gpu_mem_mb(torch_mod: Any) -> dict[str, float]:
    return {
        f"cuda:{i}": round(torch_mod.cuda.get_device_properties(i).total_memory / (1024 * 1024), 1)
        for i in range(torch_mod.cuda.device_count())
    }


def _profile_retrieval_costs(
    rt: AIRuntime, single_items: list[tuple[dict[str, Any], list[Image.Image]]], repeats: int
) -> dict[str, Any]:
    rt_txt_ms = []
    for i in range(max(4, repeats * 2)):
        t0 = time.perf_counter()
        rt.encode_query_text(f"truy vấn chi phí kiểm thử số {i} biểu đồ dân số", use_cache=False)
        rt_txt_ms.append((time.perf_counter() - t0) * 1000.0)
    profiles: dict[str, Any] = {"retrieval_text_uncached": latency_stats(rt_txt_ms)}
    if single_items:
        for name, imgs in (
            ("retrieval_image_1", [single_items[0][1][0]]),
            ("retrieval_image_4", [single_items[i % len(single_items)][1][0] for i in range(4)]),
        ):
            lats = []
            for _ in range(repeats):
                t0 = time.perf_counter()
                rt.encode_pil_images(imgs)
                lats.append((time.perf_counter() - t0) * 1000.0)
            profiles[name] = latency_stats(lats)
    return profiles


def _measure_qa_bucket(
    rt: AIRuntime, samples: list[tuple[dict[str, Any], list[Image.Image]]], repeats: int
) -> dict[str, Any] | None:
    if not samples:
        return None
    lats, vis_toks, in_toks, out_toks, pxs = [], [], [], [], []
    for i in range(min(repeats, len(samples))):
        it, imgs = samples[i]
        prompt = f"Trả lời ngắn gọn bằng tiếng Việt dựa trên hình ảnh.\nCâu hỏi: {it['question']}"
        _, lat_ms, tstats = rt.generate_auxiliary_text(
            prompt=prompt, images=imgs, max_new_tokens=rt.lock_spec.qa.max_new_tokens, use_adapter=True
        )
        lats.append(lat_ms)
        vis_toks.append(tstats["visual_tokens"])
        in_toks.append(tstats["input_tokens"])
        out_toks.append(tstats["output_tokens"])
        pxs.append(tstats["total_pixels"])
    m = max(len(lats), 1)
    return {
        "latency": latency_stats(lats),
        "avg_visual_tokens": round(sum(vis_toks) / m, 1),
        "avg_input_tokens": round(sum(in_toks) / m, 1),
        "avg_output_tokens": round(sum(out_toks) / m, 1),
        "avg_total_pixels": int(sum(pxs) / m),
    }


def _profile_token_parity(
    rt: AIRuntime, samples: list[tuple[dict[str, Any], list[Image.Image]]]
) -> list[dict[str, Any]]:
    parity_checks: list[dict[str, Any]] = []
    for it, imgs in samples:
        prompt = f"Trả lời ngắn gọn bằng tiếng Việt dựa trên hình ảnh.\nCâu hỏi: {it['question']}"
        est = rt.qa_adapter().estimate_request_tokens(prompt, imgs)
        _, _lat, actual = rt.generate_auxiliary_text(prompt=prompt, images=imgs, max_new_tokens=16, use_adapter=True)
        parity_checks.append(
            {
                "num_images": len(imgs),
                "exact_flag": bool(est.get("exact")),
                "est_input_tokens": int(est["input_tokens"]),
                "actual_input_tokens": int(actual["input_tokens"]),
                "est_visual_tokens": int(est["visual_tokens"]),
                "actual_visual_tokens": int(actual["visual_tokens"]),
                "delta_input": int(est["input_tokens"]) - int(actual["input_tokens"]),
                "delta_visual": int(est["visual_tokens"]) - int(actual["visual_tokens"]),
            }
        )
    return parity_checks


def run_request_cost_profiling(
    rt: AIRuntime,
    single_items: list[tuple[dict[str, Any], list[Image.Image]]],
    multi_items: list[tuple[dict[str, Any], list[Image.Image]]],
    *,
    repeats: int = 3,
) -> dict[str, Any]:
    """S1: measure real T4 latency & visual/input/output token cost by task kind and image count."""
    profiles = _profile_retrieval_costs(rt, single_items, repeats)
    if (res1 := _measure_qa_bucket(rt, single_items, repeats)) is not None:
        profiles["qa_single_1img"] = res1
    for k in (2, 3, 4):
        if (resk := _measure_qa_bucket(rt, [s for s in multi_items if len(s[1]) == k], repeats)) is not None:
            profiles[f"qa_multi_{k}img"] = resk
    if single_items:
        it, imgs = single_items[0]
        v_lats, v_toks = [], []
        for _ in range(repeats):
            _, lat_ms, tstats = rt.generate_auxiliary_text(
                prompt=f"Chỉ trả lời SUFFICIENT hoặc INSUFFICIENT.\nCâu hỏi: {it['question']}",
                images=imgs,
                max_new_tokens=8,
                use_adapter=False,
            )
            v_lats.append(lat_ms)
            v_toks.append(tstats["visual_tokens"])
        profiles["qa_verify_1img_8tok"] = {
            "latency": latency_stats(v_lats),
            "avg_visual_tokens": round(sum(v_toks) / max(len(v_toks), 1), 1),
        }
    profiles["token_estimate_parity"] = _profile_token_parity(rt, single_items[:2] + multi_items[:2])
    return profiles


def _avg_ms_for(cost_profile: dict[str, Any], key: str, default: float = 0.0, *, nested: bool = True) -> float:
    entry = cost_profile.get(key) or {}
    lat_map = (entry.get("latency") or {}) if nested else entry
    return float(lat_map.get("avg_ms") or default)


def compute_independent_sustainable_rps(cost_profile: dict[str, Any]) -> float:
    """Derive mixed 1:1:1 (ret, qa_single, qa_multi) capacity independently from S1 profiling."""
    ret_ms = _avg_ms_for(cost_profile, "retrieval_text_uncached", 40.0, nested=False)
    s_ms = _avg_ms_for(cost_profile, "qa_single_1img", 3500.0)
    multi_avgs = [
        v for k in ("qa_multi_2img", "qa_multi_3img", "qa_multi_4img") if (v := _avg_ms_for(cost_profile, k)) > 0.0
    ]
    m_ms = sum(multi_avgs) / len(multi_avgs) if multi_avgs else 4800.0
    mean_req_s = ((ret_ms + s_ms + m_ms) / 3.0) / 1000.0
    return round(0.95 / max(mean_req_s, 1e-3), 4)


def _run_concurrency_level(
    rt: AIRuntime, c: int, prof_question: str, prof_img: Image.Image, prof_ev: list[EvidenceItem]
) -> tuple[dict[str, Any], list[float]]:
    n_req = max(4, c * 2) if c <= 2 else c
    q_waits, execs, totals, errs = [], [], [], 0
    t_b0 = time.perf_counter()

    def _call(_: int) -> tuple[dict[str, Any], bool]:
        try:
            rt.answer_qa(question_vi=prof_question, images=[prof_img], evidence=prof_ev, qa_mode="QA-S")
            return rt.last_call_timing(), True
        except Exception:
            return rt.last_call_timing(), False

    with concurrent.futures.ThreadPoolExecutor(max_workers=c) as ex:
        for timing, ok in ex.map(_call, range(n_req)):
            if ok:
                q_waits.append(timing["queue_wait_ms"])
                execs.append(timing["exec_ms"])
                totals.append(timing["total_ms"])
            else:
                errs += 1
    wall_s = max(time.perf_counter() - t_b0, 1e-6)
    summary = {
        "requests": n_req,
        "errors": errs,
        "throughput_rps": round((n_req - errs) / wall_s, 3),
        "queue_wait": latency_stats(q_waits),
        "exec": latency_stats(execs),
        "total": latency_stats(totals),
    }
    return summary, totals


def run_single_gpu_memory_profile(
    rt: AIRuntime, torch_mod: Any, prof_question: str, prof_img: Image.Image, prof_ev: list[EvidenceItem]
) -> dict[str, Any]:
    """Measure concurrency 1/2/4/8 queue_wait vs exec, dual-loaded VRAM, and shutdown freed ratio."""
    prev_q = rt._max_queue
    rt._max_queue = 16
    conc_profile: dict[str, Any] = {}
    qa_c1_lats: list[float] = []
    try:
        for c in (1, 2, 4, 8):
            conc_profile[f"c{c}"], totals = _run_concurrency_level(rt, c, prof_question, prof_img, prof_ev)
            if c == 1:
                qa_c1_lats = totals
    finally:
        rt._max_queue = prev_q
    dual_vram = collect_per_device_vram(torch_mod)
    dual_alloc_0 = alloc_gpu_mem_mb(torch_mod)["cuda:0"]
    total_0 = total_gpu_mem_mb(torch_mod)["cuda:0"]
    peak_res_ratio = dual_vram["cuda:0"]["max_reserved_mb"] / max(total_0, 1.0)
    return {
        "concurrency_profile": conc_profile,
        "qa_c1_p95_ms": latency_stats(qa_c1_lats)["p95_ms"],
        "peak_vram_dual_loaded": dual_vram,
        "gpu_total_mb": total_0,
        "peak_reserved_ratio": round(peak_res_ratio, 4),
        "alloc_dual_mb": dual_alloc_0,
    }


def measure_shutdown_cleanup(rt: AIRuntime, torch_mod: Any, dual_alloc_mb: float) -> dict[str, float]:
    rt.shutdown()
    gc.collect()
    torch_mod.cuda.empty_cache()
    after_alloc_0 = alloc_gpu_mem_mb(torch_mod)["cuda:0"]
    freed_ratio = max(0.0, 1.0 - (after_alloc_0 / max(dual_alloc_mb, 1e-6)))
    return {
        "alloc_dual_mb": round(dual_alloc_mb, 1),
        "alloc_after_shutdown_mb": round(after_alloc_0, 1),
        "shutdown_freed_ratio": round(freed_ratio, 4),
    }
