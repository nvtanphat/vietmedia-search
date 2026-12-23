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


def run_request_cost_profiling(
    rt: AIRuntime,
    single_items: list[tuple[dict[str, Any], list[Image.Image]]],
    multi_items: list[tuple[dict[str, Any], list[Image.Image]]],
    *,
    repeats: int = 3,
) -> dict[str, Any]:
    """S1: measure real T4 latency & visual/input/output token cost by task kind and image count."""
    profiles: dict[str, Any] = {}

    # Retrieval text (uncached!)
    rt_txt_ms: list[float] = []
    for i in range(max(4, repeats * 2)):
        t0 = time.perf_counter()
        rt.encode_query_text(f"truy vấn chi phí kiểm thử số {i} biểu đồ dân số", use_cache=False)
        rt_txt_ms.append((time.perf_counter() - t0) * 1000.0)
    profiles["retrieval_text_uncached"] = latency_stats(rt_txt_ms)

    # Retrieval image (1 vs 4 batch)
    if single_items:
        imgs1 = [single_items[0][1][0]]
        ri1_ms: list[float] = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            rt.encode_pil_images(imgs1)
            ri1_ms.append((time.perf_counter() - t0) * 1000.0)
        profiles["retrieval_image_1"] = latency_stats(ri1_ms)

        imgs4 = [single_items[i % len(single_items)][1][0] for i in range(4)]
        ri4_ms: list[float] = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            rt.encode_pil_images(imgs4)
            ri4_ms.append((time.perf_counter() - t0) * 1000.0)
        profiles["retrieval_image_4"] = latency_stats(ri4_ms)

    # QA single (1 image) & QA multi (grouped by image count 2/3/4)
    def _measure_qa_bucket(bucket_name: str, samples: list[tuple[dict[str, Any], list[Image.Image]]]) -> None:
        if not samples:
            return
        lats: list[float] = []
        vis_toks: list[int] = []
        in_toks: list[int] = []
        out_toks: list[int] = []
        pxs: list[int] = []
        for i in range(min(repeats, len(samples))):
            it, imgs = samples[i]
            prompt = f"Trả lời ngắn gọn bằng tiếng Việt dựa trên hình ảnh.\nCâu hỏi: {it['question']}"
            _, lat_ms, tstats = rt.generate_auxiliary_text(
                prompt=prompt,
                images=imgs,
                max_new_tokens=rt.lock_spec.qa.max_new_tokens,
                use_adapter=True,
            )
            lats.append(lat_ms)
            vis_toks.append(tstats["visual_tokens"])
            in_toks.append(tstats["input_tokens"])
            out_toks.append(tstats["output_tokens"])
            pxs.append(tstats["total_pixels"])
        profiles[bucket_name] = {
            "latency": latency_stats(lats),
            "avg_visual_tokens": round(sum(vis_toks) / max(len(vis_toks), 1), 1),
            "avg_input_tokens": round(sum(in_toks) / max(len(in_toks), 1), 1),
            "avg_output_tokens": round(sum(out_toks) / max(len(out_toks), 1), 1),
            "avg_total_pixels": int(sum(pxs) / max(len(pxs), 1)),
        }

    _measure_qa_bucket("qa_single_1img", single_items)
    for k in (2, 3, 4):
        subset = [s for s in multi_items if len(s[1]) == k]
        _measure_qa_bucket(f"qa_multi_{k}img", subset)

    # Verification call cost (base instruct, short output)
    if single_items:
        it, imgs = single_items[0]
        v_lats: list[float] = []
        v_toks: list[int] = []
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

    # Verify exact processor/tokenizer token estimation parity vs actual generate_text stats.
    parity_checks: list[dict[str, Any]] = []
    for sample in single_items[:2] + multi_items[:2]:
        it, imgs = sample
        prompt = f"Trả lời ngắn gọn bằng tiếng Việt dựa trên hình ảnh.\nCâu hỏi: {it['question']}"
        est = rt.qa_adapter().estimate_request_tokens(prompt, imgs)
        _, _lat, actual = rt.generate_auxiliary_text(
            prompt=prompt,
            images=imgs,
            max_new_tokens=16,
            use_adapter=True,
        )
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
    profiles["token_estimate_parity"] = parity_checks

    return profiles


def compute_independent_sustainable_rps(cost_profile: dict[str, Any]) -> float:
    """Derive mixed 1:1:1 (ret, qa_single, qa_multi) capacity independently from S1 profiling."""
    ret_ms = float((cost_profile.get("retrieval_text_uncached") or {}).get("avg_ms") or 40.0)
    s_ms = float(((cost_profile.get("qa_single_1img") or {}).get("latency") or {}).get("avg_ms") or 3500.0)
    multi_avgs = [
        float(((cost_profile.get(k) or {}).get("latency") or {}).get("avg_ms") or 0.0)
        for k in ("qa_multi_2img", "qa_multi_3img", "qa_multi_4img")
    ]
    multi_avgs = [v for v in multi_avgs if v > 0.0]
    m_ms = sum(multi_avgs) / len(multi_avgs) if multi_avgs else 4800.0
    mean_req_s = ((ret_ms + s_ms + m_ms) / 3.0) / 1000.0
    # Conservative 95% of reciprocal mean service time accounts for scheduling overhead.
    return round(0.95 / max(mean_req_s, 1e-3), 4)


def run_single_gpu_memory_profile(
    rt: AIRuntime,
    torch_mod: Any,
    prof_question: str,
    prof_img: Image.Image,
    prof_ev: list[EvidenceItem],
) -> dict[str, Any]:
    """Measure concurrency 1/2/4/8 queue_wait vs exec, dual-loaded VRAM, and shutdown freed ratio."""
    prev_q = rt._max_queue
    rt._max_queue = 16
    conc_profile: dict[str, Any] = {}
    qa_c1_lats: list[float] = []
    try:
        for c in (1, 2, 4, 8):
            n_req = max(4, c * 2) if c <= 2 else c
            q_waits: list[float] = []
            execs: list[float] = []
            totals: list[float] = []
            errs = 0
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
            conc_profile[f"c{c}"] = {
                "requests": n_req,
                "errors": errs,
                "throughput_rps": round((n_req - errs) / wall_s, 3),
                "queue_wait": latency_stats(q_waits),
                "exec": latency_stats(execs),
                "total": latency_stats(totals),
            }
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
