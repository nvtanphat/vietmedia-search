"""Open-loop and closed-loop mixed workload stage executor for stress benchmarks."""

from __future__ import annotations

import concurrent.futures
import threading
import time
from typing import Any

from PIL import Image

from src.vietmedia.grounding import EvidenceItem
from src.vietmedia.serving.runtime import AIRuntime, InferenceQueueFullError, InferenceTimeoutError

from .common import latency_stats
from .profiling import alloc_gpu_mem_mb
from .stress_controls import build_seeded_arrival_trace, compute_overload_metrics


def _dispatch_single_request(
    rt: AIRuntime,
    req_idx: int,
    kind: int,
    offered_at: float,
    deadline_s: float,
    single_imgs: list[tuple[dict[str, Any], list[Image.Image]]],
    multi_imgs: list[tuple[dict[str, Any], list[Image.Image]]],
) -> str:
    if kind == 0:
        rt.encode_query_text(
            f"biểu đồ dân số thống kê {req_idx % 50}",
            use_cache=False,
            timeout_s=deadline_s,
            offered_at=offered_at,
        )
        return "retrieval_text"
    if kind == 1:
        it, imgs = single_imgs[req_idx % len(single_imgs)]
        ev = [EvidenceItem(evidence_id="ev_0", source_image_id=it["image_paths"][0], media_type="image")]
        rt.answer_qa(
            question_vi=it["question"],
            images=imgs,
            evidence=ev,
            qa_mode="QA-S",
            timeout_s=deadline_s,
            offered_at=offered_at,
        )
        return "qa_single"
    it, imgs = multi_imgs[req_idx % len(multi_imgs)]
    ev = [
        EvidenceItem(evidence_id=f"ev_{k}", source_image_id=p, media_type="image")
        for k, p in enumerate(it["image_paths"])
    ]
    rt.answer_qa(
        question_vi=it["question"],
        images=imgs,
        evidence=ev,
        qa_mode="QA-S",
        timeout_s=deadline_s,
        offered_at=offered_at,
    )
    return "qa_multi"


def execute_mixed_stage(
    rt: AIRuntime,
    torch_mod: Any,
    single_imgs: list[tuple[dict[str, Any], list[Image.Image]]],
    multi_imgs: list[tuple[dict[str, Any], list[Image.Image]]],
    *,
    mode: str,
    concurrency: int,
    duration_s: float,
    deadline_s: float,
    sustainable_rps: float,
    seed: int,
    arrival_trace: list[tuple[float, int]] | None = None,
    sample_mem: list[float] | None = None,
    client_backoff_s: float = 0.25,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Execute one bounded open-loop or closed-loop mixed retrieval/QA stage."""
    t_start = time.monotonic()
    t_end = t_start + duration_s
    lock_c = threading.Lock()
    offered = completed = rej_cap = rej_dl = to_q = to_e = fail_oom = fail_other = slo_met = 0
    q_waits: list[float] = []
    execs: list[float] = []
    totals: list[float] = []
    ret_totals: list[float] = []
    qa_totals: list[float] = []
    logs: list[dict[str, Any]] = []
    seq = 0

    def _run_one_req(req_idx: int, kind: int, offered_at: float) -> bool:
        nonlocal completed, rej_cap, rej_dl, to_q, to_e, fail_oom, fail_other, slo_met
        op = "retrieval_text" if kind == 0 else ("qa_single" if kind == 1 else "qa_multi")
        rejected = False
        try:
            op = _dispatch_single_request(rt, req_idx, kind, offered_at, deadline_s, single_imgs, multi_imgs)
            tm = rt.last_call_timing()
            with lock_c:
                completed += 1
                slo_met += int(bool(tm.get("slo_met")))
                q_waits.append(tm["queue_wait_ms"])
                execs.append(tm["exec_ms"])
                totals.append(tm["total_ms"])
                (ret_totals if kind == 0 else qa_totals).append(tm["total_ms"])
                if len(logs) < 200:
                    logs.append({"mode": mode, "c": concurrency, "op": op, "status": "completed", **tm})
        except InferenceQueueFullError as exc:
            rejected = True
            with lock_c:
                if exc.reason == "deadline_admission_rejected":
                    rej_dl += 1
                else:
                    rej_cap += 1
        except InferenceTimeoutError as exc:
            with lock_c:
                if "started=True" in str(exc):
                    to_e += 1
                else:
                    to_q += 1
        except Exception as exc:
            with lock_c:
                if "OutOfMemory" in type(exc).__name__:
                    fail_oom += 1
                else:
                    fail_other += 1
                if len(logs) < 200:
                    logs.append({"mode": mode, "c": concurrency, "op": op, "status": "error", "error": str(exc)[:160]})
        if sample_mem is not None:
            m = alloc_gpu_mem_mb(torch_mod)["cuda:0"]
            with lock_c:
                sample_mem.append(m)
        return rejected

    if mode == "open_loop":
        trace = arrival_trace if arrival_trace is not None else build_seeded_arrival_trace(duration_s, 0.75, seed)
        inflight_futs: list[concurrent.futures.Future[Any]] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=32) as ex:
            for idx, (offset_s, kind) in enumerate(trace):
                target_t = t_start + offset_s
                wait = target_t - time.monotonic()
                if wait > 0:
                    time.sleep(wait)
                with lock_c:
                    offered += 1
                inflight_futs.append(ex.submit(_run_one_req, idx, kind, target_t))
            concurrent.futures.wait(inflight_futs, timeout=deadline_s + 15.0)
    else:

        def _worker(_: int) -> None:
            nonlocal seq, offered
            backoff = client_backoff_s
            while time.monotonic() < t_end:
                t_off = time.monotonic()
                with lock_c:
                    idx = seq
                    seq += 1
                    offered += 1
                was_rej = _run_one_req(idx, idx % 3, t_off)
                if was_rej:
                    time.sleep(backoff)
                    backoff = min(2.0, backoff * 1.5)
                else:
                    backoff = client_backoff_s

        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
            list(ex.map(_worker, range(concurrency)))

    wall_total_s = max(time.monotonic() - t_start, 1e-6)
    ov_metrics = compute_overload_metrics(
        offered=offered,
        completed=completed,
        rejected_capacity=rej_cap,
        rejected_deadline=rej_dl,
        timeout_queue=to_q,
        timeout_exec=to_e,
        failed_oom=fail_oom,
        failed_other=fail_other,
        observation_window_s=duration_s,
        slo_met=slo_met,
        sustainable_budget_requests=int(round(sustainable_rps * duration_s)),
    )
    return {
        "mode": mode,
        "concurrency": concurrency,
        "observation_window_s": round(duration_s, 2),
        "wall_total_s": round(wall_total_s, 2),
        "drain_s": round(max(0.0, wall_total_s - duration_s), 2),
        **ov_metrics,
        "queue_wait": latency_stats(q_waits),
        "exec": latency_stats(execs),
        "total": latency_stats(totals),
        "retrieval_total": latency_stats(ret_totals),
        "qa_total": latency_stats(qa_totals),
    }, logs
