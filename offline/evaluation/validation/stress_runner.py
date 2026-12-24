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
            f"biểu đồ dân số thống kê {req_idx % 50}", use_cache=False, timeout_s=deadline_s, offered_at=offered_at
        )
        return "retrieval_text"
    it, imgs = single_imgs[req_idx % len(single_imgs)] if kind == 1 else multi_imgs[req_idx % len(multi_imgs)]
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
    return "qa_single" if kind == 1 else "qa_multi"


class _StageTracker:
    def __init__(self, mode: str, concurrency: int) -> None:
        self.mode, self.concurrency = mode, concurrency
        self.lock = threading.Lock()
        self.offered = self.completed = self.rej_cap = self.rej_dl = 0
        self.to_q = self.to_e = self.fail_oom = self.fail_other = self.slo_met = 0
        self.q_waits: list[float] = []
        self.execs: list[float] = []
        self.totals: list[float] = []
        self.ret_totals: list[float] = []
        self.qa_totals: list[float] = []
        self.logs: list[dict[str, Any]] = []

    def record_ok(self, op: str, kind: int, tm: dict[str, Any]) -> None:
        with self.lock:
            self.completed += 1
            self.slo_met += int(bool(tm.get("slo_met")))
            self.q_waits.append(tm["queue_wait_ms"])
            self.execs.append(tm["exec_ms"])
            self.totals.append(tm["total_ms"])
            (self.ret_totals if kind == 0 else self.qa_totals).append(tm["total_ms"])
            if len(self.logs) < 200:
                self.logs.append({"mode": self.mode, "c": self.concurrency, "op": op, "status": "completed", **tm})

    def record_err(self, op: str, exc: Exception) -> bool:
        with self.lock:
            if isinstance(exc, InferenceQueueFullError):
                if exc.reason == "deadline_admission_rejected":
                    self.rej_dl += 1
                else:
                    self.rej_cap += 1
                return True
            if isinstance(exc, InferenceTimeoutError):
                if "started=True" in str(exc):
                    self.to_e += 1
                else:
                    self.to_q += 1
                return False
            if "OutOfMemory" in type(exc).__name__:
                self.fail_oom += 1
            else:
                self.fail_other += 1
            if len(self.logs) < 200:
                self.logs.append(
                    {"mode": self.mode, "c": self.concurrency, "op": op, "status": "error", "error": str(exc)[:160]}
                )
            return False


def _run_one_req(
    rt: AIRuntime,
    torch_mod: Any,
    tracker: _StageTracker,
    req_idx: int,
    kind: int,
    offered_at: float,
    deadline_s: float,
    single_imgs: list[tuple[dict[str, Any], list[Image.Image]]],
    multi_imgs: list[tuple[dict[str, Any], list[Image.Image]]],
    sample_mem: list[float] | None,
) -> bool:
    op = "retrieval_text" if kind == 0 else ("qa_single" if kind == 1 else "qa_multi")
    rejected = False
    try:
        op = _dispatch_single_request(rt, req_idx, kind, offered_at, deadline_s, single_imgs, multi_imgs)
        tracker.record_ok(op, kind, rt.last_call_timing())
    except Exception as exc:
        rejected = tracker.record_err(op, exc)
    if sample_mem is not None:
        m = alloc_gpu_mem_mb(torch_mod)["cuda:0"]
        with tracker.lock:
            sample_mem.append(m)
    return rejected


def _run_open_loop(
    rt: AIRuntime,
    torch_mod: Any,
    tracker: _StageTracker,
    trace: list[tuple[float, int]],
    t_start: float,
    deadline_s: float,
    single_imgs: list[tuple[dict[str, Any], list[Image.Image]]],
    multi_imgs: list[tuple[dict[str, Any], list[Image.Image]]],
    sample_mem: list[float] | None,
) -> None:
    futs: list[concurrent.futures.Future[Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=32) as ex:
        for idx, (offset_s, kind) in enumerate(trace):
            target_t = t_start + offset_s
            if (wait := target_t - time.monotonic()) > 0:
                time.sleep(wait)
            with tracker.lock:
                tracker.offered += 1
            futs.append(
                ex.submit(
                    _run_one_req,
                    rt,
                    torch_mod,
                    tracker,
                    idx,
                    kind,
                    target_t,
                    deadline_s,
                    single_imgs,
                    multi_imgs,
                    sample_mem,
                )
            )
        concurrent.futures.wait(futs, timeout=deadline_s + 15.0)


def _run_closed_loop(
    rt: AIRuntime,
    torch_mod: Any,
    tracker: _StageTracker,
    concurrency: int,
    t_end: float,
    deadline_s: float,
    single_imgs: list[tuple[dict[str, Any], list[Image.Image]]],
    multi_imgs: list[tuple[dict[str, Any], list[Image.Image]]],
    sample_mem: list[float] | None,
    client_backoff_s: float,
) -> None:
    seq = 0

    def _worker(_: int) -> None:
        nonlocal seq
        backoff = client_backoff_s
        while time.monotonic() < t_end:
            t_off = time.monotonic()
            with tracker.lock:
                idx = seq
                seq += 1
                tracker.offered += 1
            was_rej = _run_one_req(
                rt, torch_mod, tracker, idx, idx % 3, t_off, deadline_s, single_imgs, multi_imgs, sample_mem
            )
            if was_rej:
                time.sleep(backoff)
                backoff = min(2.0, backoff * 1.5)
            else:
                backoff = client_backoff_s

    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
        list(ex.map(_worker, range(concurrency)))


def _build_stage_summary(
    mode: str, concurrency: int, duration_s: float, wall_total_s: float, sustainable_rps: float, tracker: _StageTracker
) -> dict[str, Any]:
    ov_metrics = compute_overload_metrics(
        offered=tracker.offered,
        completed=tracker.completed,
        rejected_capacity=tracker.rej_cap,
        rejected_deadline=tracker.rej_dl,
        timeout_queue=tracker.to_q,
        timeout_exec=tracker.to_e,
        failed_oom=tracker.fail_oom,
        failed_other=tracker.fail_other,
        observation_window_s=duration_s,
        slo_met=tracker.slo_met,
        sustainable_budget_requests=int(round(sustainable_rps * duration_s)),
    )
    return {
        "mode": mode,
        "concurrency": concurrency,
        "observation_window_s": round(duration_s, 2),
        "wall_total_s": round(wall_total_s, 2),
        "drain_s": round(max(0.0, wall_total_s - duration_s), 2),
        **ov_metrics,
        "queue_wait": latency_stats(tracker.q_waits),
        "exec": latency_stats(tracker.execs),
        "total": latency_stats(tracker.totals),
        "retrieval_total": latency_stats(tracker.ret_totals),
        "qa_total": latency_stats(tracker.qa_totals),
    }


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
    **kw: Any,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Execute one bounded open-loop or closed-loop mixed retrieval/QA stage."""
    t_start, tracker = time.monotonic(), _StageTracker(mode, concurrency)
    arrival_trace = kw.get("arrival_trace")
    sample_mem, client_backoff_s = kw.get("sample_mem"), float(kw.get("client_backoff_s", 0.25))
    if mode == "open_loop":
        trace = arrival_trace if arrival_trace is not None else build_seeded_arrival_trace(duration_s, 0.75, seed)
        _run_open_loop(rt, torch_mod, tracker, trace, t_start, deadline_s, single_imgs, multi_imgs, sample_mem)
    else:
        _run_closed_loop(
            rt,
            torch_mod,
            tracker,
            concurrency,
            t_start + duration_s,
            deadline_s,
            single_imgs,
            multi_imgs,
            sample_mem,
            client_backoff_s,
        )
    wall_total_s = max(time.monotonic() - t_start, 1e-6)
    return _build_stage_summary(mode, concurrency, duration_s, wall_total_s, sustainable_rps, tracker), tracker.logs
