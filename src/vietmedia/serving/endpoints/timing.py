"""Request-local scheduler measurements across the internal HTTP boundary."""

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

TIMING_HEADER = "X-VMS-Timing"
_totals: ContextVar[dict[str, float] | None] = ContextVar("inference_totals", default=None)


@contextmanager
def collect_timings() -> Iterator[dict[str, float]]:
    totals: dict[str, float] = {}
    token = _totals.set(totals)
    try:
        yield totals
    finally:
        _totals.reset(token)


def record_timing(timing: dict[str, Any]) -> None:
    totals = _totals.get()
    if totals is not None:
        for key in ("queue_wait_ms", "model_load_ms", "exec_ms", "rerank_ms"):
            totals[key] = totals.get(key, 0.0) + float(timing.get(key, 0.0))
