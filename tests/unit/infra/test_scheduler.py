"""Regression tests for DeadlineScheduler exact-once slots, dual-lane EDF, anti-starvation, and cancel."""

from __future__ import annotations

import contextlib
import threading
import time
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from src.vietmedia.config import ReleaseLock
from src.vietmedia.serving.app import create_serving_app
from src.vietmedia.serving.runtime import AIRuntime, ServingSettings
from src.vietmedia.serving.scheduler import (
    DeadlineScheduler,
    InferenceQueueFullError,
    InferenceTimeoutError,
    RequestCostModel,
    RequestCostSpec,
)


class TestDeadlineScheduler(unittest.TestCase):
    def test_pre_exec_timeout_never_leaks_inflight_slot(self) -> None:
        sched = DeadlineScheduler(policy="bounded_fifo", max_concurrency=1, max_queue=4)
        hold_started = threading.Event()
        release = threading.Event()
        try:

            def _blocker(_ev: threading.Event) -> str:
                hold_started.set()
                release.wait(timeout=3.0)
                return "ok"

            t_block = threading.Thread(target=lambda: sched.submit(_blocker, lane="qa", timeout_s=4.0))
            t_block.start()
            self.assertTrue(hold_started.wait(timeout=1.0))

            # Queue 10 requests whose deadlines expire BEFORE worker ever pops them.
            for _ in range(10):
                with self.assertRaises(InferenceTimeoutError):
                    sched.submit(lambda _ev: "never", lane="qa", timeout_s=0.02)

            release.set()
            t_block.join(timeout=2.0)
            stats = sched.queue_stats()
            self.assertEqual(stats["inflight"], 0)
            self.assertEqual(stats["queued"], 0)
            # Confirm scheduler stays healthy and serves subsequent work cleanly.
            val, timing = sched.submit(lambda _ev: "healthy", lane="retrieval", timeout_s=2.0)
            self.assertEqual(val, "healthy")
            self.assertEqual(timing["outcome"], "completed")
        finally:
            release.set()
            sched.shutdown()

    def test_mid_exec_timeout_triggers_cooperative_cancel_and_holds_slot(self) -> None:
        sched = DeadlineScheduler(
            policy="edf_dual_lane", max_concurrency=1, max_queue=2, enable_cooperative_cancel=True
        )
        started = threading.Event()
        cancel_seen = threading.Event()
        release = threading.Event()
        try:

            def _gen(ev: threading.Event) -> str:
                started.set()
                if ev.wait(timeout=2.0):
                    cancel_seen.set()
                release.wait(timeout=2.0)
                return "stopped"

            with self.assertRaises(InferenceTimeoutError):
                sched.submit(_gen, lane="qa", cost_spec=RequestCostSpec(task_kind="generic"), timeout_s=0.1)
            self.assertTrue(started.is_set())
            self.assertTrue(cancel_seen.wait(timeout=1.0), "cancel_event must fire on caller timeout")
            # Slot must STILL be held until worker exits!
            self.assertEqual(sched.queue_stats()["inflight"], 1)
            release.set()
            deadline = time.monotonic() + 2.0
            while sched.queue_stats()["inflight"] > 0 and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertEqual(sched.queue_stats()["inflight"], 0)
        finally:
            release.set()
            sched.shutdown()

    def test_deadline_admission_rejects_impossible_request(self) -> None:
        cm = RequestCostModel(safety_margin=1.0)
        sched = DeadlineScheduler(policy="deadline_admission", max_concurrency=1, max_queue=4, cost_model=cm)
        try:
            with self.assertRaises(InferenceQueueFullError) as ctx:
                sched.submit(
                    lambda _ev: "too_slow",
                    lane="qa",
                    cost_spec=RequestCostSpec(task_kind="qa_multi", num_images=4),
                    timeout_s=0.5,
                )
            self.assertEqual(ctx.exception.reason, "deadline_admission_rejected")
            self.assertEqual(sched.queue_stats()["counters"]["rejected_deadline"], 1)
        finally:
            sched.shutdown()

    def test_dual_lane_edf_and_anti_starvation(self) -> None:
        sched = DeadlineScheduler(
            policy="edf_dual_lane",
            max_concurrency=1,
            max_queue=16,
            anti_starvation_max_retrieval=2,
        )
        hold_started = threading.Event()
        release = threading.Event()
        order: list[str] = []
        order_lock = threading.Lock()
        try:

            def _blocker(_ev: threading.Event) -> str:
                hold_started.set()
                release.wait(timeout=3.0)
                return "blk"

            t_blk = threading.Thread(target=lambda: sched.submit(_blocker, lane="qa", timeout_s=5.0))
            t_blk.start()
            self.assertTrue(hold_started.wait(timeout=1.0))

            def _submit(name: str, lane: str, timeout_s: float) -> threading.Thread:
                def _run() -> None:
                    def _fn(_ev: threading.Event) -> str:
                        with order_lock:
                            order.append(name)
                        return name

                    with contextlib.suppress(Exception):
                        sched.submit(
                            _fn, lane=lane, cost_spec=RequestCostSpec(task_kind="retrieval_text"), timeout_s=timeout_s
                        )

                th = threading.Thread(target=_run)
                th.start()
                return th

            threads = [
                _submit("qa_1", "qa", 12.0),
                _submit("ret_1", "retrieval", 4.0),
                _submit("ret_2", "retrieval", 4.0),
                _submit("ret_3", "retrieval", 4.0),
                _submit("ret_4", "retrieval", 4.0),
            ]
            # Wait until all 5 are queued.
            dl = time.monotonic() + 1.5
            while sched.queue_stats()["queued"] < 5 and time.monotonic() < dl:
                time.sleep(0.01)
            release.set()
            t_blk.join(timeout=2.0)
            for th in threads:
                th.join(timeout=3.0)

            self.assertEqual(len(order), 5)
            # Anti-starvation guarantees qa_1 executes no later than position 2 (after at most 2 retrieval ops).
            self.assertLessEqual(order.index("qa_1"), 2, f"Expected QA before starvation; got order={order}")
        finally:
            release.set()
            sched.shutdown()

    def test_airuntime_missing_evidence_refuses_and_fail_closed_ready(self) -> None:
        rt = AIRuntime(
            ServingSettings(
                release_lock_path=Path("configs/releases/release_lock.json"),
                release_base_dir=Path("."),
                ai_verify_adapter_files=False,
                ai_enable_local_load=True,
                ai_gpu_concurrency=1,
                ai_queue_max_size=2,
            )
        )
        try:
            resp = rt.answer_qa(question_vi="Bao nhiêu?", images=[], evidence=[], qa_mode="QA-C1")
            self.assertEqual(resp.status, "insufficient_evidence")
            self.assertEqual(resp.cited_evidence_ids, [])

            rt.scheduler.set_fail_closed("cuda_unrecoverable")
            ok, info = rt.ready()
            self.assertFalse(ok)
            self.assertEqual(info["status"], "fail_closed")
            with self.assertRaises(InferenceQueueFullError):
                rt.encode_query_text("blocked", use_cache=False)
        finally:
            rt.shutdown()

    def test_serving_app_does_not_fabricate_annotated_relevant_sources(self) -> None:
        settings = ServingSettings(
            release_lock_path=Path("configs/releases/release_lock.json"),
            release_base_dir=Path("."),
            ai_verify_adapter_files=False,
            ai_service_token="tok",
        )
        lock = ReleaseLock.from_file(settings.release_lock_path)
        seen: dict = {}

        class _SpyRuntime:
            lock_spec = lock
            active_generation = "g_test"
            embedding_dim = 4
            release_id = lock.release_id

            def ready(self):
                return True, {"status": "ok"}

            def metadata(self):
                return {"release_id": self.release_id}

            def answer_qa(self, **kwargs):
                seen.update(kwargs)
                from src.vietmedia.qa import QAResponse

                return QAResponse(status="answered", answer_vi="ok", cited_evidence_ids=["ev_0"], latency_ms=1.0)

            def shutdown(self):
                return None

        import base64
        import io

        from PIL import Image

        buf = io.BytesIO()
        Image.new("RGB", (8, 8)).save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        client = TestClient(create_serving_app(settings, runtime=_SpyRuntime()))
        r = client.post(
            "/internal/qa",
            headers={"X-Internal-Token": "tok"},
            json={
                "question_vi": "test?",
                "images_b64": [b64],
                "evidence": [{"evidence_id": "ev_0", "source_image_id": "img1"}],
                "qa_mode": "QA-C1",
            },
        )
        self.assertEqual(r.status_code, 200)
        self.assertIsNone(seen["annotated_relevant_sources"])

    def test_cost_aware_memory_pressure_and_offered_at_lag(self) -> None:
        sched = DeadlineScheduler(
            policy="cost_aware_deadline",
            max_concurrency=1,
            max_queue=4,
            memory_probe=lambda: 0.95,
            max_memory_reserved_ratio=0.90,
        )
        try:
            with self.assertRaises(InferenceQueueFullError) as ctx:
                sched.submit(
                    lambda _ev: "heavy",
                    lane="qa",
                    cost_spec=RequestCostSpec(task_kind="qa_multi", num_images=3, crop_count=1, visual_tokens=1200),
                    timeout_s=30.0,
                )
            self.assertEqual(ctx.exception.reason, "memory_pressure")
            # Retrieval remains unaffected by QA memory-pressure guard.
            val, tm = sched.submit(
                lambda _ev: "ok_ret",
                lane="retrieval",
                cost_spec=RequestCostSpec(task_kind="retrieval_text"),
                timeout_s=10.0,
                offered_at=time.monotonic() - 0.15,
            )
            self.assertEqual(val, "ok_ret")
            self.assertGreaterEqual(tm["queue_wait_ms"], 100.0)
        finally:
            sched.shutdown()
