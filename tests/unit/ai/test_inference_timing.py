"""Regression checks for cold-load accounting and bounded score cache reuse."""

import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from apps.api.services.qa import _record_qa_timings
from apps.api.services.qa_pipeline.payloads import QATimings
from src.vietmedia.config import RuntimePolicy
from src.vietmedia.retrieval import Qwen3VLRerankerAdapter, RerankerCandidate
from src.vietmedia.serving.app import create_serving_app
from src.vietmedia.serving.client import RemoteAIRuntime
from src.vietmedia.serving.contracts import ServingSettings
from src.vietmedia.serving.endpoints.timing import collect_timings, record_timing
from src.vietmedia.serving.loader import run_rerank_with_residency
from src.vietmedia.serving.residency import ModelResidencyManager, ModelSlotSpec
from src.vietmedia.serving.runtime import AIRuntime


class InferenceTimingTests(unittest.TestCase):
    def test_queue_load_and_execution_are_disjoint(self):
        runtime = SimpleNamespace(
            last_call_timing=lambda: {"exec_ms": 14000, "model_load_ms": 12000, "queue_wait_ms": 1000}
        )
        timing = QATimings(time.perf_counter() - 15)
        _record_qa_timings(runtime, SimpleNamespace(latency_ms=2000), timing, timing.started_at)
        self.assertEqual(timing.qa_inference_ms, 2000)
        self.assertEqual(timing.model_load_ms, 12000)
        self.assertEqual(timing.queue_wait_ms, 1000)

    def test_internal_http_propagates_timings_and_requires_matching_generation(self):
        import secrets

        def encode(_images):
            record_timing({"exec_ms": 250, "queue_wait_ms": 14, "model_load_ms": 200})
            return np.array([[0.5, 0.75]])

        settings = ServingSettings(ai_service_token=secrets.token_hex(24))
        rt = SimpleNamespace(encode_pil_images=encode)
        with TestClient(create_serving_app(settings, runtime=rt)) as http:
            client = RemoteAIRuntime(settings, http_client=http)
            rt.active_generation = client.active_generation
            images = [Image.new("RGB", (4, 4))]
            with collect_timings() as totals:
                client.encode_pil_images(images)
                client.encode_pil_images(images)
            self.assertEqual(totals["exec_ms"], 500)
            self.assertEqual(totals["queue_wait_ms"], 28)
            self.assertEqual(client.last_call_timing()["model_load_ms"], 200)
            for other in ("stale", None):
                rt.active_generation = other
                with self.assertRaisesRegex(RuntimeError, "ai_service_generation_mismatch"):
                    client.encode_pil_images(images)

    def test_cached_scores_do_not_evict_resident_reader(self):
        import threading

        rt = AIRuntime.__new__(AIRuntime)
        rt.settings = SimpleNamespace(ai_device="cuda")
        rt.runtime_policy = RuntimePolicy.from_file(Path("configs/releases/runtime_policy_unified_candidate.json"))
        rt._residency = ModelResidencyManager(budget_mb=14500)
        rt._init_lock = threading.Lock()
        rt._reranker = None
        rt._tls = threading.local()

        def load(adapter):
            adapter._model = adapter._score_linear = adapter._processor = object()

        def unload(adapter):
            adapter._model = adapter._score_linear = adapter._processor = None

        with (
            patch.object(Qwen3VLRerankerAdapter, "load", load),
            patch.object(Qwen3VLRerankerAdapter, "unload", unload),
            patch.object(Qwen3VLRerankerAdapter, "_score_single_candidate", return_value=0.76) as score,
        ):
            cand = RerankerCandidate("e", "a", ocr_text="cầu")
            first = run_rerank_with_residency(rt, query_vi="cầu", candidates=[cand])
            evict_reader = Mock()
            rt._residency.acquire(ModelSlotSpec("qa_qwen3_vl", "evictable", 13420), evict_reader)
            repeat = run_rerank_with_residency(rt, query_vi="cầu", candidates=[cand])
            self.assertEqual(first[0], repeat[0])
            self.assertEqual(repeat[2]["cache_hits"], 1)
            evict_reader.assert_not_called()
            run_rerank_with_residency(rt, query_vi="cột", candidates=[cand])
            evict_reader.assert_called_once()
            self.assertEqual(score.call_count, 2)
