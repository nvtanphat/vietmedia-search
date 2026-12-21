"""Regression tests for single-owner serving, backpressure, atomic jobs, outbox, and purge."""
from __future__ import annotations

import threading
import time
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import httpx
import numpy as np
from fastapi.testclient import TestClient
from PIL import Image
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from backend.config import Settings
from backend.db import Artifact, Asset, AssetVersion, Base, EmbeddingRef, Job, OutboxEvent, Segment
from backend.services.ai_client import RemoteAIRuntime
from backend.services.ai_runtime import AIRuntime, InferenceQueueFullError, InferenceTimeoutError
from backend.serving.app import create_serving_app
from backend.services.jobs import (
    claim_job_atomic,
    dispatch_outbox_batch,
    purge_asset_data,
    recover_expired_job_leases,
)
from src.vietmedia.grounding.validation import EvidenceItem
from src.vietmedia.qa import QAResponse


def _make_locked_settings(**overrides) -> Settings:
    defaults = dict(
        database_url="sqlite://",
        release_lock_path=Path("configs/releases/release_lock.json"),
        release_base_dir=Path("."),
        ai_verify_adapter_files=False,
        ai_enable_local_load=True,
        ai_gpu_concurrency=1,
        ai_queue_max_size=1,
        ai_inference_timeout_s=0.3,
        ai_service_token="internal-test-secret",
    )
    defaults.update(overrides)
    return Settings(**defaults)


class _StubRuntime:
    def __init__(self, lock_spec, *, mode: str = "ok") -> None:
        self.lock_spec = lock_spec
        self.active_generation = f"g_{lock_spec.config_hash()[:16]}"
        self.embedding_dim = 4
        self.release_id = lock_spec.release_id
        self.mode = mode

    def ready(self) -> tuple[bool, dict]:
        return True, {"status": "ok", "release_id": self.release_id}

    def metadata(self) -> dict:
        return {"release_id": self.release_id, "config_hash": self.lock_spec.config_hash()}

    def encode_query_text(self, text: str) -> tuple[np.ndarray, bool]:
        if self.mode == "full":
            raise InferenceQueueFullError("saturated")
        if self.mode == "timeout":
            raise InferenceTimeoutError("expired")
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), False

    def encode_pil_images(self, images: list) -> np.ndarray:
        return np.tile(np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32), (len(images), 1))

    def answer_qa(self, **kwargs) -> QAResponse:
        return QAResponse(status="answered", answer_vi="120 tỷ", cited_evidence_ids=["ev_0"], latency_ms=10.0)

    def shutdown(self) -> None:
        return None


class TestServingBackpressure(unittest.TestCase):
    def test_timeout_does_not_release_slot_early_and_queue_rejects_overflow(self) -> None:
        rt = AIRuntime(_make_locked_settings(ai_gpu_concurrency=1, ai_queue_max_size=1, ai_inference_timeout_s=0.15))
        started = threading.Event()
        release = threading.Event()
        try:
            def _slow_job():
                started.set()
                release.wait(timeout=3.0)
                return "done"

            t1 = threading.Thread(target=lambda: self._capture_timeout(rt, _slow_job))
            t1.start()
            self.assertTrue(started.wait(timeout=1.0))

            # Caller 1 timed out while GPU work is STILL running inside executor.
            t1.join(timeout=1.0)
            stats = rt.queue_stats()
            self.assertEqual(stats["inflight"], 1, "GPU slot must stay occupied until worker actually exits")

            # Caller 2 fills the single queue slot and times out waiting in queue.
            with self.assertRaises(InferenceTimeoutError):
                rt._run_bounded(lambda: "queued", timeout_s=0.05)

            # With inflight=1, launch a waiter thread to hold the queue slot and confirm caller 3 gets immediate 429-class rejection.
            queued_entered = threading.Event()

            def _waiter():
                try:
                    queued_entered.set()
                    rt._run_bounded(lambda: "waiter", timeout_s=2.0)
                except Exception:
                    pass

            tw = threading.Thread(target=_waiter)
            tw.start()
            queued_entered.wait(timeout=1.0)
            deadline = time.monotonic() + 1.0
            while rt.queue_stats()["queued"] < 1 and time.monotonic() < deadline:
                time.sleep(0.01)
            with self.assertRaises(InferenceQueueFullError):
                rt._run_bounded(lambda: "overflow", timeout_s=1.0)

            release.set()
            tw.join(timeout=2.0)
            self.assertEqual(rt.queue_stats()["inflight"], 0)
        finally:
            release.set()
            rt.shutdown()

    @staticmethod
    def _capture_timeout(rt: AIRuntime, fn) -> None:
        try:
            rt._run_bounded(fn, timeout_s=0.1)
        except InferenceTimeoutError:
            pass

    def test_ready_reports_false_when_local_load_disabled_or_shutdown(self) -> None:
        rt_off = AIRuntime(_make_locked_settings(ai_enable_local_load=False))
        ok, info = rt_off.ready()
        self.assertFalse(ok)
        self.assertEqual(info["status"], "local_load_disabled")
        rt_off.shutdown()

        rt_on = AIRuntime(_make_locked_settings(ai_enable_local_load=True))
        ok2, _ = rt_on.ready()
        self.assertTrue(ok2)
        rt_on.shutdown()
        ok3, info3 = rt_on.ready()
        self.assertFalse(ok3)
        self.assertEqual(info3["status"], "shutting_down")

    def test_serving_app_auth_backpressure_and_remote_client_roundtrip(self) -> None:
        settings = _make_locked_settings(ai_service_url="http://ai-service:8100")
        from src.vietmedia.configuration import ReleaseLock

        lock = ReleaseLock.from_file(settings.release_lock_path)
        stub = _StubRuntime(lock)
        srv_app = create_serving_app(settings, runtime=stub)
        client = TestClient(srv_app)

        # Missing or wrong internal token rejected
        self.assertEqual(client.post("/internal/embed/text", json={"texts": ["hi"]}).status_code, 401)
        bad_hdr = {"X-Internal-Token": "wrong"}
        self.assertEqual(client.post("/internal/embed/text", json={"texts": ["hi"]}, headers=bad_hdr).status_code, 401)

        # RemoteAIRuntime talks cleanly through ASGI transport
        transport = httpx.MockTransport(
            lambda req: httpx.Response(
                status_code=r.status_code,
                headers=dict(r.headers),
                content=r.content,
            )
            if (r := client.request(req.method, req.url.path, headers=dict(req.headers), content=req.content)) is not None
            else httpx.Response(500)
        )
        remote = RemoteAIRuntime(
            settings,
            http_client=httpx.Client(
                base_url="http://ai-service:8100",
                headers={"X-Internal-Token": settings.ai_service_token},
                transport=transport,
            ),
        )
        ok, _ = remote.ready()
        self.assertTrue(ok)
        vec, hit = remote.encode_query_text("biểu đồ")
        self.assertFalse(hit)
        self.assertEqual(vec.shape, (4,))
        _, hit2 = remote.encode_query_text("biểu đồ")
        self.assertTrue(hit2)
        embs = remote.encode_pil_images([Image.new("RGB", (8, 8))])
        self.assertEqual(embs.shape, (1, 4))
        qa_res = remote.answer_qa(
            question_vi="Bao nhiêu?",
            images=[Image.new("RGB", (8, 8))],
            evidence=[EvidenceItem(evidence_id="ev_0", source_image_id="a1", media_type="image")],
        )
        self.assertEqual(qa_res.status, "answered")
        self.assertEqual(qa_res.cited_evidence_ids, ["ev_0"])

        # Backpressure 429 & timeout 504 mapping
        stub.mode = "full"
        with self.assertRaises(InferenceQueueFullError):
            remote.encode_query_text("new full")
        stub.mode = "timeout"
        with self.assertRaises(InferenceTimeoutError):
            remote.encode_query_text("new timeout")
        remote.shutdown()


class TestPipelineReliability(unittest.TestCase):
    def setUp(self) -> None:
        self.engine = create_engine(
            "sqlite://",
            connect_args={"check_same_thread": False},
            poolclass=StaticPool,
            future=True,
        )
        Base.metadata.create_all(self.engine)
        self.Session = sessionmaker(bind=self.engine, autoflush=False, autocommit=False, expire_on_commit=False)

    def tearDown(self) -> None:
        self.engine.dispose()

    def test_atomic_job_claim_and_lease_recovery(self) -> None:
        now = datetime.now(timezone.utc)
        with self.Session() as db:
            j = Job(workspace_id="w1", asset_id="a1", generation="g1", job_type="ingest", state="QUEUED", stage="QUEUED")
            db.add(j)
            db.commit()
            jid = j.id

        with self.Session() as db1, self.Session() as db2:
            self.assertTrue(claim_job_atomic(db1, jid, lease_seconds=60, now=now))
            self.assertFalse(claim_job_atomic(db2, jid, lease_seconds=60, now=now + timedelta(seconds=10)))
            # After lease expires, recovery requeues it with an outbox event
            res = recover_expired_job_leases(db2, max_attempts=3, now=now + timedelta(seconds=120))
            self.assertEqual(res, {"requeued": 1, "terminated": 0})
            db2.expire_all()
            self.assertEqual(db2.get(Job, jid).state, "FAILED_RETRYABLE")
            self.assertEqual(len(list(db2.scalars(select(OutboxEvent)))), 1)

            # Reclaim twice more and exhaust max_attempts -> FAILED_TERMINAL
            self.assertTrue(claim_job_atomic(db1, jid, lease_seconds=60, now=now + timedelta(seconds=125)))
            self.assertTrue(claim_job_atomic(db1, jid, lease_seconds=60, now=now + timedelta(seconds=200)))
            res2 = recover_expired_job_leases(db2, max_attempts=3, now=now + timedelta(seconds=300))
            self.assertEqual(res2, {"requeued": 0, "terminated": 1})
            db2.expire_all()
            self.assertEqual(db2.get(Job, jid).state, "FAILED_TERMINAL")

    def test_outbox_dispatch_isolates_failures_and_never_republishes(self) -> None:
        with self.Session() as db:
            db.add(OutboxEvent(event_type="asset.ingest", payload={"job_id": "bad"}))
            db.add(OutboxEvent(event_type="asset.ingest", payload={"job_id": "good"}))
            db.commit()

        seen: list[str] = []

        def _pub(ev_type: str, payload: dict) -> None:
            if payload["job_id"] == "bad":
                raise RuntimeError("broker hiccup")
            seen.append(payload["job_id"])

        with self.Session() as db:
            count = dispatch_outbox_batch(db, publisher=_pub)
            self.assertEqual(count, 1)
            self.assertEqual(seen, ["good"])
            evs = list(db.scalars(select(OutboxEvent).order_by(OutboxEvent.created_at.asc())))
            bad_ev = next(e for e in evs if e.payload["job_id"] == "bad")
            good_ev = next(e for e in evs if e.payload["job_id"] == "good")
            self.assertIsNone(bad_ev.published_at)
            self.assertIsNone(bad_ev.locked_until)
            self.assertEqual(bad_ev.dispatch_attempts, 1)
            self.assertIn("broker hiccup", bad_ev.last_error or "")
            self.assertIsNotNone(good_ev.published_at)

    def test_purge_asset_deletes_all_generations_and_derived_rows(self) -> None:
        with self.Session() as db:
            a = Asset(workspace_id="w1", kind="image", filename="x.png", status="DELETING")
            db.add(a)
            db.flush()
            v = AssetVersion(asset_id=a.id, sha256="a" * 64, blob_key="k", mime="image/png", bytes=10)
            db.add(v)
            db.flush()
            s1 = Segment(asset_version_id=v.id, generation="g_old", kind="image", feature_state="ready")
            s2 = Segment(asset_version_id=v.id, generation="g_new", kind="image", feature_state="ready")
            db.add_all([s1, s2])
            db.flush()
            db.add(EmbeddingRef(segment_id=s1.id, generation="g_old", vector_name="visual_vi", point_id="p1", embedding_hash="h1"))
            db.add(EmbeddingRef(segment_id=s2.id, generation="g_new", vector_name="visual_vi", point_id="p2", embedding_hash="h2"))
            db.add(Artifact(segment_id=s2.id, modality="visual", producer_version="v", source_hash="s"))
            db.commit()
            aid = a.id

        deleted_gens: list[str] = []
        store = SimpleNamespace(delete_prefix=lambda prefix: 2)
        qdrant = SimpleNamespace(delete_asset_points=lambda **kw: deleted_gens.append(kw["generation"]))

        with self.Session() as db:
            summary = purge_asset_data(db, store, qdrant, workspace_id="w1", asset_id=aid, fallback_generation="g_new")
            self.assertEqual(sorted(deleted_gens), ["g_new", "g_old"])
            self.assertEqual(summary["objects_removed"], 2)
            self.assertEqual(summary["segments_removed"], 2)
            self.assertEqual(db.get(Asset, aid).status, "DELETED")
            self.assertEqual(list(db.scalars(select(Segment))), [])
            self.assertEqual(list(db.scalars(select(EmbeddingRef))), [])
            self.assertEqual(list(db.scalars(select(Artifact))), [])


if __name__ == "__main__":
    unittest.main()
