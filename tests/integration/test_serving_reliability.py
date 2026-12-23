"""Regression tests for single-owner serving, backpressure, atomic jobs, outbox, and purge."""

from __future__ import annotations

import contextlib
import threading
import time
import unittest
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import httpx
import numpy as np
from fastapi.testclient import TestClient
from PIL import Image
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from apps.api.config import Settings
from apps.api.db import Artifact, Asset, AssetVersion, Base, EmbeddingRef, Job, OutboxEvent, Segment
from apps.api.services.indexing import preprocess_and_index_asset
from apps.api.services.jobs import (
    JobSupersededError,
    cancel_active_asset_jobs,
    claim_job_atomic,
    complete_job_fenced,
    dispatch_outbox_batch,
    fail_job_fenced,
    purge_asset_data,
    recover_expired_job_leases,
)
from src.vietmedia.grounding import EvidenceItem
from src.vietmedia.qa import QAResponse
from src.vietmedia.serving.app import create_serving_app
from src.vietmedia.serving.client import RemoteAIRuntime
from src.vietmedia.serving.runtime import AIRuntime, InferenceQueueFullError, InferenceTimeoutError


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
    def __init__(self, lock_spec, *, mode: str = "ok", runtime_policy=None) -> None:
        from src.vietmedia.config import compute_active_generation

        self.lock_spec = lock_spec
        self.runtime_policy = runtime_policy
        self.active_generation = compute_active_generation(lock_spec, runtime_policy)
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
        with contextlib.suppress(InferenceTimeoutError):
            rt._run_bounded(fn, timeout_s=0.1)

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
        from src.vietmedia.config import ReleaseLock, load_runtime_policy

        lock = ReleaseLock.from_file(settings.release_lock_path)
        pol = load_runtime_policy(settings, lock, settings.release_lock_path)
        stub = _StubRuntime(lock, runtime_policy=pol)
        srv_app = create_serving_app(settings, runtime=stub)
        client = TestClient(srv_app)

        # Missing or wrong internal token rejected
        self.assertEqual(client.post("/internal/embed/text", json={"texts": ["hi"]}).status_code, 401)
        bad_hdr = {"X-Internal-Token": "wrong"}
        self.assertEqual(client.post("/internal/embed/text", json={"texts": ["hi"]}, headers=bad_hdr).status_code, 401)

        # RemoteAIRuntime talks cleanly through ASGI transport
        transport = httpx.MockTransport(
            lambda req: (
                httpx.Response(
                    status_code=r.status_code,
                    headers=dict(r.headers),
                    content=r.content,
                )
                if (r := client.request(req.method, req.url.path, headers=dict(req.headers), content=req.content))
                is not None
                else httpx.Response(500)
            )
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
        now = datetime.now(UTC)
        with self.Session() as db:
            j = Job(
                workspace_id="w1", asset_id="a1", generation="g1", job_type="ingest", state="QUEUED", stage="QUEUED"
            )
            db.add(j)
            db.commit()
            jid = j.id

        with self.Session() as db1, self.Session() as db2:
            fence1 = claim_job_atomic(db1, jid, lease_seconds=60, now=now)
            self.assertEqual(fence1, 1)
            self.assertIsNone(claim_job_atomic(db2, jid, lease_seconds=60, now=now + timedelta(seconds=10)))
            # After lease expires, recovery requeues it with an outbox event
            res = recover_expired_job_leases(db2, max_attempts=3, now=now + timedelta(seconds=120))
            self.assertEqual(res, {"requeued": 1, "terminated": 0})
            db2.expire_all()
            self.assertEqual(db2.get(Job, jid).state, "FAILED_RETRYABLE")
            self.assertEqual(len(list(db2.scalars(select(OutboxEvent)))), 1)

            # Worker B claims attempt=2; stale Worker A (fence=1) cannot fail or complete attempt=2!
            fence2 = claim_job_atomic(db1, jid, lease_seconds=60, now=now + timedelta(seconds=125))
            self.assertEqual(fence2, 2)
            self.assertFalse(fail_job_fenced(db2, jid, fence_attempt=1, error="stale failure", terminal=True))
            self.assertFalse(complete_job_fenced(db2, jid, fence_attempt=1))
            db2.expire_all()
            self.assertEqual(db2.get(Job, jid).state, "PREPROCESSING")

            # Reclaim attempt=3 and exhaust max_attempts -> FAILED_TERMINAL
            fence3 = claim_job_atomic(db1, jid, lease_seconds=60, now=now + timedelta(seconds=200))
            self.assertEqual(fence3, 3)
            res2 = recover_expired_job_leases(db2, max_attempts=3, now=now + timedelta(seconds=300))
            self.assertEqual(res2, {"requeued": 0, "terminated": 1})
            db2.expire_all()
            self.assertEqual(db2.get(Job, jid).state, "FAILED_TERMINAL")

    def test_midflight_delete_during_indexing_compensates_and_never_resurrects_asset(self) -> None:
        import hashlib
        import io

        from PIL import Image

        buf = io.BytesIO()
        Image.new("RGB", (8, 8), color=(0, 128, 255)).save(buf, format="PNG")
        png_bytes = buf.getvalue()
        png_sha = hashlib.sha256(png_bytes).hexdigest()

        with self.Session() as db:
            a = Asset(workspace_id="w1", kind="image", filename="race.png", status="PREPROCESSING")
            db.add(a)
            db.flush()
            v = AssetVersion(
                asset_id=a.id, sha256=png_sha, blob_key="workspaces/w1/race.png", mime="image/png", bytes=len(png_bytes)
            )
            db.add(v)
            db.flush()
            j = Job(
                workspace_id="w1",
                asset_id=a.id,
                asset_version_id=v.id,
                generation="g_test",
                job_type="ingest",
                state="QUEUED",
                stage="QUEUED",
            )
            db.add(j)
            db.commit()
            aid, vid, jid = a.id, v.id, j.id

        with self.Session() as db:
            fence = claim_job_atomic(db, jid, lease_seconds=60)
            self.assertEqual(fence, 1)

        points: dict[str, dict] = {}
        compensating_deletes: list[str] = []

        class _RacingQdrant:
            VECTOR_NAME = "visual_vi"

            def upsert_segment_vector(self, **kw) -> str:
                points[kw["segment_id"]] = kw
                # Simulate DELETE /v1/assets/{id} committing right during Qdrant upsert!
                with self.outer_session() as del_db:
                    asset = del_db.get(Asset, aid)
                    asset.deleted_at = datetime.now(UTC)
                    asset.status = "DELETING"
                    cancel_active_asset_jobs(del_db, aid, reason="asset_deleted")
                    del_db.commit()
                return "pt-1"

            def delete_asset_points(self, **kw) -> None:
                compensating_deletes.append(kw["asset_id"])
                for sid in [k for k, v in points.items() if v["payload"]["asset_id"] == kw["asset_id"]]:
                    points.pop(sid, None)

        rq = _RacingQdrant()
        rq.outer_session = self.Session

        def _dl(key: str, dest: Path) -> str:
            dest.write_bytes(png_bytes)
            return png_sha

        store = SimpleNamespace(download_to_file=_dl)
        fake_rt = SimpleNamespace(
            settings=None,
            embedding_dim=4,
            lock_spec=SimpleNamespace(
                retrieval=SimpleNamespace(
                    model_id="google/siglip2-so400m-patch14-384",
                    model_revision="e8e487298228002f3d8a82e0cd5c8ea9c567f57f",
                    num_video_frames=4,
                    video_pooling="mean",
                )
            ),
            encode_images=lambda paths: np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32),
        )
        with self.Session() as db:
            asset = db.get(Asset, aid)
            ver = db.get(AssetVersion, vid)
            with self.assertRaises(JobSupersededError):
                preprocess_and_index_asset(
                    db,
                    store,
                    rq,
                    fake_rt,
                    asset=asset,
                    version=ver,
                    generation="g_test",
                    job_id=jid,
                    fence_attempt=fence,
                )

        # Zero orphan vectors AND deleted asset was NOT resurrected back to READY!
        self.assertEqual(points, {})
        self.assertEqual(compensating_deletes, [aid])
        with self.Session() as db:
            self.assertEqual(db.get(Asset, aid).status, "DELETING")
            self.assertEqual(db.get(Job, jid).state, "CANCELLED")

    def test_stale_worker_compensating_delete_never_wipes_newer_fence_or_asset(self) -> None:
        import hashlib
        import io

        from PIL import Image

        buf = io.BytesIO()
        Image.new("RGB", (8, 8), color=(10, 20, 30)).save(buf, format="PNG")
        png_bytes = buf.getvalue()
        png_sha = hashlib.sha256(png_bytes).hexdigest()

        with self.Session() as db:
            a = Asset(workspace_id="w1", kind="image", filename="fence.png", status="PREPROCESSING")
            db.add(a)
            db.flush()
            v = AssetVersion(
                asset_id=a.id,
                sha256=png_sha,
                blob_key="workspaces/w1/fence.png",
                mime="image/png",
                bytes=len(png_bytes),
            )
            db.add(v)
            db.flush()
            j = Job(
                workspace_id="w1",
                asset_id=a.id,
                asset_version_id=v.id,
                generation="g_test",
                job_type="ingest",
                state="QUEUED",
                stage="QUEUED",
            )
            db.add(j)
            db.commit()
            aid, vid, jid = a.id, v.id, j.id

        with self.Session() as db:
            fence1 = claim_job_atomic(db, jid, lease_seconds=60)
            self.assertEqual(fence1, 1)

        points: dict[str, dict] = {}
        deleted_ids: list[str] = []

        class _OwnerTokenQdrant:
            VECTOR_NAME = "visual_vi"

            def upsert_segment_vector(self, **kw) -> str:
                owner = kw["owner_token"]
                pid = f"pt-{owner}"
                points[pid] = {**kw, "payload": {**kw["payload"], "owner_token": owner}}
                # Simulate Worker B stealing expired lease and upserting under attempt=2!
                with self.outer_session() as db_b:
                    db_b.execute(Job.__table__.update().where(Job.id == jid).values(attempt=2, state="PREPROCESSING"))
                    db_b.commit()
                points[f"pt-{jid}:2"] = {
                    **kw,
                    "payload": {**kw["payload"], "owner_token": f"{jid}:2"},
                }
                return pid

            def delete_point_by_id(self, **kw) -> None:
                deleted_ids.append(kw["point_id"])
                points.pop(kw["point_id"], None)

            def delete_asset_points(self, **kw) -> None:
                raise AssertionError("Stale worker must delete only its isolated point_id, never unconditional delete!")

        fq = _OwnerTokenQdrant()
        fq.outer_session = self.Session
        store = SimpleNamespace(download_to_file=lambda key, dest: (dest.write_bytes(png_bytes), png_sha)[1])
        fake_rt = SimpleNamespace(
            settings=None,
            embedding_dim=4,
            lock_spec=SimpleNamespace(
                retrieval=SimpleNamespace(
                    model_id="google/siglip2-so400m-patch14-384",
                    model_revision="e8e487298228002f3d8a82e0cd5c8ea9c567f57f",
                    num_video_frames=4,
                    video_pooling="mean",
                )
            ),
            encode_images=lambda paths: np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32),
        )
        with self.Session() as db, self.assertRaises(JobSupersededError):
            preprocess_and_index_asset(
                db,
                store,
                fq,
                fake_rt,
                asset=db.get(Asset, aid),
                version=db.get(AssetVersion, vid),
                generation="g_test",
                job_id=jid,
                fence_attempt=fence1,
            )

        # Worker A deleted ONLY its own owner_token point; Worker B's point AND DB state survived!
        self.assertEqual(deleted_ids, [f"pt-{jid}:1"])
        self.assertEqual(list(points.keys()), [f"pt-{jid}:2"])
        self.assertEqual(points[f"pt-{jid}:2"]["payload"]["owner_token"], f"{jid}:2")
        with self.Session() as db:
            self.assertEqual(db.get(Asset, aid).status, "PREPROCESSING")
            self.assertEqual(db.get(Job, jid).attempt, 2)
            self.assertEqual(list(db.scalars(select(EmbeddingRef))), [])
            self.assertEqual(list(db.scalars(select(Artifact))), [])

    def test_static_stage_registry_and_compose_single_gpu_owner(self) -> None:
        import json

        import yaml

        stages = json.loads(Path("configs/stages.json").read_text(encoding="utf-8"))["stages"]
        self.assertEqual(stages["retrieval-ft"]["entrypoint"], "offline/kaggle/kernels/training/msvd_siglip2.py")
        self.assertEqual(stages["retrieval-pilot"]["entrypoint"], "offline/kaggle/kernels/smoke/retrieval_ft.py")
        self.assertEqual(stages["qa-qlora"]["entrypoint"], "offline/kaggle/kernels/training/qwen_qlora.py")
        self.assertEqual(
            stages["video-pooling-ablation"]["entrypoint"], "offline/kaggle/kernels/ablation/video_pooling.py"
        )
        self.assertEqual(
            stages["openviic-transfer-eval"]["entrypoint"], "offline/kaggle/kernels/evaluation/retrieval.py"
        )
        self.assertEqual(
            stages["frozen-retrieval-eval"]["entrypoint"], "offline/kaggle/kernels/evaluation/retrieval.py"
        )
        self.assertEqual(stages["qa-eval"]["entrypoint"], "offline/kaggle/kernels/evaluation/qa.py")
        self.assertEqual(stages["frozen-qa-eval"]["entrypoint"], "offline/kaggle/kernels/evaluation/qa.py")
        for key, spec in stages.items():
            ep = Path(spec["entrypoint"])
            self.assertTrue(ep.is_file(), f"Missing entrypoint for stage {key}: {ep}")
            compile(ep.read_bytes(), str(ep), "exec")

        compose = yaml.safe_load(Path("deployment/docker-compose.yml").read_text(encoding="utf-8"))
        svcs = compose["services"]
        self.assertIn("ai-service", svcs)
        self.assertNotIn("worker-gpu", svcs)
        self.assertEqual(
            svcs["api"]["environment"]["VMS_AI_SERVICE_URL"], "${VMS_AI_SERVICE_URL:-http://ai-service:8100}"
        )

        df_w = Path("deployment/Dockerfile.worker").read_text(encoding="utf-8")
        self.assertIn("ubuntu24.04", df_w)
        self.assertIn("src.vietmedia.serving.app:get_serving_app", df_w)
        self.assertNotIn('worker", "-Q", "gpu"', df_w)

        ci = yaml.safe_load(Path(".github/workflows/ci.yml").read_text(encoding="utf-8"))
        self.assertIn("gpu-serving-image", ci["jobs"])
        py_steps = " ".join(str(s.get("run", "")) for s in ci["jobs"]["python-lint-and-test"]["steps"])
        self.assertIn("torch==2.11.0", py_steps)
        self.assertIn("download.pytorch.org/whl/cpu", py_steps)

    def test_qdrant_order1_and_order2_stale_writes_and_search_pointer_filter(self) -> None:
        import hashlib
        import io

        from apps.api.services.search import execute_search
        from apps.api.storage.qdrant import deterministic_point_id

        buf = io.BytesIO()
        Image.new("RGB", (8, 8), color=(30, 60, 90)).save(buf, format="PNG")
        png_bytes = buf.getvalue()
        png_sha = hashlib.sha256(png_bytes).hexdigest()

        class _DisjointQdrant:
            VECTOR_NAME = "visual_vi"

            def __init__(self) -> None:
                self.points: dict[str, dict] = {}
                self.hook = None

            def upsert_segment_vector(self, **kw) -> str:
                pid = deterministic_point_id(
                    kw["segment_id"], kw["generation"], self.VECTOR_NAME, owner_token=kw.get("owner_token")
                )
                self.points[pid] = {
                    "point_id": pid,
                    "vector": np.asarray(kw["vector"], dtype=np.float32).tolist(),
                    "payload": {**kw["payload"], "segment_id": kw["segment_id"], "generation": kw["generation"]},
                }
                if self.hook is not None:
                    h = self.hook
                    self.hook = None
                    h()
                return pid

            def delete_point_by_id(self, **kw) -> None:
                self.points.pop(kw["point_id"], None)

            def delete_asset_points(self, **kw) -> None:
                raise AssertionError("Fenced retry must delete only its isolated point_id")

            def search_vectors(self, **kw) -> list[dict]:
                return [
                    {"point_id": p["point_id"], "score": 0.9, "payload": p["payload"]}
                    for p in self.points.values()
                    if p["payload"].get("workspace_id") == kw["workspace_id"]
                ]

        store = SimpleNamespace(
            download_to_file=lambda key, dest: (dest.write_bytes(png_bytes), png_sha)[1],
            presign_get=lambda key: f"https://minio.local/{key}",
        )
        lock_stub = SimpleNamespace(
            config_hash=lambda: "0" * 64,
            retrieval=SimpleNamespace(
                model_id="google/siglip2-so400m-patch14-384",
                model_revision="e8e487298228002f3d8a82e0cd5c8ea9c567f57f",
                num_video_frames=4,
                video_pooling="mean",
            ),
        )
        rt_a = SimpleNamespace(
            settings=None,
            active_generation="g_test",
            embedding_dim=4,
            lock_spec=lock_stub,
            runtime_policy=None,
            encode_images=lambda paths: np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32),
            encode_query_text=lambda q: (np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32), False),
        )
        rt_b = SimpleNamespace(
            settings=None,
            active_generation="g_test",
            embedding_dim=4,
            lock_spec=lock_stub,
            encode_images=lambda paths: np.array([[0.0, 1.0, 0.0, 0.0]], dtype=np.float32),
        )

        def _seed_asset(fname: str) -> tuple[str, str, str]:
            with self.Session() as db:
                a = Asset(workspace_id="w1", kind="image", filename=fname, status="PREPROCESSING")
                db.add(a)
                db.flush()
                v = AssetVersion(
                    asset_id=a.id,
                    sha256=png_sha,
                    blob_key=f"workspaces/w1/{fname}",
                    mime="image/png",
                    bytes=len(png_bytes),
                )
                db.add(v)
                db.flush()
                j = Job(
                    workspace_id="w1",
                    asset_id=a.id,
                    asset_version_id=v.id,
                    generation="g_test",
                    job_type="ingest",
                    state="QUEUED",
                    stage="QUEUED",
                )
                db.add(j)
                db.commit()
                return a.id, v.id, j.id

        # Order 1: A upserts pt_1 -> B steals lease, upserts pt_2 & commits READY -> A fails fence & deletes ONLY pt_1
        aid1, vid1, jid1 = _seed_asset("order1.png")
        dq1 = _DisjointQdrant()
        with self.Session() as db:
            f1 = claim_job_atomic(db, jid1, lease_seconds=60)

        def _run_b_order1() -> None:
            with self.Session() as db_b:
                db_b.execute(Job.__table__.update().where(Job.id == jid1).values(attempt=2, state="PREPROCESSING"))
                db_b.commit()
                preprocess_and_index_asset(
                    db_b,
                    store,
                    dq1,
                    rt_b,
                    asset=db_b.get(Asset, aid1),
                    version=db_b.get(AssetVersion, vid1),
                    generation="g_test",
                    job_id=jid1,
                    fence_attempt=2,
                )

        dq1.hook = _run_b_order1
        with self.Session() as db_a, self.assertRaises(JobSupersededError):
            preprocess_and_index_asset(
                db_a,
                store,
                dq1,
                rt_a,
                asset=db_a.get(Asset, aid1),
                version=db_a.get(AssetVersion, vid1),
                generation="g_test",
                job_id=jid1,
                fence_attempt=f1,
            )
        with self.Session() as db:
            seg1 = db.scalar(select(Segment).where(Segment.asset_version_id == vid1))
            ref1 = db.scalar(select(EmbeddingRef).where(EmbeddingRef.segment_id == seg1.id))
            pt_a1 = deterministic_point_id(seg1.id, "g_test", "visual_vi", owner_token=f"{jid1}:1")
            pt_b1 = deterministic_point_id(seg1.id, "g_test", "visual_vi", owner_token=f"{jid1}:2")
            self.assertNotIn(pt_a1, dq1.points)
            self.assertIn(pt_b1, dq1.points)
            self.assertEqual(dq1.points[pt_b1]["vector"], [0.0, 1.0, 0.0, 0.0])
            self.assertEqual(ref1.point_id, pt_b1)
            self.assertEqual(db.get(Asset, aid1).status, "READY")

        # Order 2: B upserts pt_2 & commits READY FIRST -> stale A wakes up, upserts pt_1 -> cannot overwrite or delete pt_2
        aid2, vid2, jid2 = _seed_asset("order2.png")
        dq2 = _DisjointQdrant()
        with self.Session() as db:
            f1 = claim_job_atomic(db, jid2, lease_seconds=60)
            db.execute(Job.__table__.update().where(Job.id == jid2).values(attempt=2, state="PREPROCESSING"))
            db.commit()
            preprocess_and_index_asset(
                db,
                store,
                dq2,
                rt_b,
                asset=db.get(Asset, aid2),
                version=db.get(AssetVersion, vid2),
                generation="g_test",
                job_id=jid2,
                fence_attempt=2,
            )
        with self.Session() as db_a, self.assertRaises(JobSupersededError):
            preprocess_and_index_asset(
                db_a,
                store,
                dq2,
                rt_a,
                asset=db_a.get(Asset, aid2),
                version=db_a.get(AssetVersion, vid2),
                generation="g_test",
                job_id=jid2,
                fence_attempt=f1,
            )
        with self.Session() as db:
            seg2 = db.scalar(select(Segment).where(Segment.asset_version_id == vid2))
            ref2 = db.scalar(select(EmbeddingRef).where(EmbeddingRef.segment_id == seg2.id))
            pt_a2 = deterministic_point_id(seg2.id, "g_test", "visual_vi", owner_token=f"{jid2}:1")
            pt_b2 = deterministic_point_id(seg2.id, "g_test", "visual_vi", owner_token=f"{jid2}:2")
            self.assertNotIn(pt_a2, dq2.points)
            self.assertIn(pt_b2, dq2.points)
            self.assertEqual(dq2.points[pt_b2]["vector"], [0.0, 1.0, 0.0, 0.0])
            self.assertEqual(ref2.point_id, pt_b2)
            self.assertEqual(db.get(Asset, aid2).status, "READY")

            # Distinct reindex job with attempt=1 must NOT collide with ingest job attempt=1!
            j_reidx = Job(
                workspace_id="w1",
                asset_id=aid2,
                asset_version_id=vid2,
                generation="g_test",
                job_type="reindex",
                state="QUEUED",
                stage="QUEUED",
            )
            db.add(j_reidx)
            db.commit()
            jid_reidx = j_reidx.id
            f_reidx = claim_job_atomic(db, jid_reidx, lease_seconds=60)
            self.assertEqual(f_reidx, 1)

        def _supersede_reidx() -> None:
            with self.Session() as db_c:
                db_c.execute(Job.__table__.update().where(Job.id == jid_reidx).values(state="CANCELLED"))
                db_c.commit()

        dq2.hook = _supersede_reidx
        with self.Session() as db_r, self.assertRaises(JobSupersededError):
            preprocess_and_index_asset(
                db_r,
                store,
                dq2,
                rt_a,
                asset=db_r.get(Asset, aid2),
                version=db_r.get(AssetVersion, vid2),
                generation="g_test",
                job_id=jid_reidx,
                fence_attempt=f_reidx,
            )
        with self.Session() as db:
            seg2 = db.scalar(select(Segment).where(Segment.asset_version_id == vid2))
            ref2 = db.scalar(select(EmbeddingRef).where(EmbeddingRef.segment_id == seg2.id))
            pt_reidx = deterministic_point_id(seg2.id, "g_test", "visual_vi", owner_token=f"{jid_reidx}:1")
            self.assertNotIn(pt_reidx, dq2.points)
            self.assertIn(pt_b2, dq2.points)
            self.assertEqual(ref2.point_id, pt_b2)
            self.assertEqual(db.get(Asset, aid2).status, "READY")

            # Search pointer filter: even if an un-GC'd stale orphan point exists, dense search ignores it.
            dq2.points.clear()
            dq2.points["orphan_stale"] = {
                "point_id": "orphan_stale",
                "vector": [1.0, 0.0, 0.0, 0.0],
                "payload": {"workspace_id": "w1", "asset_id": aid2, "segment_id": seg2.id, "generation": "g_test"},
            }
            res_orphan = execute_search(db, store, dq2, rt_a, workspace_id="w1", query_vi="missing", mode="dense")
            self.assertEqual(res_orphan["results"], [])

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
            db.add(
                EmbeddingRef(
                    segment_id=s1.id, generation="g_old", vector_name="visual_vi", point_id="p1", embedding_hash="h1"
                )
            )
            db.add(
                EmbeddingRef(
                    segment_id=s2.id, generation="g_new", vector_name="visual_vi", point_id="p2", embedding_hash="h2"
                )
            )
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
