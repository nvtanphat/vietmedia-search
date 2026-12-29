"""GATE V3-1 regression tests: multi-segment identity, batch atomic indexing, winning segments, audio MIME."""

from __future__ import annotations

import hashlib
import io
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from apps.api.config import Settings, get_settings
from apps.api.db import Artifact, Asset, AssetVersion, Base, EmbeddingRef, Job, get_db
from apps.api.main import create_app
from apps.api.services.auth import issue_jwt
from apps.api.services.indexing import index_prepared_segment_batch
from apps.api.services.indexing_store import PreparedArtifactUnit, PreparedSegmentUnit, upsert_segment
from apps.api.services.jobs import JobSupersededError, claim_job_atomic, purge_asset_data
from apps.api.services.qa_evidence import load_evidence_items
from apps.api.services.search import execute_search
from apps.api.storage import QdrantStore
from src.vietmedia.config import FeatureExtractionPolicyConfig, ReleaseLock, RuntimePolicy

REPO_ROOT = Path(__file__).resolve().parents[2]
_TEST_SECRET = "test-v3-jwt-secret-only-for-unittest-01234"


class _BatchFakeQdrant:
    VECTOR_NAME_VISUAL = "visual_vi"
    VECTOR_NAME_AUDIO = "audio_clap"
    VECTOR_NAME = "visual_vi"

    def __init__(self) -> None:
        self.points: dict[str, dict] = {}
        self.deleted_ids: list[str] = []
        self.deleted_assets: list[str] = []
        self.hook = None

    def upsert_segment_vectors(self, *, generation: str, embedding_dim: int, points: list[dict], **kw) -> list[str]:
        del embedding_dim, kw
        pids: list[str] = []
        for idx, pt in enumerate(points):
            pid = f"pt-{pt['segment_id']}-{pt.get('owner_token') or 'base'}-{idx}"
            self.points[pid] = {
                "point_id": pid,
                "vectors": {k: np.asarray(v, dtype=np.float32).tolist() for k, v in pt["vectors"].items()},
                "payload": {**pt["payload"], "segment_id": pt["segment_id"], "generation": generation},
            }
            pids.append(pid)
        if self.hook is not None:
            cb = self.hook
            self.hook = None
            cb()
        return pids

    def delete_points_by_ids(self, *, generation: str, point_ids: list[str]) -> None:
        del generation
        for pid in point_ids:
            self.deleted_ids.append(pid)
            self.points.pop(pid, None)

    def delete_asset_points(self, *, generation: str, workspace_id: str, asset_id: str) -> None:
        del generation, workspace_id
        self.deleted_assets.append(asset_id)
        for pid in [k for k, v in self.points.items() if v["payload"].get("asset_id") == asset_id]:
            self.points.pop(pid, None)

    def search_vectors(self, *, workspace_id: str, target_kind: str | None = None, **kw) -> list[dict]:
        del kw
        out = []
        for pt in self.points.values():
            p = pt["payload"]
            if p.get("workspace_id") != workspace_id:
                continue
            if target_kind and p.get("kind") != target_kind:
                continue
            out.append({"point_id": pt["point_id"], "score": float(p.get("score", 0.5)), "payload": p})
        return sorted(out, key=lambda x: -x["score"])


def _make_runtime_stub(generation: str = "g_v3_test") -> SimpleNamespace:
    lock_spec = SimpleNamespace(
        config_hash=lambda: "0" * 64,
        retrieval=SimpleNamespace(model_id="google/siglip2-so400m-patch14-384", model_revision="e8e48729"),
    )
    return SimpleNamespace(
        settings=None,
        active_generation=generation,
        embedding_dim=4,
        lock_spec=lock_spec,
        runtime_policy=None,
        encode_query_text=lambda q: (np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), False),
    )


def _png_bytes(color: tuple[int, int, int] = (10, 200, 100)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (40, 40), color=color).save(buf, format="PNG")
    return buf.getvalue()


class TestV3Foundation(unittest.TestCase):
    def setUp(self) -> None:
        self.engine = create_engine(
            "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool, future=True
        )
        Base.metadata.create_all(self.engine)
        self.Session = sessionmaker(bind=self.engine, autoflush=False, autocommit=False, expire_on_commit=False)

    def tearDown(self) -> None:
        self.engine.dispose()

    def test_feature_extraction_fingerprint_preserves_v21_generation_when_disabled(self) -> None:
        lock = ReleaseLock.from_file(REPO_ROOT / "configs/releases/release_lock.json")
        rp_v21 = RuntimePolicy.from_file(REPO_ROOT / "configs/releases/runtime_policy.json")
        gen_v21 = rp_v21.compute_active_generation(lock)
        rp_default = RuntimePolicy(
            schema_version=rp_v21.schema_version,
            policy_id=rp_v21.policy_id,
            base_release_id=rp_v21.base_release_id,
            base_retrieval_adapter_sha256=rp_v21.base_retrieval_adapter_sha256,
            base_qa_adapter_sha256=rp_v21.base_qa_adapter_sha256,
            qa_effective=rp_v21.qa_effective,
            ocr=rp_v21.ocr,
            retrieval=rp_v21.retrieval,
            selective=rp_v21.selective,
            scheduler=rp_v21.scheduler,
            feature_extraction=FeatureExtractionPolicyConfig(),
            provenance=rp_v21.provenance,
        )
        self.assertEqual(rp_default.compute_active_generation(lock), gen_v21)
        rp_v3 = RuntimePolicy(
            schema_version=rp_v21.schema_version,
            policy_id=rp_v21.policy_id,
            base_release_id=rp_v21.base_release_id,
            base_retrieval_adapter_sha256=rp_v21.base_retrieval_adapter_sha256,
            base_qa_adapter_sha256=rp_v21.base_qa_adapter_sha256,
            qa_effective=rp_v21.qa_effective,
            ocr=rp_v21.ocr,
            retrieval=rp_v21.retrieval,
            selective=rp_v21.selective,
            scheduler=rp_v21.scheduler,
            feature_extraction=FeatureExtractionPolicyConfig(region_tiling_enabled=True),
            provenance=rp_v21.provenance,
        )
        self.assertNotEqual(rp_v3.compute_active_generation(lock), gen_v21)

    def test_multi_region_segments_do_not_collide_and_ocr_spans_persist(self) -> None:
        with self.Session() as db:
            a = Asset(workspace_id="w1", kind="image", filename="info.png", status="PREPROCESSING")
            db.add(a)
            db.flush()
            v = AssetVersion(asset_id=a.id, sha256="a" * 64, blob_key="w1/info.png", mime="image/png", bytes=100)
            db.add(v)
            db.flush()
            s_root = upsert_segment(
                db, asset_version_id=v.id, generation="g_v3_test", kind="image", unit_key="global", start_ms=None
            )
            s_r0 = upsert_segment(
                db,
                asset_version_id=v.id,
                generation="g_v3_test",
                kind="image_region",
                unit_key="region_0",
                start_ms=None,
                bbox_json=[0.0, 0.0, 0.5, 0.5],
                parent_segment_id=s_root.id,
            )
            s_r1 = upsert_segment(
                db,
                asset_version_id=v.id,
                generation="g_v3_test",
                kind="image_region",
                unit_key="region_1",
                start_ms=None,
                bbox_json=[0.5, 0.5, 1.0, 1.0],
                parent_segment_id=s_root.id,
            )
            db.commit()
            self.assertEqual(len({s_root.id, s_r0.id, s_r1.id}), 3)
            self.assertEqual(s_r0.parent_segment_id, s_root.id)
            self.assertEqual(s_r1.bbox_json, [0.5, 0.5, 1.0, 1.0])

            # Idempotent update of existing region unit_key preserves ID.
            s_r0_again = upsert_segment(
                db,
                asset_version_id=v.id,
                generation="g_v3_test",
                kind="image_region",
                unit_key="region_0",
                start_ms=None,
                bbox_json=[0.1, 0.1, 0.6, 0.6],
                parent_segment_id=s_root.id,
            )
            self.assertEqual(s_r0_again.id, s_r0.id)
            self.assertEqual(s_r0_again.bbox_json, [0.1, 0.1, 0.6, 0.6])

    def test_batch_atomic_commit_and_multi_point_fence_compensation(self) -> None:
        raw_sha = hashlib.sha256(_png_bytes()).hexdigest()
        with self.Session() as db:
            a = Asset(workspace_id="w1", kind="image", filename="multi.png", status="PREPROCESSING")
            db.add(a)
            db.flush()
            v = AssetVersion(asset_id=a.id, sha256=raw_sha, blob_key="w1/multi.png", mime="image/png", bytes=50)
            db.add(v)
            db.flush()
            j = Job(
                workspace_id="w1",
                asset_id=a.id,
                asset_version_id=v.id,
                generation="g_v3_test",
                job_type="ingest",
                state="QUEUED",
                stage="QUEUED",
            )
            db.add(j)
            db.commit()
            aid, vid, jid = a.id, v.id, j.id

        with self.Session() as db:
            fence = claim_job_atomic(db, jid, lease_seconds=60)
        qdrant = _BatchFakeQdrant()
        spans = [{"text": "Giá vàng 90", "confidence": 0.92, "polygon": [[0, 0], [20, 0], [20, 10], [0, 10]]}]
        units = [
            PreparedSegmentUnit(
                unit_key="global",
                kind="image",
                vectors={QdrantStore.VECTOR_NAME_VISUAL: np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)},
                artifacts=[
                    PreparedArtifactUnit(
                        modality="ocr",
                        producer_version="easyocr-vi",
                        source_hash=raw_sha,
                        text_content="Giá vàng 90",
                        spans=spans,
                        confidence=0.92,
                    )
                ],
            ),
            PreparedSegmentUnit(
                unit_key="region_0",
                kind="image_region",
                bbox=[0.0, 0.0, 0.5, 0.5],
                parent_unit_key="global",
                vectors={QdrantStore.VECTOR_NAME_VISUAL: np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)},
            ),
        ]

        # Simulate stale worker losing fence after batch Qdrant upsert -> ALL points compensated.
        def _cancel_job() -> None:
            with self.Session() as db2:
                db2.execute(Job.__table__.update().where(Job.id == jid).values(state="CANCELLED"))
                db2.commit()

        qdrant.hook = _cancel_job
        with self.Session() as db, self.assertRaises(JobSupersededError):
            index_prepared_segment_batch(
                db,
                qdrant,
                _make_runtime_stub(),
                None,
                asset=db.get(Asset, aid),
                version=db.get(AssetVersion, vid),
                units=units,
                generation="g_v3_test",
                indexing_mode="image_regions",
                job_id=jid,
                fence_attempt=fence,
            )
        self.assertEqual(len(qdrant.deleted_ids), 2)
        self.assertEqual(qdrant.points, {})
        with self.Session() as db:
            self.assertEqual(db.get(Asset, aid).status, "PREPROCESSING")

        # Now commit with valid fence -> READY once, spans_json persisted, purge removes all.
        with self.Session() as db:
            db.execute(Job.__table__.update().where(Job.id == jid).values(state="PREPROCESSING", attempt=2))
            db.commit()
            res = index_prepared_segment_batch(
                db,
                qdrant,
                _make_runtime_stub(),
                None,
                asset=db.get(Asset, aid),
                version=db.get(AssetVersion, vid),
                units=units,
                generation="g_v3_test",
                indexing_mode="image_regions",
                job_id=jid,
                fence_attempt=2,
            )
            self.assertEqual(len(res["segment_ids"]), 2)
            self.assertEqual(len(res["point_ids"]), 2)
            ocr_art = db.scalar(select(Artifact).where(Artifact.modality == "ocr"))
            self.assertIsNotNone(ocr_art)
            self.assertEqual(ocr_art.spans_json, spans)
            self.assertEqual(db.get(Asset, aid).status, "READY")
            store = SimpleNamespace(delete_prefix=lambda p: 2)
            purge = purge_asset_data(
                db, store, qdrant, workspace_id="w1", asset_id=aid, fallback_generation="g_v3_test"
            )
            self.assertEqual(purge["segments_removed"], 2)
            self.assertEqual(qdrant.points, {})

    def test_search_preserves_winning_dense_and_lexical_segment_and_qa_loads_exact_segment(self) -> None:
        raw_png = _png_bytes()
        with self.Session() as db:
            a = Asset(
                workspace_id="w1", kind="image", filename="deck.png", status="READY", active_generation="g_v3_test"
            )
            db.add(a)
            db.flush()
            v = AssetVersion(asset_id=a.id, sha256="b" * 64, blob_key="w1/deck.png", mime="image/png", bytes=100)
            db.add(v)
            db.flush()
            s_low = upsert_segment(
                db,
                asset_version_id=v.id,
                generation="g_v3_test",
                kind="image_region",
                unit_key="r_low",
                bbox_json=[0.0, 0.0, 0.5, 0.5],
            )
            s_win = upsert_segment(
                db,
                asset_version_id=v.id,
                generation="g_v3_test",
                kind="image_region",
                unit_key="r_win",
                bbox_json=[0.5, 0.5, 1.0, 1.0],
            )
            db.add(
                EmbeddingRef(
                    segment_id=s_win.id,
                    generation="g_v3_test",
                    vector_name="visual_vi",
                    point_id="p_win",
                    embedding_hash="1" * 64,
                )
            )
            db.add(
                EmbeddingRef(
                    segment_id=s_low.id,
                    generation="g_v3_test",
                    vector_name="visual_vi",
                    point_id="p_low",
                    embedding_hash="2" * 64,
                )
            )
            db.add(
                Artifact(
                    segment_id=s_win.id,
                    modality="asr",
                    text_content="tăng trưởng quý tư đạt hai mươi phần trăm",
                    producer_version="whisper",
                    source_hash="b" * 64,
                )
            )
            db.commit()
            aid, vid, s_win_id, s_low_id = a.id, v.id, s_win.id, s_low.id

        qdrant = _BatchFakeQdrant()
        common = {
            "workspace_id": "w1",
            "asset_id": aid,
            "asset_version_id": vid,
            "generation": "g_v3_test",
            "kind": "image",
            "segment_kind": "image_region",
        }
        qdrant.points["p_win"] = {
            "point_id": "p_win",
            "payload": {**common, "segment_id": s_win_id, "score": 0.95},
        }
        qdrant.points["p_low"] = {
            "point_id": "p_low",
            "payload": {**common, "segment_id": s_low_id, "score": 0.30},
        }
        store = SimpleNamespace(
            presign_get=lambda k: f"https://minio/{k}",
            download_to_file=lambda k, dest: (dest.write_bytes(raw_png), "b" * 64)[1],
        )
        rt = _make_runtime_stub()
        with self.Session() as db:
            # Dense search must keep s_win (0.95), NOT let s_low (0.30) overwrite it!
            dense_res = execute_search(db, store, qdrant, rt, workspace_id="w1", query_vi="biểu đồ", mode="dense")
            self.assertEqual(dense_res["results"][0]["segment_id"], s_win_id)
            self.assertEqual(dense_res["results"][0]["unit_key"], "r_win")
            self.assertEqual(dense_res["results"][0]["bbox"], [0.5, 0.5, 1.0, 1.0])

            # Lexical search finds ASR artifact on s_win and preserves exact segment + modality.
            bm25_res = execute_search(
                db, store, qdrant, rt, workspace_id="w1", query_vi="hai mươi phần trăm", mode="bm25"
            )
            self.assertEqual(bm25_res["results"][0]["segment_id"], s_win_id)
            self.assertEqual(bm25_res["results"][0]["matched_modality"], "asr")
            self.assertIn("asr", bm25_res["lexical_sources"])

            # QA evidence loader uses winning hit metadata and crops region + attaches ASR text.
            import tempfile

            with tempfile.TemporaryDirectory() as td:
                imgs, evs, meta = load_evidence_items(
                    db,
                    store,
                    [db.get(Asset, aid)],
                    "g_v3_test",
                    Path(td),
                    hit_meta_by_asset={aid: bm25_res["results"][0]},
                )
            self.assertEqual(len(imgs), 1)
            self.assertEqual(imgs[0].size, (20, 20))
            self.assertEqual(evs[0].media_type, "image_region")
            self.assertEqual(evs[0].segment_id, s_win_id)
            self.assertEqual(evs[0].asr_text, "tăng trưởng quý tư đạt hai mươi phần trăm")
            self.assertEqual(meta["ev_0"]["bbox"], [0.5, 0.5, 1.0, 1.0])

    def test_audio_upload_mime_and_list_filter_accepted(self) -> None:
        settings = Settings(
            database_url="sqlite://",
            auth_jwt_secret=_TEST_SECRET,
            ai_enable_local_load=False,
            ai_verify_adapter_files=False,
        )
        store = SimpleNamespace(
            presign_put=lambda k, ct, ttl_s=None, content_length=None: f"https://minio/put/{k}",
            presign_get=lambda k, ttl_s=None: f"https://minio/get/{k}",
            healthcheck=lambda: True,
        )
        qdrant = _BatchFakeQdrant()
        rt = _make_runtime_stub()
        app = create_app(settings, db_engine=self.engine, store=store, qdrant=qdrant, runtime=rt)

        def _override_db():
            s = self.Session()
            try:
                yield s
            finally:
                s.close()

        app.dependency_overrides[get_db] = _override_db
        app.dependency_overrides[get_settings] = lambda: settings
        client = TestClient(app)
        hdr = {"Authorization": f"Bearer {issue_jwt('alice', _TEST_SECRET)}"}
        ws = client.post("/v1/workspaces", json={"name": "AudioWS"}, headers=hdr).json()["id"]
        for mime, idx in [("audio/wav", 1), ("audio/mpeg", 2), ("audio/flac", 3)]:
            r = client.post(
                "/v1/assets/uploads",
                json={
                    "workspace_id": ws,
                    "filename": f"clip_{idx}.bin",
                    "mime": mime,
                    "size_bytes": 1024,
                    "sha256": f"{idx}" * 64,
                    "idempotency_key": f"audio-idem-{idx}",
                },
                headers=hdr,
            )
            self.assertEqual(r.status_code, 201, r.text)
        listed = client.get(f"/v1/assets?workspace_id={ws}&kind=audio", headers=hdr)
        self.assertEqual(listed.status_code, 200, listed.text)
        self.assertEqual(listed.json()["count"], 3)


if __name__ == "__main__":
    unittest.main()
