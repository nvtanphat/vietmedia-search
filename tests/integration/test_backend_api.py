"""FastAPI integration tests using SQLite in-memory and explicit test-only storage/AI stubs."""

from __future__ import annotations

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
from apps.api.db import Asset, AssetVersion, Base, EmbeddingRef, OutboxEvent, Segment, get_db
from apps.api.main import create_app
from apps.api.services.auth import issue_jwt
from src.vietmedia.qa import QAResponse

_TEST_SECRET = "test-jwt-secret-only-for-unittest-012345"


class _FakeStore:
    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}

    def presign_put(
        self, key: str, content_type: str, ttl_s: int | None = None, *, content_length: int | None = None
    ) -> str:
        return f"https://minio.local/put/{key}"

    def presign_get(self, key: str, ttl_s: int | None = None) -> str:
        return f"https://minio.local/get/{key}"

    def head_object(self, key: str) -> dict:
        if key not in self.objects:
            raise FileNotFoundError(key)
        return {"ContentLength": len(self.objects[key])}

    def download_to_file(self, key: str, dest: Path) -> str:
        import hashlib

        data = self.objects[key]
        dest.write_bytes(data)
        return hashlib.sha256(data).hexdigest()

    def healthcheck(self) -> bool:
        return True


class _FakeQdrant:
    def __init__(self, hits: list[dict] | None = None, *, fail: bool = False) -> None:
        self.hits = hits or []
        self.fail = fail

    def search_vectors(self, **kwargs) -> list[dict]:
        if self.fail:
            raise ConnectionError("qdrant down")
        ws = kwargs["workspace_id"]
        return [h for h in self.hits if h["payload"].get("workspace_id") == ws]

    def healthcheck(self) -> bool:
        return not self.fail


class _FakeRuntime:
    def __init__(self) -> None:
        self.active_generation = "g_test000000000000"
        self.embedding_dim = 4
        self.release_id = "vms-test-release"
        self.runtime_policy = None
        self.lock_spec = SimpleNamespace(
            config_hash=lambda: "0" * 64,
            qa=SimpleNamespace(
                model_id="Qwen/Qwen3-VL-8B-Instruct",
                model_revision="0c351dd01ed87e9c1b53cbc748cba10e6187ff3b",
                adapter=SimpleNamespace(sha256="a" * 64),
            ),
        )
        self.effective_qa_config = self.lock_spec.qa
        self.qa_response = QAResponse(
            status="answered",
            answer_vi="Doanh thu năm 2024 là 120 tỷ đồng.",
            cited_evidence_ids=["ev_0"],
            latency_ms=123.4,
        )

    def encode_query_text(self, query_vi: str) -> tuple[np.ndarray, bool]:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), False

    def answer_qa(self, **kwargs) -> QAResponse:
        return self.qa_response

    def shutdown(self) -> None:
        return None


def _tiny_png_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (16, 16), color=(10, 120, 200)).save(buf, format="PNG")
    return buf.getvalue()


class TestBackendAPI(unittest.TestCase):
    def setUp(self) -> None:
        self.engine = create_engine(
            "sqlite://",
            connect_args={"check_same_thread": False},
            poolclass=StaticPool,
            future=True,
        )
        Base.metadata.create_all(self.engine)
        self.Session = sessionmaker(bind=self.engine, autoflush=False, autocommit=False, expire_on_commit=False)
        self.settings = Settings(
            database_url="sqlite://",
            auth_jwt_secret=_TEST_SECRET,
            ai_enable_local_load=False,
            ai_verify_adapter_files=False,
            max_upload_bytes=1024 * 1024,
        )
        self.store = _FakeStore()
        self.qdrant = _FakeQdrant()
        self.runtime = _FakeRuntime()
        self.app = create_app(
            self.settings,
            db_engine=self.engine,
            store=self.store,
            qdrant=self.qdrant,
            runtime=self.runtime,
        )

        def _override_db():
            s = self.Session()
            try:
                yield s
            finally:
                s.close()

        self.app.dependency_overrides[get_db] = _override_db
        self.app.dependency_overrides[get_settings] = lambda: self.settings
        self.client = TestClient(self.app)
        self.alice = {"Authorization": f"Bearer {issue_jwt('alice', _TEST_SECRET)}"}
        self.bob = {"Authorization": f"Bearer {issue_jwt('bob', _TEST_SECRET)}"}

    def tearDown(self) -> None:
        self.engine.dispose()

    def _create_workspace(self, headers: dict[str, str], name: str = "Studio") -> str:
        r = self.client.post("/v1/workspaces", json={"name": name}, headers=headers)
        self.assertEqual(r.status_code, 201, r.text)
        return r.json()["id"]

    def test_health_and_metrics(self) -> None:
        self.assertEqual(self.client.get("/health/live").json(), {"status": "ok"})
        ready = self.client.get("/health/ready")
        self.assertEqual(ready.status_code, 200)
        self.assertEqual(ready.json()["status"], "ready")
        metrics = self.client.get("/metrics")
        self.assertEqual(metrics.status_code, 200)
        self.assertIn("vms_requests_total", metrics.text)

    def test_auth_required_and_cross_tenant_isolation(self) -> None:
        self.assertEqual(self.client.get("/v1/workspaces").status_code, 401)
        ws_alice = self._create_workspace(self.alice, "Alice")
        r_bob = self.client.get(f"/v1/assets?workspace_id={ws_alice}", headers=self.bob)
        self.assertEqual(r_bob.status_code, 404)
        self.assertEqual(self.client.get("/v1/workspaces", headers=self.bob).json(), [])

    def test_idempotent_upload_finalize_reindex_delete(self) -> None:
        ws = self._create_workspace(self.alice)
        payload = {
            "workspace_id": ws,
            "filename": "chart.png",
            "mime": "image/png",
            "size_bytes": 100,
            "sha256": "c" * 64,
            "idempotency_key": "idem-upload-001",
        }
        r1 = self.client.post("/v1/assets/uploads", json=payload, headers=self.alice)
        self.assertEqual(r1.status_code, 201, r1.text)
        self.assertFalse(r1.json()["idempotent_replay"])
        r2 = self.client.post("/v1/assets/uploads", json=payload, headers=self.alice)
        self.assertEqual(r2.status_code, 201)
        self.assertTrue(r2.json()["idempotent_replay"])
        self.assertEqual(r1.json()["asset_id"], r2.json()["asset_id"])

        bad_mime = {**payload, "mime": "application/x-msdownload", "idempotency_key": "idem-bad-mime"}
        self.assertEqual(self.client.post("/v1/assets/uploads", json=bad_mime, headers=self.alice).status_code, 415)

        asset_id = r1.json()["asset_id"]
        blob_key = r1.json()["blob_key"]
        # Missing blob fails finalize with 409
        self.assertEqual(
            self.client.post(f"/v1/assets/{asset_id}/complete?workspace_id={ws}", headers=self.alice).status_code, 409
        )
        # Wrong size fails finalize with 409
        self.store.objects[blob_key] = b"x" * 50
        self.assertEqual(
            self.client.post(f"/v1/assets/{asset_id}/complete?workspace_id={ws}", headers=self.alice).status_code, 409
        )
        # Matching size queues ingest job + outbox event
        self.store.objects[blob_key] = b"x" * 100
        fin = self.client.post(f"/v1/assets/{asset_id}/complete?workspace_id={ws}", headers=self.alice)
        self.assertEqual(fin.status_code, 202, fin.text)
        job_id = fin.json()["id"]
        self.assertEqual(fin.json()["state"], "QUEUED")
        # Retrying a queued job returns 409
        self.assertEqual(
            self.client.post(f"/v1/jobs/{job_id}/retry?workspace_id={ws}", headers=self.alice).status_code, 409
        )
        # Reindex queues a second job
        reidx = self.client.post(f"/v1/assets/{asset_id}/reindex?workspace_id={ws}", headers=self.alice)
        self.assertEqual(reidx.status_code, 202)
        # Delete tombstones asset and hides it immediately
        dele = self.client.delete(f"/v1/assets/{asset_id}?workspace_id={ws}", headers=self.alice)
        self.assertEqual(dele.status_code, 202)
        self.assertEqual(
            self.client.get(f"/v1/assets/{asset_id}?workspace_id={ws}", headers=self.alice).status_code, 404
        )
        self.assertEqual(self.client.get(f"/v1/assets?workspace_id={ws}", headers=self.alice).json()["count"], 0)
        with self.Session() as db:
            events = list(db.scalars(select(OutboxEvent)))
            self.assertEqual([e.event_type for e in events], ["asset.ingest", "asset.reindex", "asset.delete"])

    def test_auth_register_login_me_flow(self) -> None:
        reg = self.client.post(
            "/v1/auth/register",
            json={"email": "alice@example.com", "password": "Password123!", "display_name": "Alice"},
        )
        self.assertEqual(reg.status_code, 201, reg.text)
        token = reg.json()["access_token"]
        self.assertEqual(len(reg.json()["workspaces"]), 1)

        dup = self.client.post(
            "/v1/auth/register",
            json={"email": "alice@example.com", "password": "Password123!", "display_name": "Alice"},
        )
        self.assertEqual(dup.status_code, 409)

        bad_login = self.client.post("/v1/auth/login", json={"email": "alice@example.com", "password": "wrong"})
        self.assertEqual(bad_login.status_code, 401)

        ok_login = self.client.post("/v1/auth/login", json={"email": "alice@example.com", "password": "Password123!"})
        self.assertEqual(ok_login.status_code, 200)

        me = self.client.get("/v1/auth/me", headers={"Authorization": f"Bearer {token}"})
        self.assertEqual(me.status_code, 200)
        self.assertEqual(me.json()["user"]["email"], "alice@example.com")

    def test_health_ready_returns_503_when_runtime_not_ready(self) -> None:
        self.runtime.ready = lambda: (False, {"status": "queue_saturated"})
        ready = self.client.get("/health/ready")
        self.assertEqual(ready.status_code, 503)
        self.assertEqual(ready.json()["checks"]["ai_runtime"], "queue_saturated")

    def test_search_rechecks_pg_acl_and_keeps_contiguous_ranks(self) -> None:
        ws = self._create_workspace(self.alice)
        with self.Session() as db:
            a1 = Asset(
                workspace_id=ws,
                kind="image",
                filename="bao_cao.png",
                status="READY",
                active_generation=self.runtime.active_generation,
            )
            db.add(a1)
            db.flush()
            v1 = AssetVersion(
                asset_id=a1.id,
                sha256="d" * 64,
                blob_key=f"workspaces/{ws}/{a1.id}/d/raw/d.png",
                mime="image/png",
                bytes=123,
            )
            db.add(v1)
            db.flush()
            s1 = Segment(
                asset_version_id=v1.id, generation=self.runtime.active_generation, kind="image", feature_state="indexed"
            )
            db.add(s1)
            db.flush()
            db.add(
                EmbeddingRef(
                    segment_id=s1.id,
                    generation=self.runtime.active_generation,
                    vector_name="visual_vi",
                    point_id="live",
                    embedding_hash="0" * 64,
                )
            )
            db.commit()
            a1_id, s1_id, v1_id, blob_key = a1.id, s1.id, v1.id, v1.blob_key

        # First hit is a stale/deleted asset ID; second hit is valid. Rank must be 1, not 2.
        self.qdrant.hits = [
            {
                "point_id": "stale",
                "score": 0.99,
                "payload": {"workspace_id": ws, "asset_id": "deleted-asset", "segment_id": "seg-del"},
            },
            {
                "point_id": "live",
                "score": 0.85,
                "payload": {
                    "workspace_id": ws,
                    "asset_id": a1_id,
                    "asset_version_id": v1_id,
                    "segment_id": s1_id,
                    "generation": self.runtime.active_generation,
                    "kind": "image",
                    "segment_kind": "image",
                },
            },
        ]
        res = self.client.post(
            "/v1/search",
            json={"workspace_id": ws, "query": "báo cáo", "mode": "hybrid", "top_k": 5},
            headers=self.alice,
        )
        self.assertEqual(res.status_code, 200, res.text)
        items = res.json()["results"]
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0]["asset_id"], a1_id)
        self.assertEqual(items[0]["rank"], 1)
        self.assertEqual(res.json()["lexical_sources"], ["filename"])
        self.assertIsNone(res.json()["degraded_reason"])

        # Qdrant outage degrades cleanly and reports reason
        self.qdrant.fail = True
        deg = self.client.post(
            "/v1/search",
            json={"workspace_id": ws, "query": "báo cáo", "mode": "hybrid", "top_k": 5},
            headers=self.alice,
        )
        self.assertEqual(deg.status_code, 200)
        self.assertTrue(deg.json()["degraded"])
        self.assertEqual(deg.json()["degraded_reason"], "qdrant_unavailable")
        self.qdrant.fail = False

        # QA insufficient evidence when Bob asks in an empty workspace
        ws_bob = self._create_workspace(self.bob, "Bob")
        qa_empty = self.client.post("/v1/qa", json={"workspace_id": ws_bob, "question": "Doanh thu?"}, headers=self.bob)
        self.assertEqual(qa_empty.status_code, 200)
        self.assertEqual(qa_empty.json()["status"], "insufficient_evidence")
        self.assertEqual(qa_empty.json()["citations"], [])

        # Bob cannot pass Alice's asset_id into QA
        qa_cross = self.client.post(
            "/v1/qa", json={"workspace_id": ws_bob, "question": "Doanh thu?", "asset_ids": [a1_id]}, headers=self.bob
        )
        self.assertEqual(qa_cross.status_code, 404)

        # Alice gets grounded answer with only the cited evidence item
        import hashlib

        png_bytes = _tiny_png_bytes()
        self.store.objects[blob_key] = png_bytes
        with self.Session() as s:
            s.query(AssetVersion).filter(AssetVersion.blob_key == blob_key).update(
                {"sha256": hashlib.sha256(png_bytes).hexdigest()}
            )
            s.commit()
        qa_ok = self.client.post(
            "/v1/qa", json={"workspace_id": ws, "question": "Doanh thu?", "asset_ids": [a1_id]}, headers=self.alice
        )
        self.assertEqual(qa_ok.status_code, 200, qa_ok.text)
        self.assertEqual(qa_ok.json()["status"], "answered")
        self.assertEqual(qa_ok.json()["semantic_claim_support_status"], "unannotated_not_evaluated")
        self.assertEqual([c["evidence_id"] for c in qa_ok.json()["citations"]], ["ev_0"])

        # Non-answered status strips citations
        self.runtime.qa_response = QAResponse(status="insufficient_evidence", answer_vi="Không đủ bằng chứng.")
        qa_refuse = self.client.post(
            "/v1/qa", json={"workspace_id": ws, "question": "Không có?", "asset_ids": [a1_id]}, headers=self.alice
        )
        self.assertEqual(qa_refuse.status_code, 200)
        self.assertEqual(qa_refuse.json()["citations"], [])

        # Model claiming 'answered' with ZERO valid citations must NOT fabricate citations!
        self.runtime.qa_response = QAResponse(status="answered", answer_vi="Bịa?", cited_evidence_ids=[])
        qa_no_cite = self.client.post(
            "/v1/qa", json={"workspace_id": ws, "question": "Có không?", "asset_ids": [a1_id]}, headers=self.alice
        )
        self.assertEqual(qa_no_cite.status_code, 200)
        self.assertEqual(qa_no_cite.json()["status"], "invalid_output")
        self.assertEqual(qa_no_cite.json()["answer_vi"], "")
        self.assertEqual(qa_no_cite.json()["citations"], [])
        self.assertFalse(qa_no_cite.json()["schema_valid"])
        self.assertEqual(qa_no_cite.json()["validation_error"], "missing_valid_citations")

        # Wire contract: answered + consistent / unverified, invalid_output + numeric_mismatch, generation_error.
        self.runtime.qa_response = QAResponse(
            status="answered", answer_vi="17,6", cited_evidence_ids=["ev_0"], numeric_consistency_status="consistent"
        )
        r_con = self.client.post(
            "/v1/qa", json={"workspace_id": ws, "question": "Bao nhiêu?", "asset_ids": [a1_id]}, headers=self.alice
        ).json()
        self.assertEqual(
            (r_con["status"], r_con["answer_vi"], r_con["numeric_consistency_status"]),
            ("answered", "17,6", "consistent"),
        )

        self.runtime.qa_response = QAResponse(
            status="answered",
            answer_vi="100 thùng",
            cited_evidence_ids=["ev_0"],
            numeric_consistency_status="unverified",
        )
        r_unv = self.client.post(
            "/v1/qa", json={"workspace_id": ws, "question": "Số thùng?", "asset_ids": [a1_id]}, headers=self.alice
        ).json()
        self.assertEqual(
            (r_unv["status"], r_unv["answer_vi"], r_unv["numeric_consistency_status"]),
            ("answered", "100 thùng", "unverified"),
        )

        self.runtime.qa_response = QAResponse(
            status="invalid_output",
            answer_vi="999 tấn",
            cited_evidence_ids=["ev_0"],
            validation_error="numeric_conflict_with_evidence",
            numeric_consistency_status="numeric_mismatch",
        )
        r_inv = self.client.post(
            "/v1/qa", json={"workspace_id": ws, "question": "Bao nhiêu?", "asset_ids": [a1_id]}, headers=self.alice
        ).json()
        self.assertEqual(r_inv["status"], "invalid_output")
        self.assertEqual(r_inv["answer_vi"], "")
        self.assertEqual(r_inv["citations"], [])
        self.assertFalse(r_inv["schema_valid"])
        self.assertEqual(r_inv["validation_error"], "numeric_conflict_with_evidence")
        self.assertEqual(r_inv["numeric_consistency_status"], "numeric_mismatch")

        self.runtime.qa_response = QAResponse(
            status="generation_error", answer_vi="raw traceback", validation_error="vlm_crash"
        )
        r_err = self.client.post(
            "/v1/qa", json={"workspace_id": ws, "question": "Lỗi?", "asset_ids": [a1_id]}, headers=self.alice
        ).json()
        self.assertEqual(r_err["status"], "generation_error")
        self.assertEqual(r_err["answer_vi"], "")
        self.assertEqual(r_err["citations"], [])


if __name__ == "__main__":
    unittest.main()
