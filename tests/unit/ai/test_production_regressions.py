"""Anti-regression tests reproducing confirmed production, temporal, reranker, and contract defects."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from typing import Any

import cv2
import httpx
import numpy as np
from PIL import Image
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from apps.api.db import Asset, AssetVersion, Base
from apps.api.services.asset_views import _serialize_segment_row
from apps.api.services.indexing_store import upsert_segment
from apps.api.services.qa_evidence import _resolve_exact_segment_and_version
from apps.api.services.qa_pipeline.media_loaders import sample_video_segment_frames
from apps.api.services.qa_pipeline.rag_orchestrator import _select_from_ranked_rows
from src.vietmedia.grounding import EvidenceItem
from src.vietmedia.perception.video_stream import compute_temporal_coverage
from src.vietmedia.qa.context_selector import CandidateEvidence
from src.vietmedia.qa.grounding_context import compute_question_aware_allocation_weights
from src.vietmedia.qa.query_planner import plan_vietnamese_query
from src.vietmedia.retrieval.reranker_types import RerankerCandidate, candidate_cache_key
from src.vietmedia.retrieval.vl_reranker import (
    VLRerankerConfig,
    build_vl_rerank_messages,
)
from src.vietmedia.serving.client import RemoteAIRuntime
from src.vietmedia.serving.runtime import ServingSettings


def _make_tiny_mp4(path: Path) -> None:
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 2.0, (32, 32))
    for i in range(6):
        w.write(np.full((32, 32, 3), i * 35, dtype=np.uint8))
    w.release()


class _DummyStore:
    def presign_get(self, key: str) -> str:
        return f"http://store.local/{key}"


class TestProductionRegressions(unittest.TestCase):
    def test_internal_timestamp_gap_detected_as_incomplete(self) -> None:
        cov = compute_temporal_coverage([0, 1000, 12000, 13000], 14000, sample_fps=1.0)
        self.assertFalse(cov.is_complete)
        self.assertTrue(any(s <= 2500 and e >= 11500 for s, e in cov.unprocessed_ranges_ms))
        self.assertLess(cov.coverage_ratio, 0.5)

    def test_vl_reranker_cache_hashes_pixels_and_fails_closed_by_default(self) -> None:
        self.assertFalse(VLRerankerConfig().fallback_on_error)
        im_red = Image.new("RGB", (64, 64), color=(255, 0, 0))
        im_blue = Image.new("RGB", (64, 64), color=(0, 0, 255))
        c1 = RerankerCandidate("e1", "a1", "image", image=im_red, bbox=(0.0, 0.0, 1.0, 1.0))
        c2 = RerankerCandidate("e1", "a1", "image", image=im_blue, bbox=(0.0, 0.0, 1.0, 1.0))
        self.assertNotEqual(
            candidate_cache_key("rev1", "inst", "q", c1),
            candidate_cache_key("rev1", "inst", "q", c2),
        )
        v1 = RerankerCandidate(
            "v1", "a2", "video_shot", video_frames=(im_red, im_red), frame_timestamps_ms=(1000, 5000)
        )
        v2 = RerankerCandidate(
            "v1", "a2", "video_shot", video_frames=(im_blue, im_red), frame_timestamps_ms=(1000, 5000)
        )
        self.assertNotEqual(
            candidate_cache_key("rev1", "inst", "q", v1),
            candidate_cache_key("rev1", "inst", "q", v2),
        )
        msgs, _imgs, _vids = build_vl_rerank_messages("khi nào?", v1)
        user_text = " ".join(part.get("text", "") for part in msgs[1]["content"] if part.get("type") == "text")
        self.assertIn("1000ms", user_text)
        self.assertIn("5000ms", user_text)

    def test_rank_decay_flag_removed_from_allocation_weights(self) -> None:
        evs = [EvidenceItem("ev_0", "a1"), EvidenceItem("ev_1", "a2")]
        with self.assertRaises(TypeError):
            compute_question_aware_allocation_weights("so sánh", evs, use_rank_decay=True)  # type: ignore[call-arg]

    def test_resolve_segment_prefers_global_when_unspecified_and_views_emit_unit_bbox(self) -> None:
        engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
        Base.metadata.create_all(engine)
        SessionLocal = sessionmaker(bind=engine)
        try:
            with SessionLocal() as db:
                asset = Asset(
                    workspace_id="w1", kind="image", filename="chart.png", status="READY", active_generation="g1"
                )
                db.add(asset)
                db.flush()
                ver = AssetVersion(
                    asset_id=asset.id, sha256="a" * 64, blob_key="w1/chart.png", mime="image/png", bytes=10
                )
                db.add(ver)
                db.flush()
                upsert_segment(
                    db,
                    asset_version_id=ver.id,
                    generation="g1",
                    kind="image_region",
                    unit_key="reg_0",
                    bbox_json=[0.1, 0.2, 0.5, 0.6],
                )
                g_seg = upsert_segment(
                    db, asset_version_id=ver.id, generation="g1", kind="image", unit_key="global", thumbnail_key="t.jpg"
                )
                db.commit()
                _v, resolved = _resolve_exact_segment_and_version(db, asset, "g1", None)
                self.assertIsNotNone(resolved)
                assert resolved is not None
                self.assertEqual(resolved.id, g_seg.id)
                row = _serialize_segment_row(_DummyStore(), g_seg)  # type: ignore[arg-type]
                self.assertIn("unit_key", row)
                self.assertIn("bbox", row)
                self.assertEqual(row["unit_key"], "global")
        finally:
            engine.dispose()

    def test_video_segment_sampler_does_not_fabricate_out_of_range_frames(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            vp = Path(td) / "short.mp4"
            _make_tiny_mp4(vp)
            sampled = sample_video_segment_frames(vp, 90000, 95000, num_frames=4)
            self.assertEqual(sampled, [])

    def test_rag_selector_preserves_winning_segment_for_same_asset(self) -> None:
        plan = plan_vietnamese_query("đoạn video mở cửa lúc nào?")
        hits = [
            {"asset_id": "v1", "segment_id": "seg_best", "start_ms": 10000, "end_ms": 14000},
            {"asset_id": "v1", "segment_id": "seg_worse", "start_ms": 0, "end_ms": 4000},
        ]
        c_best = CandidateEvidence(
            "cand_0", "v1", workspace_id="w1", segment_id="seg_best", rerank_score=0.95, fused_score=0.95
        )
        c_worse = CandidateEvidence(
            "cand_1", "v1", workspace_id="w1", segment_id="seg_worse", rerank_score=0.20, fused_score=0.20
        )
        rc_best = RerankerCandidate("cand_0", "v1")
        rc_worse = RerankerCandidate("cand_1", "v1")
        chosen, _suff, _dropped, top_rk = _select_from_ranked_rows(
            plan,
            [c_best, c_worse],
            [(rc_best, 0.95, 0.95), (rc_worse, 0.20, 0.20)],
            {"rerank_used": True},
            hits=hits,
            max_images=1,
            use_rerank_pruning=False,
        )
        self.assertEqual(chosen[0]["segment_id"], "seg_best")
        self.assertAlmostEqual(top_rk or 0.0, 0.95, places=4)

    def test_remote_rerank_forwards_timeout_s(self) -> None:
        from src.vietmedia.config import ReleaseLock, RuntimePolicy, compute_active_generation

        cfg = ServingSettings(ai_service_token="tok", ai_service_url="http://ai.local", ai_verify_adapter_files=False)
        seen_timeouts: list[Any] = []
        rp = RuntimePolicy.from_file(cfg.runtime_policy_path) if cfg.runtime_policy_path else None
        expected_gen = compute_active_generation(ReleaseLock.from_file(cfg.release_lock_path), rp)

        def _handler(req: httpx.Request) -> httpx.Response:
            seen_timeouts.append(req.extensions.get("timeout"))
            return httpx.Response(
                200,
                json={
                    "ranked": [{"evidence_id": "e1", "fused_score": 0.8, "rerank_score": 0.8}],
                    "meta": {"rerank_used": True},
                    "active_generation": expected_gen,
                },
            )

        client = httpx.Client(base_url="http://ai.local", transport=httpx.MockTransport(_handler))
        rt = RemoteAIRuntime(cfg, http_client=client)
        rt.rerank_candidates(query_vi="q", candidates=[RerankerCandidate("e1", "a1", ocr_text="x")], timeout_s=7.5)
        self.assertTrue(seen_timeouts)
        self.assertEqual(seen_timeouts[0]["read"], 7.5)

    def test_temporal_background_centering_and_contrast_boost_unique_moment(self) -> None:
        from src.vietmedia.retrieval.temporal_fusion import (
            center_frame_embeddings,
            compute_window_contrast,
            smooth_temporal_scores,
        )

        # Static background vector [1, 0] + brief action spike [0, 1] at frame 4
        embs = np.array([[1.0, 0.0]] * 8, dtype=np.float32)
        embs[4] = np.array([0.8, 0.6], dtype=np.float32)
        centered = center_frame_embeddings(embs, alpha=1.0)
        q = np.array([0.0, 1.0], dtype=np.float32)
        raw_sc = embs @ q
        ctr_sc = centered @ q
        self.assertGreater(float(ctr_sc[4]), float(raw_sc[4]))
        self.assertLess(float(ctr_sc[0]), float(raw_sc[0]))
        sm = smooth_temporal_scores(np.array([0.0, 0.0, 1.0, 0.0, 0.0], dtype=np.float32), kernel_size=3)
        self.assertGreater(float(sm[1]), 0.0)
        pen = compute_window_contrast(
            np.array([0.5, 0.5, 0.9, 0.5], dtype=np.float32),
            np.array([0, 1000, 2000, 3000]),
            np.array([2]),
            beta=0.5,
        )
        self.assertAlmostEqual(pen, 0.25, places=4)

    def test_migration_0003_dedupes_legacy_unit_keys(self) -> None:
        import importlib.util
        from pathlib import Path

        from sqlalchemy import create_engine, text

        mig_path = Path(__file__).resolve().parents[3] / "apps/api/migrations/versions/0003_multimodal_foundation.py"
        spec = importlib.util.spec_from_file_location("mig0003", mig_path)
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        eng = create_engine("sqlite://")
        with eng.begin() as conn:
            conn.execute(
                text(
                    "CREATE TABLE segments (id TEXT PRIMARY KEY, asset_version_id TEXT, generation TEXT,"
                    " kind TEXT, start_ms INTEGER, unit_key TEXT)"
                )
            )
            conn.execute(text("CREATE TABLE artifacts (id TEXT PRIMARY KEY, segment_id TEXT)"))
            conn.execute(
                text(
                    "INSERT INTO segments VALUES "
                    "('aaa-111111111111', 'v1', 'g1', 'image', NULL, 'global'),"
                    "('bbb-222222222222', 'v1', 'g1', 'image', NULL, 'global')"
                )
            )
            conn.execute(text("INSERT INTO artifacts VALUES ('art1', 'bbb-222222222222')"))
            mod._dedupe_legacy_unit_keys(conn)
            rows = dict(conn.execute(text("SELECT id, unit_key FROM segments")).fetchall())
        self.assertEqual(rows["bbb-222222222222"], "global")
        self.assertEqual(rows["aaa-111111111111"], "legacy_aaa-11111111")
        self.assertEqual(len(set(rows.values())), 2)

    def test_multiscale_skips_degenerate_full_video_shot_proposal(self) -> None:
        from src.vietmedia.retrieval.temporal_multiscale import generate_multiscale_windows

        pts = [i * 2000 for i in range(60)]  # 120s static-camera video
        scores = np.full(60, 0.1, dtype=np.float32)
        scores[20:25] = 0.5
        props = generate_multiscale_windows(
            "v1",
            120_000,
            pts,
            scores,
            scales_ms=(16000, 32000),
            contrast_beta=0.5,
            shot_spans_ms=[(0, 120_000)],
            shot_scores=np.array([0.4], dtype=np.float32),
        )
        self.assertTrue(props)
        self.assertFalse(any(p.modality == "shot" for p in props))

    def test_streaming_video_hierarchy_and_cold_load_timeout_separation(self) -> None:
        from src.vietmedia.perception.video_moments import build_video_hierarchy
        from src.vietmedia.serving.runtime import AIRuntime

        with tempfile.TemporaryDirectory() as td:
            vp = Path(td) / "stream.mp4"
            _make_tiny_mp4(vp)
            hier = build_video_hierarchy(vp, "clip1", global_num_frames=8)
            self.assertEqual(len(hier.global_frames), 8)
            self.assertTrue(hier.keyframes)
            self.assertIsNotNone(hier.coverage)
            self.assertTrue(all(k.image is not None for k in hier.keyframes))
        rt = AIRuntime(
            ServingSettings(
                release_lock_path=Path("configs/releases/release_lock_unified_candidate.json"),
                runtime_policy_path=Path("configs/releases/runtime_policy_unified_candidate.json"),
                ai_allow_candidate_release=True,
                ai_verify_adapter_files=False,
                ai_enable_local_load=False,
                ai_inference_timeout_s=60.0,
                ai_model_load_timeout_s=180.0,
            )
        )
        try:
            self.assertEqual(rt.metadata()["release_status"], "candidate")
            self.assertEqual(rt._effective_budget_s(None, "qa_qwen3_vl"), 240.0)
        finally:
            rt.shutdown()

    def test_selective_request_accepts_audio_and_8_visual_items(self) -> None:
        from pydantic import ValidationError

        from src.vietmedia.serving.app import InternalSelectiveRequest

        self.assertEqual(InternalSelectiveRequest(question_vi="q?").images_b64, [])
        req8 = InternalSelectiveRequest(question_vi="q?", images_b64=["x"] * 8, ocr_snippets=["t"] * 8)
        self.assertEqual(len(req8.images_b64), 8)
        with self.assertRaises(ValidationError):
            InternalSelectiveRequest(question_vi="q?", images_b64=["x"] * 9)


if __name__ == "__main__":
    unittest.main()
