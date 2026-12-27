"""Search and QA must preserve the same version, segment, interval and fused ranking."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from apps.api.db import AssetVersion, EmbeddingRef
from apps.api.services.qa_evidence import load_evidence_entries
from apps.api.services.search import execute_search
from apps.api.services.search_pipeline.hydration import hydrate_search_results
from src.vietmedia.config import ReleaseLock, RuntimePolicy
from src.vietmedia.retrieval.reranker_types import rerank_modality_aware
from tests.unit.ai.test_final_audit_regressions import _make_db, _seed_video


def _point(i):
    active = i in (1, 2, 3, 8, 10, 14)
    return {
        "point_id": f"p_{i}",
        "payload": {
            "workspace_id": "w1",
            "generation": "g1",
            "asset_id": "v1",
            "asset_version_id": "ver1",
            "segment_id": f"kf_{i}",
            "kind": "video",
            "segment_kind": "keyframe",
            "start_ms": i * 4000,
            "end_ms": (i + 1) * 4000,
        },
        "vector": [float(active), float(not active)],
    }


class MomentEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.db = _make_db()
        self.addCleanup(self.db.close)
        self.asset, self.clip, self.frames = _seed_video(self.db, 16)
        self.points = [_point(i) for i in range(16)]
        self.qdrant = SimpleNamespace(
            search_vectors=Mock(return_value=[{**_point(0), "score": 0.6}]),
            fetch_segment_vectors=Mock(return_value=self.points),
        )
        self.store = SimpleNamespace(download_to_file=Mock(return_value="a" * 64))
        self.runtime = SimpleNamespace(
            active_generation="g1",
            embedding_dim=2,
            runtime_policy=RuntimePolicy.from_file(Path("configs/releases/runtime_policy_unified_candidate.json")),
            lock_spec=ReleaseLock.from_file(Path("configs/releases/release_lock_unified_candidate.json")),
            encode_query_text=Mock(return_value=(np.array([1.0, 0.0]), False)),
        )

    def search(self, rerank=False):
        return execute_search(
            self.db,
            self.store,
            self.qdrant,
            self.runtime,
            workspace_id="w1",
            query_vi="đoạn video",
            target_kind="video",
            mode="dense",
            rerank_moments=rerank,
        )

    def test_global_sort_uses_fused_scores(self):
        before = self.search()["moments"]

        def rerank(query_vi, candidates, **weights):
            adapter = Mock()
            adapter.score_candidates.return_value = ([float(c.base_rank == 2) for c in candidates], {})
            return rerank_modality_aware(query_vi, candidates, adapter, **weights)

        self.runtime.rerank_candidates = rerank

        def sample(_p, start, end, **_kw):
            return [(Image.new("RGB", (4, 4)), (start + end) // 2)]

        with patch("apps.api.services.search_pipeline.moment_localization.sample_video_segment_frames", sample):
            result = self.search(True)
        after = result["moments"]
        self.assertEqual(after[0]["end_ms"], before[1]["end_ms"])
        self.assertGreaterEqual(after[0]["score"], 0.8)
        self.assertTrue(after[0]["reranked"])
        self.assertGreater(result["latency_ms"]["rerank"], 0.0)

    def test_fetch_failure_and_partial_index_do_not_fabricate_moments(self):
        for failure in (TimeoutError(), [], self.points[:-1], self.points[:-1] + [self.points[0]]):
            with self.subTest(count=len(failure) if isinstance(failure, list) else "timeout"):
                self.qdrant.fetch_segment_vectors.side_effect = [failure]
                out = self.search()
                self.assertTrue(out["degraded"])
                self.assertIn("moment", out["degraded_reason"])
                self.assertEqual(out["moments"], [])
                self.assertEqual(out["results"][0]["asset_id"], "v1")

    def test_inconsistent_frame_payload(self):
        for key, wrong in (
            ("asset_id", "other"),
            ("workspace_id", "foreign"),
            ("generation", "g2"),
            ("asset_version_id", "old"),
            ("start_ms", 90000),
            ("segment_kind", "shot"),
        ):
            with self.subTest(key=key):
                self.points[3] = _point(3)
                self.points[3]["payload"][key] = wrong
                self.assertTrue(self.search()["degraded"])

    def test_incomplete_frame_identity_is_degraded(self):
        for key in ("workspace_id", "generation", "asset_version_id", "start_ms", "end_ms"):
            with self.subTest(key=key):
                self.points[1] = _point(1)
                del self.points[1]["payload"][key]
                self.assertTrue(self.search()["degraded"])

    def test_refined_intervals_are_unique(self):
        for frame in self.frames[4:]:
            self.db.delete(frame)
        self.clip.end_ms = self.db.get(AssetVersion, "ver1").duration_ms = 16000
        self.db.commit()
        del self.points[4:]
        for p in self.points:
            p["vector"] = [1.0, 0.0]
        moments = self.search()["moments"]
        self.assertTrue(moments)
        self.assertEqual(len(moments), len({(m["start_ms"], m["end_ms"]) for m in moments}))

    def test_missing_ref_and_bad_dimensions(self):
        self.points[0]["vector"] = [1.0]
        self.assertTrue(self.search()["degraded"])
        self.points[0] = _point(0)
        self.db.query(EmbeddingRef).filter_by(segment_id="kf_7").delete()
        self.db.commit()
        self.assertTrue(self.search()["degraded"])

    def test_one_encoding_and_valid_anchor(self):
        out = self.search()
        self.runtime.encode_query_text.assert_called_once()
        self.assertFalse(out["degraded"])
        for m in out["moments"]:
            anchor = next(f for f in self.frames if f.id == m["anchor_segment_id"])
            self.assertLessEqual(m["start_ms"], anchor.start_ms)
            self.assertLess(anchor.start_ms, m["end_ms"])
            self.assertLessEqual(m["end_ms"], self.clip.end_ms)
            self.assertFalse(m["reranked"])

    def test_stale_version_cannot_drive_search(self):
        self.db.add(
            AssetVersion(id="ver2", asset_id="v1", blob_key="other", sha256="b" * 64, mime="video/mp4", bytes=100)
        )
        self.db.commit()
        result = self.search()
        self.assertEqual(result["results"], [])
        self.assertEqual(result["moments"], [])

    def test_authoritative_frame_time_and_global_clip(self):
        self.frames[-1].end_ms = 66000
        self.db.commit()
        self.assertTrue(self.search()["degraded"])
        self.frames[-1].end_ms = 64000
        self.clip.end_ms = 4000
        self.db.commit()
        self.assertTrue(self.search()["degraded"])

    def test_hydration_keeps_each_segment(self):
        hits = [dict(asset_id="v1", segment_id=s, score=1) for s in ("kf_0", "kf_3", "absent")]
        out = hydrate_search_results(self.db, self.store, hits, workspace_id="w1", generation="g1")
        self.assertEqual([(h["segment_id"], h["start_ms"]) for h in out], [("kf_0", 0), ("kf_3", 12000)])

    def test_qa_citations_retain_interval_and_frame_pts(self):
        entries = [(self.asset, dict(segment_id=self.clip.id, start_ms=s, end_ms=s + 2000)) for s in (12000, 24000)]

        def sample(_p, start, _end, **_kw):
            return [(Image.new("RGB", (4, 4)), start + 1000)]

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("apps.api.services.qa_evidence.sample_video_segment_frames", sample),
        ):
            _, evidence, meta = load_evidence_entries(self.db, self.store, entries, "g1", Path(tmp))
        self.assertEqual([e.timestamp_ms for e in evidence], [13000, 25000])
        self.assertEqual([(m["start_ms"], m["end_ms"]) for m in meta.values()], [(12000, 14000), (24000, 26000)])

    def test_proposals_never_sample_past_duration(self):
        from src.vietmedia.retrieval.temporal_multiscale import retrieve_multiscale_moments

        for dur in (300, 1600, 2050):
            out, raw, _ = retrieve_multiscale_moments(
                video_id="short",
                duration_ms=dur,
                global_score=0.6,
                frame_scores=np.array([0.1, 0.9]),
                frame_pts_ms=[0, dur - 20],
                mode="V2",
            )
            self.assertTrue(out)
            self.assertTrue(all(0 <= p.start_ms < p.end_ms <= dur for p in raw + out))

    def test_wrong_provenance_fails_before_gpu(self):
        from apps.api.services.qa import execute_grounded_qa

        self.runtime.effective_qa_config = self.runtime.lock_spec.qa
        self.runtime.rerank_candidates = Mock(side_effect=AssertionError("unexpected GPU work"))
        for change in (dict(generation="old"), dict(asset_version_id="old"), dict(start_ms=100, end_ms=100)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                execute_grounded_qa(
                    self.db,
                    self.store,
                    self.qdrant,
                    self.runtime,
                    workspace_id="w1",
                    question_vi="x",
                    evidence_refs=[dict(asset_id="v1", segment_id=self.clip.id, **change)],
                )
        self.runtime.rerank_candidates.assert_not_called()

    def test_rag_keeps_distinct_intervals_on_one_clip(self):
        from apps.api.services.qa_pipeline.retrieval import _resolve_live_entries
        from apps.api.services.search_pipeline.query_branches import merge_multimodal_union_pool

        moments = [
            dict(asset_id="v1", segment_id=self.clip.id, score=1, modality="video", start_ms=t, end_ms=t + 2000)
            for t in (1000, 1000, 7500)
        ]
        pool = merge_multimodal_union_pool([], [], [], {}, {}, moments)
        entries = _resolve_live_entries(self.db, "w1", pool)
        self.assertEqual([h["start_ms"] for _, h in entries], [1000, 7500])
