"""Seeded randomized and adversarial invariant tests across fusion, temporal, QA, and indexing."""

from __future__ import annotations

import random
import unittest
from types import SimpleNamespace

import numpy as np
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from apps.api.db import Asset, AssetVersion, Base, EmbeddingRef, Job, Segment
from apps.api.services.assets import request_reindex
from apps.api.services.indexing_batch import (
    IndexedBatchCommit,
    PreparedSegmentUnit,
    upsert_qdrant_batch_by_space,
)
from apps.api.services.indexing_pipeline.segment_commit import cleanup_stale_segments
from apps.api.services.indexing_store import commit_indexed_batch
from apps.api.services.search_lexical import cached_bm25_index, corpus_sig, fuse_rankings
from apps.api.services.search_pipeline.provenance import filter_chunks_for_query
from src.vietmedia.numeric_grounding import (
    assess_numeric_consistency,
    evaluate_numeric_claim,
    has_numeric_conflict,
    parse_quantities,
)
from src.vietmedia.retrieval import (
    TemporalEvidenceSpan,
    TemporalProposal,
    fuse_temporal_modalities,
    route_multimodal_query,
)
from src.vietmedia.retrieval.temporal_fusion import _best_span_chunk_f1, _map_spans_to_proposals


def _sqlite_session():
    eng = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    Base.metadata.create_all(eng)
    return sessionmaker(bind=eng)()


class TestFusionAndTemporalInvariants(unittest.TestCase):
    def test_weighted_rrf_winning_segment_matches_branch_weights_and_drops_zero_weight(self) -> None:
        rng = random.Random(2026)
        rrf_k = 60
        for _trial in range(25):
            assets = [f"a{i}" for i in range(6)]
            vis_order = rng.sample(assets, len(assets))
            ocr_order = rng.sample(assets, len(assets))
            dense = [
                {"score": 0.9 - i * 0.05, "payload": {"segment_id": f"{a}:v", "asset_id": a}}
                for i, a in enumerate(vis_order)
            ]
            bm25 = [(f"{a}:o", 20.0 - i * 1.5) for i, a in enumerate(ocr_order)]
            s2a = {f"{a}:v": a for a in assets} | {f"{a}:o": a for a in assets}
            lex_meta = {f"{a}:o": {"matched_modality": "ocr", "snippet": "t"} for a in assets}
            w_vis = rng.choice([0.0, 0.3, 1.0, 2.5])
            w_ocr = rng.choice([0.5, 1.5, 3.0])
            res = fuse_rankings(
                dense, bm25, s2a, lex_meta, rrf_k=rrf_k, top_k=6, branch_weights={"visual_vi": w_vis, "ocr_bm25": w_ocr}
            )
            for hit in res:
                aid = hit["asset_id"]
                if w_vis == 0.0:
                    self.assertNotIn("visual_vi", hit["matched_modality"])
                    self.assertEqual(hit["segment_id"], f"{aid}:o")
                    continue
                rv = vis_order.index(aid) + 1
                ro = ocr_order.index(aid) + 1
                expected = f"{aid}:v" if (w_vis / (rrf_k + rv)) >= (w_ocr / (rrf_k + ro)) else f"{aid}:o"
                self.assertEqual(hit["segment_id"], expected)

    def test_video_length_and_segment_duplication_invariance(self) -> None:
        rng = random.Random(1337)
        for _ in range(15):
            n_dups = rng.randint(2, 25)
            weak_long = [
                {"score": rng.uniform(0.05, 0.35), "payload": {"segment_id": f"L_{i}", "asset_id": "LONG"}}
                for i in range(n_dups)
            ]
            strong_short = [{"score": 0.91, "payload": {"segment_id": "S_0", "asset_id": "SHORT"}}]
            s2a = {f"L_{i}": "LONG" for i in range(n_dups)} | {"S_0": "SHORT"}
            out = fuse_rankings(weak_long + strong_short, [], s2a, {}, rrf_k=60, top_k=5)
            self.assertEqual(out[0]["asset_id"], "SHORT")
            self.assertAlmostEqual(out[0]["score"], 0.91, places=5)
            self.assertEqual(len(out), 2)

    def test_timed_asr_chunks_never_boost_unrelated_window_of_long_clip(self) -> None:
        full_clip_asr = TemporalEvidenceSpan(
            "clip_asr",
            0,
            120_000,
            1.0,
            "asr",
            "v1",
            "long video transcript",
            timed_spans=((50_000, 56_000, "đoạn mục tiêu"), (95_000, 99_000, "đoạn khác")),
        )
        unrelated = TemporalProposal("v1", 5_000, 15_000, 0.6, "p_early", "multiscale")
        matching = TemporalProposal("v1", 49_000, 57_000, 0.6, "p_mid", "multiscale")
        self.assertEqual(_best_span_chunk_f1(unrelated, full_clip_asr), 0.0)
        self.assertGreater(_best_span_chunk_f1(matching, full_clip_asr), 0.6)
        out, hits = fuse_temporal_modalities([unrelated, matching], asr_spans=[full_clip_asr])
        self.assertEqual(hits["asr_hits"], 1)
        by_id = {p.segment_id: p.modality for p in out}
        self.assertEqual(by_id["p_mid"], "hybrid_moment")
        self.assertEqual(by_id["p_early"], "multiscale")

    def test_temporal_span_permutation_invariance_randomized(self) -> None:
        rng = random.Random(99)
        props = [TemporalProposal("v1", i * 8000, i * 8000 + 8000, 0.5, f"p{i}", "multiscale") for i in range(6)]
        spans = [
            TemporalEvidenceSpan(f"s{i}", i * 8000 + 1000, i * 8000 + 7000, rng.uniform(0.1, 1.0), "asr", "v1")
            for i in range(6)
        ]
        baseline, _ = _map_spans_to_proposals(props, spans)
        for _ in range(20):
            shuffled = list(spans)
            rng.shuffle(shuffled)
            got, _ = _map_spans_to_proposals(props, shuffled)
            self.assertEqual(got, baseline)

    def test_router_preserves_mixed_modalities_and_flags_negation_uncertainty(self) -> None:
        mixed_vid = route_multimodal_query("video có tiếng chó sủa và bảng giá vàng")
        self.assertIn("audio_clap", mixed_vid.branches)
        self.assertIn("visual_vi", mixed_vid.branches)
        self.assertIn("ocr_bm25", mixed_vid.branches)
        self.assertTrue(mixed_vid.wants_temporal)
        self.assertIsNotNone(mixed_vid.uncertainty_note)

        chunks = ((5_000, 9_000, "chào mọi người"), (50_000, 56_000, "bảng giá vàng hôm nay"))
        kept = filter_chunks_for_query(chunks, "giá vàng")
        self.assertEqual([c[2] for c in kept], ["bảng giá vàng hôm nay"])

        neg_aud = route_multimodal_query("không có tiếng mưa rơi")
        self.assertTrue(neg_aud.negated)
        self.assertEqual(neg_aud.uncertainty_note, "clap_similarity_does_not_verify_negation")

        aud_only = route_multimodal_query("tiếng chim hót", target_kind="audio")
        self.assertNotIn("visual_vi", aud_only.branches)


class TestNumericCacheAndMultiVectorInvariants(unittest.TestCase):
    def test_numeric_consistency_rejects_arbitrary_subset_sum_and_unit_mismatch(self) -> None:
        self.assertEqual(assess_numeric_consistency("Tổng là 40", ["10, 20 và 30"]), "numeric_mismatch")
        # Must NEVER accept an operand merely because it appears in evidence!
        tot20 = evaluate_numeric_claim("Tổng 20", ["10, 20 và 30"])
        self.assertEqual(tot20.status, "numeric_mismatch")
        self.assertEqual(tot20.operation, "sum")
        self.assertEqual(tot20.expected_values, (60.0,))
        # Entity-value swap detection without hardcoded entity names.
        self.assertEqual(
            assess_numeric_consistency(
                "Công ty A: 200 triệu; Công ty B: 100 triệu",
                ["Công ty A: 100 triệu; Công ty B: 200 triệu"],
            ),
            "numeric_mismatch",
        )
        # Ambiguous diff with 3 operands -> unverified (never fake consistent/mismatch).
        self.assertEqual(
            assess_numeric_consistency("Chênh lệch 10 triệu", ["10 triệu, 20 triệu và 30 triệu"]),
            "unverified",
        )
        self.assertEqual(assess_numeric_consistency("Tổng là 60", ["10, 20 và 30"]), "derived_exact")
        self.assertEqual(assess_numeric_consistency("Tổng 30 triệu", ["10 triệu và 20 triệu"]), "derived_exact")
        self.assertEqual(assess_numeric_consistency("Chênh lệch 25 triệu", ["15 triệu và 40 triệu"]), "derived_exact")
        self.assertEqual(assess_numeric_consistency("17 tỷ", ["17 triệu"]), "unit_mismatch")
        self.assertEqual(assess_numeric_consistency("50%", ["50 triệu"]), "unit_mismatch")
        self.assertTrue(has_numeric_conflict("17 tỷ", ["17 triệu"]))
        self.assertEqual(assess_numeric_consistency("1 tỷ", ["1.000 triệu"]), "consistent")

        rng = random.Random(77)
        for _ in range(30):
            whole = rng.randint(1, 999)
            frac = rng.randint(1, 999)
            dec_txt = f"0,{frac:03d}"
            parsed = parse_quantities(dec_txt)
            self.assertAlmostEqual(parsed[0][2], frac / 1000.0, places=6)
            grp_txt = f"{whole}.{frac:03d}"
            self.assertAlmostEqual(parse_quantities(grp_txt)[0][2], float(whole * 1000 + frac), places=6)

    def test_corpus_sig_sensitivity_and_cache_isolation(self) -> None:
        rng = random.Random(42)
        seen: set[str] = set()
        for i in range(40):
            txt = f"doanh thu {rng.randint(10, 99)} triệu năm 202{i % 6}"
            sig = corpus_sig(["seg_0"], [txt])
            if txt in ("doanh thu 10 triệu năm 2020", "doanh thu 20 triệu năm 2020"):
                self.assertNotIn(sig, seen)
            seen.add(sig)
        self.assertGreater(len(seen), 1)
        obj1 = cached_bm25_index(("test_inv", "k1"), lambda: {"v": 1})
        obj2 = cached_bm25_index(("test_inv", "k2"), lambda: {"v": 2})
        self.assertIsNot(obj1, obj2)

    def test_multivector_same_segment_preserves_distinct_point_ids(self) -> None:
        class _TwoSpaceQdrant:
            VECTOR_NAME = "visual_vi"

            def upsert_segment_vectors(self, *, vector_name: str = "visual_vi", points, **_kw):
                return [f"{vector_name}-pt-{i}" for i in range(len(points))]

        db = _sqlite_session()
        a = Asset(id="a1", workspace_id="w1", kind="video", filename="v.mp4", status="READY", active_generation="g1")
        v = AssetVersion(id="v1", asset_id="a1", sha256="a" * 64, blob_key="k", mime="video/mp4", bytes=10)
        s = Segment(id="s1", asset_version_id="v1", generation="g1", kind="clip", unit_key="global")
        db.add_all([a, v, s])
        db.commit()
        unit = PreparedSegmentUnit(
            "global",
            "clip",
            vectors={"visual_vi": np.ones(4, np.float32), "audio_clap": np.ones(4, np.float32)},
        )
        rt = SimpleNamespace(
            embedding_dim=4,
            lock_spec=SimpleNamespace(retrieval=SimpleNamespace(model_id="m", model_revision="12345678")),
        )
        by_space = upsert_qdrant_batch_by_space(
            _TwoSpaceQdrant(),
            rt,
            asset=a,
            version=v,
            units=[unit],
            segments=[s],
            generation="g1",
            indexing_mode="whole_clip",
            owner_token="j1:1",
        )
        self.assertEqual(by_space[("s1", "visual_vi")], "visual_vi-pt-0")
        self.assertEqual(by_space[("s1", "audio_clap")], "audio_clap-pt-0")
        payload = IndexedBatchCommit(
            "w1", "a1", "v1", "a" * 64, "g1", "whole_clip", [unit], [s], {}, None, None, "j1:1", "visual_vi", by_space
        )
        commit_indexed_batch(db, rt, None, payload, lambda *_args: None)
        refs = {r.vector_name: r.point_id for r in db.scalars(select(EmbeddingRef)).all()}
        self.assertEqual(refs, {"visual_vi": "visual_vi-pt-0", "audio_clap": "audio_clap-pt-0"})

    def test_stale_parent_fk_cleared_and_reindex_resets_retryable(self) -> None:
        db = _sqlite_session()
        a = Asset(id="a1", workspace_id="w1", kind="video", filename="v.mp4", status="READY", active_generation="g1")
        v = AssetVersion(id="v1", asset_id="a1", sha256="b" * 64, blob_key="k", mime="video/mp4", bytes=10)
        s_old = Segment(id="s_old", asset_version_id="v1", generation="g1", kind="shot", unit_key="shot_0")
        s_keep = Segment(
            id="s_keep",
            asset_version_id="v1",
            generation="g1",
            kind="keyframe",
            unit_key="kf_0",
            parent_segment_id="s_old",
        )
        j = Job(
            id="j1",
            workspace_id="w1",
            asset_id="a1",
            asset_version_id="v1",
            generation="g1",
            job_type="reindex",
            state="FAILED_TERMINAL",
            stage="FAILED_TERMINAL",
            attempt=3,
            retryable=False,
        )
        db.add_all([a, v, s_old, s_keep, j])
        db.commit()
        payload = IndexedBatchCommit("w1", "a1", "v1", "b" * 64, "g1", "whole_clip", [], [s_keep], {}, None, None, None)
        cleanup_stale_segments(db, payload)
        db.commit()
        db.refresh(s_keep)
        self.assertIsNone(s_keep.parent_segment_id)
        requeued = request_reindex(db, workspace_id="w1", asset_id="a1", generation="g1")
        self.assertEqual(requeued.state, "QUEUED")
        self.assertTrue(requeued.retryable)
        self.assertIsNone(requeued.lease_until)


if __name__ == "__main__":
    unittest.main()
