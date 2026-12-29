"""Cross-module CPU pipeline contract tests covering P01-P09, temporal ASR, and numeric invariants."""

from __future__ import annotations

import random
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from apps.api.db import Artifact, Asset, AssetVersion, Base, Segment, Workspace
from apps.api.services.qa import execute_grounded_qa
from apps.api.services.qa_evidence import load_evidence_entries
from apps.api.services.qa_pipeline.rag_orchestrator import hydrate_candidate_evidence
from apps.api.services.search_lexical import fuse_rankings
from apps.api.services.search_pipeline.query_branches import (
    BranchOutput,
    _merge_union_pool,
    merge_multimodal_union_pool,
    run_union_candidate_branches,
)
from src.vietmedia.config import RetrievalPolicyConfig, SelectivePolicyConfig
from src.vietmedia.numeric_grounding import evaluate_numeric_claim
from src.vietmedia.retrieval.reranker_types import RerankerCandidate, rerank_modality_aware
from src.vietmedia.retrieval.temporal_fusion import (
    TemporalEvidenceSpan,
    TemporalProposal,
    fuse_temporal_modalities,
)


def _sqlite_session() -> Session:
    eng = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(eng)
    return sessionmaker(bind=eng)()


def _fake_store(tmp_bytes: bytes = b"media") -> SimpleNamespace:
    return SimpleNamespace(download_to_file=lambda _k, p: (Path(p).write_bytes(tmp_bytes), "a" * 64)[1])


class CrossModuleContractsTests(unittest.TestCase):
    def test_p01_union_backfills_unique_assets_and_is_duplicate_invariant(self) -> None:
        rng = random.Random(42)
        dup_bm25 = [(f"v1_seg_{i}", 10.0 - i * 0.1) for i in range(15)] + [("v2_s", 5.0), ("v3_s", 4.0)]
        dup_dense = [
            {"payload": {"asset_id": "d1", "segment_id": f"d1_s_{i}"}, "score": 0.9 - i * 0.01} for i in range(12)
        ] + [
            {"payload": {"asset_id": "d2", "segment_id": "d2_s"}, "score": 0.5},
            {"payload": {"asset_id": "v2", "segment_id": "v2_s"}, "score": 0.4},
            {"payload": {"asset_id": "d3", "segment_id": "d3_s"}, "score": 0.3},
        ]
        s2a = {f"v1_seg_{i}": "v1" for i in range(15)} | {"v2_s": "v2", "v3_s": "v3"}
        meta = {sid: {"matched_modality": "ocr", "snippet": f"txt {sid}"} for sid, _ in dup_bm25}
        b = BranchOutput(dup_dense, False, False, None, dup_bm25, s2a, meta, {"ocr"})
        pool = _merge_union_pool(b, bm25_k=3, siglip_k=2)
        bm25_assets = [p["asset_id"] for p in pool if p["score_type"] == "bm25"]
        dense_assets = [p["asset_id"] for p in pool if p["score_type"] == "siglip_cosine"]
        self.assertEqual(bm25_assets, ["v1", "v2", "v3"])
        self.assertEqual(dense_assets, ["d1", "d2"])
        self.assertEqual([p["branch_rank"] for p in pool if p["score_type"] == "bm25"], [1, 2, 3])
        self.assertEqual([p["branch_rank"] for p in pool if p["score_type"] == "siglip_cosine"], [1, 2])

        # Metamorphic check: adding random extra low-rank keyframes for v1/d1 leaves unique pool identical.
        extra_bm25 = dup_bm25 + [(f"v1_dup_{i}", rng.uniform(0.01, 0.5)) for i in range(20)]
        s2a2 = s2a | {f"v1_dup_{i}": "v1" for i in range(20)}
        b2 = BranchOutput(dup_dense, False, False, None, extra_bm25, s2a2, meta, {"ocr"})
        pool2 = _merge_union_pool(b2, bm25_k=3, siglip_k=2)
        self.assertEqual([p["asset_id"] for p in pool2], [p["asset_id"] for p in pool])

        # Verify bounded expansion requested from dense_fn inside run_union_candidate_branches.
        seen_limits: list[int] = []
        db = _sqlite_session()
        sq = SimpleNamespace(workspace_id="w1", query_vi="hoa don", target_kind=None, lexical_only_ocr=True)
        rt = SimpleNamespace()
        run_union_candidate_branches(
            db,
            SimpleNamespace(),
            rt,
            sq,
            "g1",
            bm25_k=5,
            siglip_k=5,
            dense_fn=lambda *_a, limit, **_k: (seen_limits.append(limit), ([], False, False, None, None))[1],
        )
        self.assertGreaterEqual(seen_limits[0], 25)

    def test_p02_multimodal_union_interleaves_without_starvation(self) -> None:
        base = [{"asset_id": "img0", "segment_id": "s0", "score": 1.0, "matched_modality": "ocr"}]
        clap = [{"payload": {"asset_id": f"c{i}", "segment_id": f"cs{i}"}, "score": 0.8 - i * 0.05} for i in range(4)]
        asr = [(f"as{i}", 9.0 - i) for i in range(4)]
        asr_s2a = {f"as{i}": f"a{i}" for i in range(4)}
        asr_meta = {f"as{i}": {"snippet": f"speech {i}"} for i in range(4)}
        moms = [
            {
                "asset_id": f"m{i}",
                "segment_id": f"ms{i}",
                "start_ms": 0,
                "end_ms": 5000,
                "score": 0.7 - i * 0.1,
                "modality": "hybrid_moment",
            }
            for i in range(4)
        ]
        merged = merge_multimodal_union_pool(base, clap, asr, asr_s2a, asr_meta, moms, extra_cap=6)
        extras = merged[1:]
        self.assertEqual(len(extras), 6)
        mods = [e["matched_modality"] for e in extras]
        self.assertEqual(mods.count("audio_clap"), 2)
        self.assertEqual(mods.count("asr"), 2)
        self.assertEqual(mods.count("hybrid_moment"), 2)

        # Redistribution when CLAP is empty: all 6 slots go to ASR + moments.
        merged_no_clap = merge_multimodal_union_pool(base, [], asr, asr_s2a, asr_meta, moms, extra_cap=6)
        self.assertEqual(len(merged_no_clap[1:]), 6)
        self.assertEqual(sum(1 for e in merged_no_clap[1:] if e["matched_modality"] == "asr"), 3)
        self.assertEqual(sum(1 for e in merged_no_clap[1:] if e["matched_modality"] == "hybrid_moment"), 3)

    def test_p03_p04_provenance_and_hybrid_snippet_isolation(self) -> None:
        dense = [{"payload": {"asset_id": "a1", "segment_id": "s_vis"}, "score": 0.8}]
        bm25 = [("s_ocr", 5.0)]
        s2a = {"s_vis": "a1", "s_ocr": "a1"}
        lex_meta = {"s_ocr": {"matched_modality": "ocr", "snippet": "Doanh thu 2024"}}
        fused = fuse_rankings(dense, bm25, s2a, lex_meta, rrf_k=60, top_k=5)
        self.assertEqual(fused[0]["score_type"], "rrf")
        self.assertEqual(fused[0]["snippet_source"], "ocr")
        self.assertEqual(len(fused[0]["contributing_segments"]), 2)
        self.assertEqual({c["score_type"] for c in fused[0]["contributing_segments"]}, {"siglip_cosine", "bm25"})

        db = _sqlite_session()
        ws = Workspace(id="w1", name="WS")
        asset = Asset(
            id="a1", workspace_id="w1", kind="video", filename="v.mp4", status="READY", active_generation="g1"
        )
        ver = AssetVersion(id="ver1", asset_id="a1", sha256="a" * 64, blob_key="k", mime="video/mp4", bytes=10)
        seg = Segment(
            id="s_ocr",
            asset_version_id="ver1",
            generation="g1",
            kind="keyframe",
            unit_key="kf_0",
            start_ms=0,
            end_ms=4000,
        )
        db.add_all([ws, asset, ver, seg])
        db.commit()

        # Ambiguous hybrid label without snippet_source must NOT duplicate snippet into both OCR and ASR.
        ambiguous = [
            {
                "asset_id": "a1",
                "segment_id": "s_ocr",
                "matched_modality": "hybrid:ocr+asr",
                "snippet": "shared raw snippet",
                "score": 0.5,
                "score_type": "rrf",
                "branch_rank": 1,
                "contributing_segments": fused[0]["contributing_segments"],
            }
        ]
        cands_amb = hydrate_candidate_evidence(db, "w1", "g1", ambiguous)
        self.assertEqual(cands_amb[0].ocr_text, "")
        self.assertEqual(cands_amb[0].asr_text, "")
        self.assertEqual(cands_amb[0].score_type, "rrf")
        self.assertEqual(cands_amb[0].branch_rank, 1)
        self.assertEqual(len(cands_amb[0].contributing_segments), 2)

        # Explicit snippet_source routes ONLY to the named modality.
        explicit = [{**ambiguous[0], "snippet_source": "ocr"}]
        cands_exp = hydrate_candidate_evidence(db, "w1", "g1", explicit)
        self.assertEqual(cands_exp[0].ocr_text, "shared raw snippet")
        self.assertEqual(cands_exp[0].asr_text, "")

    def test_p05_p06_mixed_score_spaces_and_unscored_ordering(self) -> None:
        cands = [
            RerankerCandidate(
                "bm25_r2", "a1", "ocr", ocr_text="hoa don", base_score=18.5, base_rank=2, score_type="bm25"
            ),
            RerankerCandidate(
                "sig_r1", "a2", "image", ocr_text="bao cao", base_score=0.31, base_rank=1, score_type="siglip_cosine"
            ),
            # No text or visual evidence -> unscored by reranker; must stay strictly after scored candidates.
            RerankerCandidate("unscored", "a3", "audio_clap", base_score=0.99, base_rank=1, score_type="clap_cosine"),
        ]
        adapter = SimpleNamespace(
            score_candidates=lambda _q, target, instruction=None: ([0.5] * len(target), {"latency_ms": 1.0})
        )
        ranked, err, meta = rerank_modality_aware("cau hoi", cands, adapter, rerank_weight=0.5, base_weight=0.5)
        self.assertIsNone(err)
        self.assertEqual(meta["unscored_count"], 1)
        self.assertEqual([r[0].evidence_id for r in ranked], ["sig_r1", "bm25_r2", "unscored"])
        self.assertIsNone(ranked[2][2])

    def test_p07_p09_audio_budget_preserved_and_video_text_attached_once(self) -> None:
        db = _sqlite_session()
        ws = Workspace(id="w1", name="WS")
        v1 = Asset(id="v1", workspace_id="w1", kind="video", filename="v1.mp4", status="READY", active_generation="g1")
        v1_ver = AssetVersion(
            id="vv1", asset_id="v1", sha256="a" * 64, blob_key="v1", mime="video/mp4", bytes=10, duration_ms=12000
        )
        v1_seg = Segment(
            id="vs1", asset_version_id="vv1", generation="g1", kind="shot", unit_key="shot_0", start_ms=0, end_ms=12000
        )
        v1_ocr = Artifact(
            id="ao1",
            segment_id="vs1",
            modality="ocr",
            text_content="Bang gia 2025",
            producer_version="easyocr@1",
            source_hash="a" * 64,
        )
        a1 = Asset(id="au1", workspace_id="w1", kind="audio", filename="a.wav", status="READY", active_generation="g1")
        a1_ver = AssetVersion(
            id="av1", asset_id="au1", sha256="a" * 64, blob_key="a1", mime="audio/wav", bytes=10, duration_ms=5000
        )
        a1_seg = Segment(
            id="as1",
            asset_version_id="av1",
            generation="g1",
            kind="audio_chunk",
            unit_key="aud_0",
            start_ms=0,
            end_ms=5000,
        )
        a1_asr = Artifact(
            id="aa1",
            segment_id="as1",
            modality="asr",
            text_content="Xin chao Vietnam",
            producer_version="whisper@1",
            source_hash="b" * 64,
        )
        db.add_all([ws, v1, v1_ver, v1_seg, v1_ocr, a1, a1_ver, a1_seg, a1_asr])
        db.commit()

        with (
            tempfile.TemporaryDirectory() as td,
            patch("apps.api.services.qa_evidence.sample_video_segment_frames") as mock_samp,
        ):
            mock_samp.return_value = [(Image.new("RGB", (8, 8)), p) for p in (1000, 5000, 9000)]
            imgs, evs, meta = load_evidence_entries(
                db,
                _fake_store(),
                [(v1, {"segment_id": "vs1"}), (a1, {"segment_id": "as1"})],
                "g1",
                Path(td),
                num_video_frames=3,
                max_total_visual=3,
                max_total_audio=2,
            )
        self.assertEqual(len(imgs), 3)
        self.assertEqual([e.media_type for e in evs], ["video_shot", "video_shot", "video_shot", "audio_chunk"])
        # Video segment OCR text attached ONCE on frame 0 (no 3x duplication); frame metadata retained on all frames.
        self.assertEqual([e.ocr_text for e in evs[:3]], ["Bang gia 2025", None, None])
        self.assertEqual([e.segment_id for e in evs[:3]], ["vs1", "vs1", "vs1"])
        self.assertEqual([meta[e.evidence_id]["frame_ms"] for e in evs[:3]], [1000, 5000, 9000])
        self.assertEqual(evs[3].asr_text, "Xin chao Vietnam")

    def test_p08_low_rerank_sufficiency_short_circuits_vlm(self) -> None:
        db = _sqlite_session()
        ws = Workspace(id="w1", name="WS")
        asset = Asset(
            id="a1", workspace_id="w1", kind="image", filename="i.png", status="READY", active_generation="g1"
        )
        db.add_all([ws, asset])
        db.commit()
        vlm_calls = 0

        def _fail_if_called(**_kw):
            nonlocal vlm_calls
            vlm_calls += 1
            raise AssertionError("VLM must not be called when sufficiency is low_rerank_confidence")

        rp = SimpleNamespace(
            retrieval=RetrievalPolicyConfig(mode="hybrid", selection_policy="fixed_top_k"),
            selective=SelectivePolicyConfig(enabled=False),
            reranker=SimpleNamespace(enabled=False),
        )
        qa_cfg = SimpleNamespace(model_id="qwen", model_revision="12345678abcd", adapter=None)
        rt = SimpleNamespace(
            runtime_policy=rp,
            effective_qa_config=qa_cfg,
            active_generation="g1",
            answer_qa=_fail_if_called,
        )
        fake_ret = (
            [(asset, {"segment_id": "s1"})],
            {"rerank_top1": 0.05},
            {"sufficiency_status": "missing_evidence", "sufficiency_reason": "low_rerank_confidence"},
        )
        with patch("apps.api.services.qa.retrieve_workspace_entries_with_meta", return_value=fake_ret):
            out = execute_grounded_qa(
                db, _fake_store(), SimpleNamespace(), rt, workspace_id="w1", question_vi="Gia bao nhieu?"
            )
        self.assertEqual(out["status"], "insufficient_evidence")
        self.assertEqual(vlm_calls, 0)

    def test_timed_asr_with_no_matching_chunks_does_not_fallback_to_full_clip(self) -> None:
        prop = TemporalProposal("v1", 0, 10000, 0.5, "p1", "visual_moment")
        span_unmatched = TemporalEvidenceSpan(
            "s_asr", 0, 60000, 0.95, "asr", "v1", "full clip text", timed_spans=(), timed_spans_present=True
        )
        fused, hits = fuse_temporal_modalities([prop], asr_spans=[span_unmatched])
        self.assertEqual(hits["asr_hits"], 0)
        self.assertEqual(fused[0].modality, "visual_moment")

    def test_numeric_operation_rejects_mixed_correct_and_fabricated_number(self) -> None:
        ev = ["Doanh thu Q1 là 10 triệu", "Q2 là 20 triệu", "Q3 là 30 triệu"]
        bad = evaluate_numeric_claim("Tổng là 60 triệu và chi phí là 999 triệu", ev)
        self.assertEqual(bad.status, "numeric_mismatch")
        good = evaluate_numeric_claim("Tổng là 60 triệu (gồm 10 triệu, 20 triệu, 30 triệu)", ev)
        self.assertEqual(good.status, "derived_exact")


if __name__ == "__main__":
    unittest.main()
