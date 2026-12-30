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
from apps.api.services.qa_pipeline.rag_orchestrator import (
    hydrate_candidate_evidence,
    hydrate_expanded_candidates,
    rerank_and_select_hits,
)
from apps.api.services.search_lexical import fuse_rankings
from apps.api.services.search_pipeline.moment_localization import _span_text_in_window
from apps.api.services.search_pipeline.provenance import expand_contributing_hits
from apps.api.services.search_pipeline.query_branches import (
    BranchOutput,
    _merge_union_pool,
    merge_multimodal_union_pool,
    run_union_candidate_branches,
)
from src.vietmedia.config import RetrievalPolicyConfig, SelectivePolicyConfig
from src.vietmedia.grounding import EvidenceItem
from src.vietmedia.numeric_grounding import evaluate_numeric_claim
from src.vietmedia.qa.adaptive_rag import assess_evidence_sufficiency
from src.vietmedia.qa.context_selector import (
    CandidateEvidence,
    select_budgeted_evidence,
    select_strict_multimodal_evidence,
)
from src.vietmedia.qa.contracts import build_direct_multimodal_prompt
from src.vietmedia.qa.query_planner import plan_vietnamese_query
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

    def test_bug1_context_selector_preserves_reranked_over_unscored_even_when_fused_higher(self) -> None:
        plan = plan_vietnamese_query("Giá vé bao nhiêu?")
        cand_a = CandidateEvidence("A", "a1", rerank_score=0.90, fused_score=0.80, ocr_text="gia ve 50k")
        cand_b = CandidateEvidence("B", "a2", rerank_score=None, fused_score=1.00, ocr_text="khong lien quan")
        sel_strict = select_strict_multimodal_evidence(plan, [cand_b, cand_a], max_images=1)
        self.assertEqual([c.evidence_id for c in sel_strict.selected], ["A"])
        sel_budget = select_budgeted_evidence(plan, [cand_b, cand_a], max_images=1)
        self.assertEqual([c.evidence_id for c in sel_budget.selected], ["A"])

        # End-to-end handoff: real rerank_modality_aware output -> context_selector.
        rc_a = RerankerCandidate("A", "a1", "ocr", ocr_text="gia ve 50k", base_score=0.2, base_rank=2)
        rc_b = RerankerCandidate("B", "a2", "image", base_score=1.0, base_rank=1)
        adapter = SimpleNamespace(score_candidates=lambda _q, t, instruction=None: ([0.90] * len(t), {"latency_ms": 1}))
        ranked, _err, _meta = rerank_modality_aware("gia ve?", [rc_a, rc_b], adapter)
        self.assertEqual([r[0].evidence_id for r in ranked], ["A", "B"])
        by_id = {"A": CandidateEvidence("A", "a1", ocr_text="gia ve 50k"), "B": CandidateEvidence("B", "a2")}
        from dataclasses import replace

        enriched = [replace(by_id[rc.evidence_id], rerank_score=rsc, fused_score=fsc) for rc, fsc, rsc in ranked]
        self.assertEqual(
            [c.evidence_id for c in select_strict_multimodal_evidence(plan, enriched, max_images=1).selected], ["A"]
        )

    def test_bug2_contributing_segments_expand_into_independent_reranker_and_qa_units(self) -> None:
        db = _sqlite_session()
        ws = Workspace(id="w1", name="WS")
        v1 = Asset(id="v1", workspace_id="w1", kind="video", filename="v.mp4", status="READY", active_generation="g1")
        ver = AssetVersion(
            id="vv1", asset_id="v1", sha256="a" * 64, blob_key="k", mime="video/mp4", bytes=10, duration_ms=40000
        )
        s_vis = Segment(
            id="s10",
            asset_version_id="vv1",
            generation="g1",
            kind="keyframe",
            unit_key="kf_10",
            start_ms=10000,
            end_ms=12000,
        )
        s_ocr = Segment(
            id="s20",
            asset_version_id="vv1",
            generation="g1",
            kind="keyframe",
            unit_key="kf_20",
            start_ms=20000,
            end_ms=22000,
        )
        s_asr = Segment(
            id="s25",
            asset_version_id="vv1",
            generation="g1",
            kind="audio_chunk",
            unit_key="aud_25",
            start_ms=25000,
            end_ms=28000,
        )
        a_ocr = Artifact(
            id="ao",
            segment_id="s20",
            modality="ocr",
            text_content="Gia ve 500k",
            producer_version="e@1",
            source_hash="1" * 64,
        )
        a_asr = Artifact(
            id="aa",
            segment_id="s25",
            modality="asr",
            text_content="mo cua luc 8h",
            producer_version="w@1",
            source_hash="2" * 64,
        )
        db.add_all([ws, v1, ver, s_vis, s_ocr, s_asr, a_ocr, a_asr])
        db.commit()

        hits = [
            {
                "asset_id": "v1",
                "segment_id": "s10",
                "kind": "video",
                "matched_modality": "hybrid:visual_vi+ocr+asr",
                "score": 0.5,
                "contributing_segments": [
                    {"modality": "visual_vi", "segment_id": "s10", "rank": 1, "score_type": "siglip_cosine"},
                    {"modality": "ocr", "segment_id": "s20", "rank": 1, "score_type": "bm25"},
                    {"modality": "asr", "segment_id": "s25", "rank": 2, "score_type": "bm25"},
                    {"modality": "ocr", "segment_id": "s_stale_missing", "rank": 3, "score_type": "bm25"},
                ],
            }
        ]
        cands, aligned = hydrate_expanded_candidates(db, "w1", "g1", hits)
        self.assertEqual([c.segment_id for c in cands], ["s10", "s20", "s25"])
        self.assertEqual(len(aligned), 3)
        self.assertEqual(cands[1].ocr_text, "Gia ve 500k")
        self.assertEqual(cands[2].asr_text, "mo cua luc 8h")

        seen_rcands: list[RerankerCandidate] = []

        def _fake_rk(*, query_vi, candidates, **_kw):
            seen_rcands.extend(candidates)
            return (
                [(c, 0.9 if c.ocr_text else 0.7, 0.9 if c.ocr_text else 0.7) for c in candidates],
                None,
                {"rerank_used": True, "latency_ms": 1.0},
            )

        rt = SimpleNamespace(active_generation="g1", runtime_policy=None, rerank_candidates=_fake_rk)
        chosen, meta = rerank_and_select_hits(
            db, rt, workspace_id="w1", question_vi="Gia ve bao nhieu?", hits=hits, max_images=3
        )
        self.assertEqual(len(seen_rcands), 3)
        self.assertEqual({h["segment_id"] for h in chosen}, {"s10", "s20", "s25"})
        self.assertEqual(meta["candidate_pool_size"], 3)

        # Primary stale segment must still fail closed.
        with self.assertRaisesRegex(ValueError, "stale_evidence"):
            hydrate_expanded_candidates(db, "w1", "g1", [{"asset_id": "v1", "segment_id": "missing_primary"}])

    def test_bug3_production_qa_enables_ocr_context_while_q0_stays_locked(self) -> None:
        ev = EvidenceItem("ev_0", "a1", "image", ocr_text="Gia ve 120000 dong")
        q0_prompt = build_direct_multimodal_prompt("Gia ve?", [ev], include_evidence_context=False, has_images=True)
        prod_prompt = build_direct_multimodal_prompt("Gia ve?", [ev], include_evidence_context=True, has_images=True)
        self.assertNotIn("120000", q0_prompt)
        self.assertIn("120000", prod_prompt)

        db = _sqlite_session()
        ws = Workspace(id="w1", name="WS")
        asset = Asset(
            id="a1", workspace_id="w1", kind="image", filename="i.png", status="READY", active_generation="g1"
        )
        ver = AssetVersion(id="av1", asset_id="a1", sha256="a" * 64, blob_key="k", mime="image/png", bytes=10)
        seg = Segment(id="s1", asset_version_id="av1", generation="g1", kind="image", unit_key="global")
        ocr = Artifact(
            id="ao1",
            segment_id="s1",
            modality="ocr",
            text_content="Gia ve 120000",
            producer_version="e@1",
            source_hash="a" * 64,
        )
        db.add_all([ws, asset, ver, seg, ocr])
        db.commit()
        seen_inc: list[bool] = []

        def _capture_qa(**kw):
            seen_inc.append(bool(kw.get("include_evidence_context", False)))
            return SimpleNamespace(
                status="answered",
                answer_vi="120000",
                cited_evidence_ids=["ev_0"],
                validation_error=None,
                mean_logprob=-0.1,
                latency_ms=5.0,
                numeric_consistency_status="consistent",
            )

        rp = SimpleNamespace(
            retrieval=RetrievalPolicyConfig(mode="hybrid", selection_policy="fixed_top_k"),
            selective=SelectivePolicyConfig(enabled=False),
            reranker=SimpleNamespace(enabled=False),
        )
        qa_cfg = SimpleNamespace(model_id="qwen", model_revision="12345678abcd", adapter=None)
        rt = SimpleNamespace(
            runtime_policy=rp,
            effective_qa_config=qa_cfg,
            effective_retrieval_config=SimpleNamespace(num_video_frames=4),
            active_generation="g1",
            answer_qa=_capture_qa,
        )
        import io

        buf = io.BytesIO()
        Image.new("RGB", (8, 8)).save(buf, format="PNG")
        png_bytes = buf.getvalue()
        with patch(
            "apps.api.services.qa.retrieve_workspace_entries_with_meta",
            return_value=([(asset, {"segment_id": "s1"})], {}, {}),
        ):
            execute_grounded_qa(
                db, _fake_store(png_bytes), SimpleNamespace(), rt, workspace_id="w1", question_vi="Gia ve?"
            )
        self.assertEqual(seen_inc, [True])

    def test_bug4_sufficiency_rejects_single_source_for_multi_source_query(self) -> None:
        plan = plan_vietnamese_query("So sánh doanh thu giữa ảnh A và ảnh B")
        self.assertGreaterEqual(plan.expected_min_sources, 2)
        c1 = CandidateEvidence("c1", "a1", rerank_score=0.90, fused_score=0.90, ocr_text="doanh thu anh A 10 ty")
        sel = select_strict_multimodal_evidence(plan, [c1], max_images=4)
        verdict = assess_evidence_sufficiency(plan, sel)
        self.assertEqual(verdict.status, "missing_evidence")
        self.assertEqual(verdict.reason, "missing_required_sources")

        db = _sqlite_session()
        ws = Workspace(id="w1", name="WS")
        asset = Asset(
            id="a1", workspace_id="w1", kind="image", filename="a.png", status="READY", active_generation="g1"
        )
        db.add_all([ws, asset])
        db.commit()
        vlm_calls = 0

        def _no_vlm(**_kw):
            nonlocal vlm_calls
            vlm_calls += 1
            raise AssertionError("VLM must not run when missing_required_sources")

        rp = SimpleNamespace(
            retrieval=RetrievalPolicyConfig(mode="hybrid", selection_policy="fixed_top_k"),
            selective=SelectivePolicyConfig(enabled=False),
            reranker=SimpleNamespace(enabled=False),
        )
        qa_cfg = SimpleNamespace(model_id="qwen", model_revision="12345678abcd", adapter=None)
        rt = SimpleNamespace(runtime_policy=rp, effective_qa_config=qa_cfg, active_generation="g1", answer_qa=_no_vlm)
        fake_ret = (
            [(asset, {"segment_id": "s1"})],
            {},
            {"sufficiency_status": verdict.status, "sufficiency_reason": verdict.reason},
        )
        with patch("apps.api.services.qa.retrieve_workspace_entries_with_meta", return_value=fake_ret):
            out = execute_grounded_qa(
                db, _fake_store(), SimpleNamespace(), rt, workspace_id="w1", question_vi=plan.original_query
            )
        self.assertEqual(out["status"], "insufficient_evidence")
        self.assertEqual(vlm_calls, 0)

    def test_bug5_moment_reranker_respects_timed_spans_present_flag(self) -> None:
        sp = TemporalEvidenceSpan(
            "s_asr", 0, 60000, 0.9, "asr", "v1", "unrelated full transcript", timed_spans=(), timed_spans_present=True
        )
        self.assertEqual(_span_text_in_window(sp, 5000, 15000, require_timed_for_wider=True), "")

    def test_bug6_multimodal_pool_keeps_all_distinct_modalities_per_video(self) -> None:
        base = [{"asset_id": "v1", "segment_id": "s_ocr_0", "score": 1.0, "matched_modality": "ocr"}]
        clap = [{"payload": {"asset_id": "v1", "segment_id": "s_clap"}, "score": 0.8}]
        asr = [("s_asr", 7.0)]
        asr_s2a = {"s_asr": "v1"}
        asr_meta = {"s_asr": {"snippet": "loi thoai"}}
        moms = [
            {
                "asset_id": "v1",
                "segment_id": "s_mom",
                "start_ms": 0,
                "end_ms": 5000,
                "score": 0.7,
                "modality": "hybrid_moment",
            }
        ]
        merged = merge_multimodal_union_pool(base, clap, asr, asr_s2a, asr_meta, moms, extra_cap=8)
        self.assertEqual({m["matched_modality"] for m in merged}, {"ocr", "audio_clap", "asr", "hybrid_moment"})

        # Repeated same-modality chunks remain bounded.
        dup_asr = [(f"s_asr_{i}", 8.0 - i * 0.1) for i in range(6)]
        dup_s2a = {f"s_asr_{i}": "v1" for i in range(6)}
        dup_meta = {f"s_asr_{i}": {"snippet": f"t{i}"} for i in range(6)}
        merged_dup = merge_multimodal_union_pool(base, [], dup_asr, dup_s2a, dup_meta, [], extra_cap=8)
        self.assertEqual(sum(1 for m in merged_dup if m["matched_modality"] == "asr"), 2)

    def test_bug7_question_level_operation_overrides_literal_operand_match(self) -> None:
        ev = ["10 triệu", "20 triệu", "30 triệu"]
        bad = evaluate_numeric_claim("20 triệu", ev, question_vi="Tổng là bao nhiêu?")
        self.assertEqual(bad.status, "numeric_mismatch")
        self.assertEqual(bad.expected_values, (60_000_000.0,))
        wrong_op = evaluate_numeric_claim("Trung bình là 20 triệu", ev, question_vi="Tổng là bao nhiêu?")
        self.assertEqual(wrong_op.status, "numeric_mismatch")
        self.assertEqual(wrong_op.operation, "sum")
        self.assertEqual(wrong_op.expected_values, (60_000_000.0,))
        self.assertIn("operation_mismatch:mean_vs_sum", wrong_op.reason)
        good = evaluate_numeric_claim("60 triệu", ev, question_vi="Tổng là bao nhiêu?")
        self.assertEqual(good.status, "derived_exact")

    def test_expand_contributing_preserves_distinct_moments_same_clip_without_duplicating_seg(self) -> None:
        hits = [
            {"asset_id": "v1", "segment_id": "clip1", "start_ms": 1000, "end_ms": 3000, "score": 0.9},
            {"asset_id": "v1", "segment_id": "clip1", "start_ms": 20000, "end_ms": 23000, "score": 0.8},
            {
                "asset_id": "v1",
                "segment_id": "s10",
                "start_ms": 10000,
                "end_ms": 12000,
                "score": 0.7,
                "contributing_segments": [
                    {"segment_id": "s10", "modality": "ocr"},
                    {"segment_id": "s10", "start_ms": 20000, "end_ms": 23000, "modality": "asr"},
                ],
            },
        ]
        out = expand_contributing_hits(hits)
        bounds = [(h["segment_id"], h.get("start_ms"), h.get("end_ms")) for h in out]
        self.assertEqual(
            bounds,
            [
                ("clip1", 1000, 3000),
                ("clip1", 20000, 23000),
                ("s10", 10000, 12000),
                ("s10", 20000, 23000),
            ],
        )

    def test_cross_modal_single_video_with_both_channels_and_facets_is_sufficient(self) -> None:
        plan = plan_vietnamese_query("Trong video có tiếng chó sủa, bảng giá hiển thị thông tin gì?")
        self.assertEqual(plan.intent, "cross_modal_multihop")
        rich_vid = CandidateEvidence(
            "c1",
            "v1",
            modality="video",
            rerank_score=0.90,
            fused_score=0.90,
            ocr_text="bảng giá hiển thị thông tin 50k",
            audio_events=("tiếng chó sủa",),
        )
        sel_rich = select_strict_multimodal_evidence(plan, [rich_vid], max_images=4)
        self.assertEqual(assess_evidence_sufficiency(plan, sel_rich).status, "sufficient")

        ocr_only_vid = CandidateEvidence(
            "c2",
            "v2",
            modality="image",
            rerank_score=0.90,
            fused_score=0.90,
            ocr_text="bảng giá hiển thị thông tin 50k",
        )
        sel_one_channel = select_strict_multimodal_evidence(plan, [ocr_only_vid], max_images=4)
        self.assertEqual(assess_evidence_sufficiency(plan, sel_one_channel).status, "missing_evidence")

        # Two OCR-only images (zero audio/ASR) must NOT satisfy cross_modal_multihop despite 2 assets.
        ocr_img_2 = CandidateEvidence(
            "c3",
            "v3",
            modality="image",
            rerank_score=0.90,
            fused_score=0.90,
            ocr_text="tiếng chó sủa bảng giá hiển thị thông tin",
        )
        sel_two_ocr = select_strict_multimodal_evidence(plan, [ocr_only_vid, ocr_img_2], max_images=4)
        self.assertEqual(assess_evidence_sufficiency(plan, sel_two_ocr).status, "missing_evidence")

        # A video candidate with ONLY ASR text (no OCR/visual content) must NOT count as visual_or_ocr.
        asr_only_vid = CandidateEvidence(
            "c4",
            "v4",
            modality="video",
            rerank_score=0.90,
            fused_score=0.90,
            asr_text="tiếng chó sủa bảng giá hiển thị thông tin",
        )
        sel_asr_only = select_strict_multimodal_evidence(plan, [asr_only_vid], max_images=4)
        self.assertEqual(assess_evidence_sufficiency(plan, sel_asr_only).status, "missing_evidence")

    def test_primary_hit_is_never_shadowed_by_earlier_contributing_entry(self) -> None:
        hits = [
            {
                "asset_id": "v1",
                "segment_id": "parent",
                "start_ms": 0,
                "end_ms": 5000,
                "score": 0.1,
                "contributing_segments": [
                    {"segment_id": "shared", "start_ms": 10000, "end_ms": 12000, "modality": "ocr"}
                ],
            },
            {
                "asset_id": "v1",
                "segment_id": "shared",
                "start_ms": 10000,
                "end_ms": 12000,
                "score": 0.9,
                "ranking_score": 0.9,
                "snippet": "Doanh thu 90 ty",
                "snippet_source": "ocr",
            },
        ]
        out = expand_contributing_hits(hits)
        shared = [h for h in out if h["segment_id"] == "shared"]
        self.assertEqual(len(shared), 1)
        self.assertEqual(shared[0]["score"], 0.9)
        self.assertEqual(shared[0]["snippet"], "Doanh thu 90 ty")

    def test_single_infographic_aggregation_and_two_year_comparison_stay_sufficient(self) -> None:
        # Single invoice covering all facets for numeric aggregation must NOT be refused.
        p_sum = plan_vietnamese_query("Tổng doanh thu là bao nhiêu?")
        inv = CandidateEvidence(
            "c1",
            "inv_1",
            modality="image",
            rerank_score=0.95,
            fused_score=0.95,
            ocr_text="Q1: 10 triệu, Q2: 20 triệu, Q3: 30 triệu, Tổng doanh thu: 60 triệu",
        )
        sel_sum = select_strict_multimodal_evidence(p_sum, [inv], max_images=4)
        self.assertEqual(assess_evidence_sufficiency(p_sum, sel_sum).status, "sufficient")

        # Single chart covering both years must be sufficient; missing one year must return missing_evidence.
        p_cmp = plan_vietnamese_query("So sánh doanh thu năm 2024 và năm 2025?")
        chart_both = CandidateEvidence(
            "c2",
            "ch_1",
            modality="image",
            rerank_score=0.95,
            fused_score=0.95,
            ocr_text="Doanh thu năm 2024 là 10 tỷ và năm 2025 là 15 tỷ",
        )
        self.assertEqual(
            assess_evidence_sufficiency(
                p_cmp, select_strict_multimodal_evidence(p_cmp, [chart_both], max_images=4)
            ).status,
            "sufficient",
        )
        chart_one = CandidateEvidence(
            "c3",
            "ch_2",
            modality="image",
            rerank_score=0.95,
            fused_score=0.95,
            ocr_text="Doanh thu năm 2024 là 10 tỷ",
        )
        self.assertEqual(
            assess_evidence_sufficiency(
                p_cmp, select_strict_multimodal_evidence(p_cmp, [chart_one], max_images=4)
            ).status,
            "missing_evidence",
        )

    def test_unified_contract_flags_and_hydrated_visual_media_truth(self) -> None:
        # QueryPlan explicit flags eliminate downstream intent guessing.
        p_sum = plan_vietnamese_query("Tổng doanh thu là bao nhiêu?")
        self.assertFalse(p_sum.require_multi_asset)
        self.assertFalse(p_sum.require_cross_modal)
        p_multi = plan_vietnamese_query("So sánh doanh thu giữa ảnh A và ảnh B")
        self.assertTrue(p_multi.require_multi_asset)
        self.assertFalse(p_multi.require_cross_modal)
        p_xm = plan_vietnamese_query("Trong video có tiếng chó sủa, bảng giá hiển thị thông tin gì?")
        self.assertFalse(p_xm.require_multi_asset)
        self.assertTrue(p_xm.require_cross_modal)

        # Hydrated DB segment kind drives has_visual_media and channel_families() deterministically.
        db = _sqlite_session()
        ws = Workspace(id="w1", name="WS")
        v1 = Asset(id="v1", workspace_id="w1", kind="video", filename="v.mp4", status="READY", active_generation="g1")
        ver = AssetVersion(
            id="vv1", asset_id="v1", sha256="a" * 64, blob_key="k", mime="video/mp4", bytes=10, duration_ms=30000
        )
        s_kf = Segment(
            id="s_kf",
            asset_version_id="vv1",
            generation="g1",
            kind="keyframe",
            unit_key="kf_0",
            start_ms=0,
            end_ms=4000,
        )
        s_aud = Segment(
            id="s_aud",
            asset_version_id="vv1",
            generation="g1",
            kind="audio_chunk",
            unit_key="aud_0",
            start_ms=0,
            end_ms=4000,
        )
        a_asr_kf = Artifact(
            id="a1",
            segment_id="s_kf",
            modality="asr",
            text_content="chó sủa",
            producer_version="w@1",
            source_hash="1" * 64,
        )
        a_asr_aud = Artifact(
            id="a2",
            segment_id="s_aud",
            modality="asr",
            text_content="chó sủa",
            producer_version="w@1",
            source_hash="2" * 64,
        )
        db.add_all([ws, v1, ver, s_kf, s_aud, a_asr_kf, a_asr_aud])
        db.commit()
        cands, _ = hydrate_expanded_candidates(
            db,
            "w1",
            "g1",
            [
                {"asset_id": "v1", "segment_id": "s_kf", "kind": "video", "score": 0.8},
                {"asset_id": "v1", "segment_id": "s_aud", "kind": "video", "score": 0.7},
            ],
        )
        self.assertTrue(cands[0].has_visual_media)
        self.assertEqual(cands[0].channel_families(), frozenset({"visual_or_ocr", "audio_or_speech"}))
        self.assertFalse(cands[1].has_visual_media)
        self.assertEqual(cands[1].channel_families(), frozenset({"audio_or_speech"}))

    def test_e2e_wire_parity_and_multi_metric_sum_and_temporal_label(self) -> None:
        from src.vietmedia.qa.contracts import QAResponse
        from src.vietmedia.retrieval.temporal import _apply_lexical_rrf
        from src.vietmedia.serving.app import InternalQARequest, _handle_internal_qa
        from src.vietmedia.serving.endpoints.audio_client import serialize_rerank_candidate
        from src.vietmedia.serving.rerank_api import InternalRerankRequest, handle_internal_rerank

        # 1. /internal/qa preserves numeric_consistency_status over the HTTP boundary.
        fake_rt = SimpleNamespace(
            active_generation="g1",
            effective_qa_config=None,
            answer_qa=lambda **_kw: QAResponse(
                status="answered",
                answer_vi="17,6",
                qa_mode="QA-S",
                numeric_consistency_status="consistent",
            ),
        )
        qa_body = InternalQARequest(
            question_vi="Bao nhiêu?",
            images_b64=[],
            evidence=[{"evidence_id": "ev_0", "source_image_id": "a1", "media_type": "image", "ocr_text": "17,6"}],
            qa_mode="QA-S",
        )
        qa_wire = _handle_internal_qa(fake_rt, qa_body)
        self.assertEqual(qa_wire["numeric_consistency_status"], "consistent")

        # 2. /internal/rerank preserves score_type over the HTTP boundary.
        seen_st: list[str] = []
        rk_rt = SimpleNamespace(
            active_generation="g1",
            rerank_candidates=lambda *, candidates, **_kw: (
                seen_st.extend(c.score_type for c in candidates),
                ([(c, 0.5, 0.5) for c in candidates], None, {"rerank_used": True}),
            )[1],
        )
        raw_c = serialize_rerank_candidate(
            RerankerCandidate("e1", "a1", "ocr", ocr_text="abc", base_score=10.0, base_rank=1, score_type="bm25")
        )
        self.assertEqual(raw_c["score_type"], "bm25")
        handle_internal_rerank(rk_rt, InternalRerankRequest(query_vi="q", candidates=[raw_c]), lambda x: [])
        self.assertEqual(seen_st, ["bm25"])

        # 3. Multi-metric EasyOCR infographics return unverified (never falsely reject exact sum "30,2").
        ocr_23 = "VIỆT NAM | DU LỊCH | 2023 | Triệu lượt | 12,6 | Khách quốc tế | Khách nội địa | 108,2 | Nguồn số liệu"
        ocr_24 = "VIỆT NAM | DU LỊCH | 2024 | Triệu lượt | 17,6 | Khách quốc tế | 110 | Khách nội địa | Nguồn số liệu"
        v_sum = evaluate_numeric_claim(
            "30,2", [ocr_23, ocr_24], question_vi="Tổng lượng khách quốc tế năm 2023 và năm 2024 là bao nhiêu?"
        )
        self.assertEqual(v_sum.status, "unverified")
        self.assertEqual(v_sum.reason, "multi_metric_operands_ambiguous")

        # 4. _apply_lexical_rrf only marks matched proposals as hybrid_moment.
        p1 = TemporalProposal("v1", 0, 5000, 0.9, "p1", "visual_moment")
        p2 = TemporalProposal("v1", 5000, 10000, 0.4, "p2", "visual_moment")
        fused = _apply_lexical_rrf([p1, p2], ocr_ranked=["p2"], asr_ranked=None)
        by_id = {p.segment_id: p.modality for p in fused}
        self.assertEqual(by_id["p2"], "hybrid_moment")
        self.assertEqual(by_id["p1"], "visual_moment")

    def test_numeric_parser_attached_units_ranges_and_clap_f32le_fallback(self) -> None:
        import struct
        import wave

        from src.vietmedia.numeric_grounding import parse_quantities
        from src.vietmedia.perception.audio_clap import _load_wav_48k_mono

        # Attached metric units must not backtrack '1.300kg' -> 1.0 and must preserve canonical unit families.
        self.assertEqual(parse_quantities("1.300kg"), [(1300.0, "mass", 1300.0)])
        self.assertEqual(parse_quantities("32,25m"), [(32.25, "length", 32.25)])
        # Range hyphens must not be consumed as unary minus signs; genuine unary minus stays negative.
        self.assertEqual(parse_quantities("0,5%-1%"), [(0.5, "percent", 0.5), (1.0, "percent", 1.0)])
        self.assertEqual(
            [q[2] for q in parse_quantities("26/7 -11/8/2024")],
            [26.0, 7.0, 11.0, 8.0, 2024.0],
        )
        self.assertEqual(parse_quantities("Nhiệt độ -5°C"), [(-5.0, "unsupported:°c", -5.0)])
        self.assertEqual(
            evaluate_numeric_claim("26/7 - 11/8/2024, Pháp", ["26/7 -11/8/2024, PHÁP"]).status,
            "consistent",
        )

        # CLAP _load_wav_48k_mono must catch wave.Error on IEEE-float WAV (format tag 3) and invoke FFmpeg fallback.
        with tempfile.TemporaryDirectory() as td:
            f32_wav = Path(td) / "float32.wav"
            # Minimal valid IEEE-float (wFormatTag=3) WAV header that stdlib wave.open rejects with Error: unknown format: 3.
            sr, ch, bps = 16000, 1, 32
            data_bytes = b"\x00\x00\x00\x00" * 160
            fmt_chunk = struct.pack("<HHIIHH", 3, ch, sr, sr * ch * (bps // 8), ch * (bps // 8), bps)
            riff = (
                b"RIFF"
                + struct.pack("<I", 36 + len(data_bytes))
                + b"WAVEfmt "
                + struct.pack("<I", len(fmt_chunk))
                + fmt_chunk
                + b"data"
                + struct.pack("<I", len(data_bytes))
                + data_bytes
            )
            f32_wav.write_bytes(riff)
            pcm16_wav = Path(td) / "pcm16.wav"
            with wave.open(str(pcm16_wav), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(48000)
                wf.writeframes(b"\x00\x00" * 480)
            called: list[Path] = []

            def _fake_extract(src: Path, _out: Path, *, sample_rate: int) -> dict[str, str]:
                called.append(src)
                self.assertEqual(sample_rate, 48000)
                return {"status": "ok", "wav_path": str(pcm16_wav)}

            with patch("src.vietmedia.perception.audio_asr.extract_audio_wav_pcm", side_effect=_fake_extract):
                arr = _load_wav_48k_mono(f32_wav, Path(td))
            self.assertEqual(called, [f32_wav])
            self.assertIsNotNone(arr)
            assert arr is not None
            self.assertEqual(arr.shape, (480,))

    def test_wrapper_warns_unmatched_ocr_number_but_blocks_explicit_contradictions(self) -> None:
        from src.vietmedia.qa.contracts import wrap_direct_answer_as_grounded_response

        # Visual count / OCR-absent number -> answered + unverified (no false invalid_output).
        ev_cnt = [EvidenceItem("ev_0", "a1", "image", ocr_text="10 người giàu nhất thế giới năm 2023")]
        cnt = wrap_direct_answer_as_grounded_response(
            "3", ev_cnt, question_vi="Có bao nhiêu người không phải người Mỹ?"
        )
        self.assertEqual(cnt.status, "answered")
        self.assertIsNone(cnt.validation_error)
        self.assertEqual(cnt.numeric_consistency_status, "unverified")

        # Hard contradictions must stay invalid_output.
        ev_unit = [EvidenceItem("ev_0", "a1", "image", ocr_text="Doanh thu 17 triệu đồng")]
        bad_unit = wrap_direct_answer_as_grounded_response("17 tỷ", ev_unit, question_vi="Doanh thu là bao nhiêu?")
        self.assertEqual(bad_unit.status, "invalid_output")
        self.assertEqual(bad_unit.validation_error, "unit_mismatch_with_evidence")

        ev_yr = [EvidenceItem("ev_0", "a1", "image", ocr_text="Doanh thu năm 2024 là 17 triệu đồng.")]
        bad_yr = wrap_direct_answer_as_grounded_response(
            "Doanh thu năm 2024 là 99 triệu đồng.", ev_yr, question_vi="Doanh thu năm 2024 là bao nhiêu?"
        )
        self.assertEqual(bad_yr.status, "invalid_output")
        self.assertEqual(bad_yr.validation_error, "numeric_conflict_with_evidence")

        ev_sum = [EvidenceItem("ev_0", "a1", "image", ocr_text="10 triệu, 20 triệu và 30 triệu")]
        bad_sum = wrap_direct_answer_as_grounded_response("Tổng là 40 triệu", ev_sum, question_vi="Tổng là bao nhiêu?")
        self.assertEqual(bad_sum.status, "invalid_output")
        self.assertEqual(bad_sum.validation_error, "numeric_conflict_with_evidence")

        bad_op = wrap_direct_answer_as_grounded_response(
            "Trung bình là 20 triệu", ev_sum, question_vi="Tổng là bao nhiêu?"
        )
        self.assertEqual(bad_op.status, "invalid_output")
        self.assertEqual(bad_op.validation_error, "numeric_conflict_with_evidence")


if __name__ == "__main__":
    unittest.main()
