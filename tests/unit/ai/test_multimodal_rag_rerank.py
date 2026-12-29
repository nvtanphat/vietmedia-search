"""Unit tests for V3.2 retrieval lock, Qwen3-VL-Reranker-2B, planner, selector, and CRAG."""

from __future__ import annotations

import unittest
from pathlib import Path
from typing import Any

from PIL import Image

from apps.api.services.qa_pipeline.rag_orchestrator import audit_response_grounding
from offline.evaluation.multimodal.rag_rerank_benchmark import evaluate_stage_a_variant, score_ranking_item
from src.vietmedia.config import ReleaseLock, RuntimePolicy
from src.vietmedia.grounding import EvidenceItem
from src.vietmedia.qa import (
    CandidateEvidence,
    assess_evidence_sufficiency,
    evaluate_claim_grounding,
    execute_adaptive_rag_cycle,
    plan_vietnamese_query,
    select_budgeted_evidence,
    try_grounded_arithmetic,
)
from src.vietmedia.retrieval import (
    DEFAULT_VL_RERANKER_REVISION,
    RerankerCandidate,
    RerankScoreCache,
    VLRerankerConfig,
    build_vl_rerank_messages,
    format_candidate_document,
    rerank_modality_aware,
)


class _StubVLReranker:
    def __init__(self, score_fn: Any = None, fail: Exception | None = None) -> None:
        self._score_fn = score_fn
        self._fail = fail
        self.calls: list[list[RerankerCandidate]] = []

    def score_candidates(
        self, query: str, cands: list[RerankerCandidate], **_kw: Any
    ) -> tuple[list[float], dict[str, Any]]:
        self.calls.append(cands)
        if self._fail is not None:
            raise self._fail
        scores = [float(self._score_fn(query, c)) for c in cands]
        return scores, {"cache_hits": 0, "scored_count": len(cands), "latency_ms": 1.5}


class TestV32VLRerankerAndConfigs(unittest.TestCase):
    def test_candidate_policy_and_architecture_lock_validate(self) -> None:
        lock_base = ReleaseLock.from_file(Path("configs/releases/release_lock.json"))
        rp_prod = RuntimePolicy.from_file(Path("configs/releases/runtime_policy.json"))
        rp_prod.validate(release_lock=lock_base)
        self.assertFalse(rp_prod.reranker.enabled)
        lock_cand = ReleaseLock.from_file(Path("configs/releases/release_lock_unified_candidate.json"))
        rp_cand = RuntimePolicy.from_file(Path("configs/releases/runtime_policy_unified_candidate.json"))
        rp_cand.validate(release_lock=lock_cand)
        self.assertEqual(rp_cand.reranker.model_revision, DEFAULT_VL_RERANKER_REVISION)
        self.assertEqual(rp_cand.reranker.candidate_pool_size, 20)
        self.assertEqual(rp_cand.reranker.model_id, "Qwen/Qwen3-VL-Reranker-2B")
        self.assertFalse(rp_cand.reranker.fallback_on_error)

    def test_formatting_preserves_diacritics_and_cache_isolation(self) -> None:
        cand = RerankerCandidate(
            "ev_1", "a1", "video_shot", ocr_text="Tăng trưởng 6,5% năm 2024", timestamp_ms=4000, end_timestamp_ms=8000
        )
        doc = format_candidate_document(cand)
        self.assertIn("Tăng trưởng 6,5% năm 2024", doc)
        self.assertIn("4000ms-8000ms", doc)
        cache = RerankScoreCache(max_size=2)
        k1 = RerankScoreCache.make_key("rev1", "inst", "q1", "d1")
        k2 = RerankScoreCache.make_key("rev2", "inst", "q1", "d1")
        self.assertNotEqual(k1, k2)
        cache.put(k1, 0.8)
        cache.put(k2, 0.3)
        self.assertEqual(cache.get(k1), 0.8)
        cache.put(RerankScoreCache.make_key("rev1", "inst", "q2", "d2"), 0.9)
        self.assertIsNone(cache.get(k2))

    def test_vl_reranker_multimodal_messages_and_fallback(self) -> None:
        VLRerankerConfig().validate()
        self.assertEqual(DEFAULT_VL_RERANKER_REVISION, "4bd860ac4f15ad1897a214615cccc700f8f71818")
        img = Image.new("RGB", (640, 480), color=(255, 255, 255))
        c_img = RerankerCandidate("i1", "a1", "image", ocr_text="", image=img, base_score=0.6, base_rank=2)
        msgs_i, imgs_i, vids_i = build_vl_rerank_messages("biểu đồ màu gì?", c_img)
        self.assertEqual(len(imgs_i), 1)
        self.assertEqual(len(vids_i), 0)
        self.assertEqual(imgs_i[0].size[0] % 32, 0)
        self.assertEqual(msgs_i[0]["role"], "system")
        frames = tuple(Image.new("RGB", (320, 240)) for _ in range(6))
        c_vid = RerankerCandidate(
            "v1",
            "a2",
            "video_shot",
            asr_text="mở cửa",
            video_frames=frames,
            frame_timestamps_ms=(0, 1000, 2000, 3000, 4000, 5000),
            base_score=0.9,
            base_rank=1,
        )
        _m, imgs_v, vids_v = build_vl_rerank_messages("ai mở cửa?", c_vid, max_frames=4)
        self.assertEqual(len(imgs_v), 0)
        self.assertEqual(len(vids_v), 1)
        self.assertEqual(len(vids_v[0]), 4)
        c_empty = RerankerCandidate("e0", "a3", "image", base_score=0.75, base_rank=3)
        stub = _StubVLReranker(lambda _q, c: 0.97 if c.image is not None else 0.05)
        ranked, fb, meta = rerank_modality_aware("biểu đồ", [c_vid, c_empty, c_img], stub)
        self.assertIsNone(fb)
        self.assertTrue(meta["rerank_used"])
        self.assertEqual(ranked[0][0].evidence_id, "i1")
        self.assertIsNone(next(r[2] for r in ranked if r[0].evidence_id == "e0"))
        broken = _StubVLReranker(fail=RuntimeError("oom"))
        with self.assertRaises(RuntimeError):
            rerank_modality_aware("biểu đồ", [c_vid, c_img], broken, fallback_on_error=False)
        fb_rows, fb_reason, fb_meta = rerank_modality_aware("biểu đồ", [c_vid, c_img], broken, fallback_on_error=True)
        self.assertFalse(fb_meta["rerank_used"])
        self.assertIn("reranker_fallback", fb_reason or "")
        self.assertEqual(fb_rows[0][0].evidence_id, "v1")

    def test_unified_candidate_lock_and_strict_m3_and_selective_fail_closed(self) -> None:
        from apps.api.services.qa_pipeline.rag_orchestrator import _select_from_ranked_rows
        from src.vietmedia.qa import SelectiveAnswerPolicy, build_selective_signal, select_strict_multimodal_evidence

        lock = ReleaseLock.from_file(Path("configs/releases/release_lock_unified_candidate.json"))
        with self.assertRaises(ValueError):
            lock.validate(require_locked=True)
        lock.validate(require_locked=True, allow_candidate=True)
        # strict_m3_s_prune ignores plan.is_complex for single-source queries and prunes weak #2/#3
        s_plan = plan_vietnamese_query("điều chỉnh giá điện và nước?")
        cands = [
            CandidateEvidence("c0", "a0", rerank_score=0.90, fused_score=0.90),
            CandidateEvidence("c1", "a1", rerank_score=0.40, fused_score=0.40),
            CandidateEvidence("c2", "a2", rerank_score=0.80, fused_score=0.80),
        ]
        sel_s = select_strict_multimodal_evidence(s_plan, cands, max_images=4)
        self.assertEqual([c.evidence_id for c in sel_s.selected], ["c0", "c2"])
        # _select_from_ranked_rows emits rerank_top1
        rc = [RerankerCandidate(c.evidence_id, c.asset_id) for c in cands]
        hits = [{"asset_id": c.asset_id, "segment_id": ""} for c in cands]
        rows = [(rc[0], 0.9, 0.9), (rc[2], 0.8, 0.8), (rc[1], 0.4, 0.4)]
        _chosen, _suff, _dr, top_rk = _select_from_ranked_rows(
            s_plan,
            cands,
            rows,
            {"rerank_used": True},
            hits=hits,
            max_images=4,
            use_rerank_pruning=True,
            selection_mode="strict_m3_s_prune",
        )
        self.assertAlmostEqual(top_rk or 0.0, 0.9, places=4)
        # SelectiveAnswerPolicy fails closed when rerank_top1 or mean_logprob is missing
        pol = SelectiveAnswerPolicy(
            weights={"rerank_top1": 2.664, "mean_logprob": 2.725},
            bias=-1.422,
            threshold=0.35,
            feature_schema=("rerank_top1", "mean_logprob"),
        )
        sig_no_rk = build_selective_signal(
            question_vi="q", ocr_snippets=["x"], retrieval_signals={}, source_count=1, mean_logprob=-0.1
        )
        self.assertIsNone(sig_no_rk["rerank_top1"])
        with self.assertRaises(ValueError):
            pol.should_answer(sig_no_rk)
        sig_ok = build_selective_signal(
            question_vi="q",
            ocr_snippets=["x"],
            retrieval_signals={"rerank_top1": 0.9},
            source_count=1,
            mean_logprob=-0.1,
        )
        ans, prob = pol.should_answer(sig_ok)
        self.assertTrue(ans)
        self.assertGreater(prob, 0.35)

    def test_video_hit_with_visual_vi_modality_loads_video_frames(self) -> None:
        import tempfile

        import cv2
        import numpy as np
        from sqlalchemy import create_engine
        from sqlalchemy.orm import sessionmaker

        from apps.api.db import Asset, AssetVersion, Base
        from apps.api.services.qa_pipeline.candidate_media import load_visual_for_candidate

        class _CopyStore:
            def __init__(self, src: Path) -> None:
                self.src = src

            def download_to_file(self, _key: str, dst: Path) -> str:
                dst.write_bytes(self.src.read_bytes())
                return "b" * 64

        eng = create_engine("sqlite://")
        Base.metadata.create_all(eng)
        try:
            with tempfile.TemporaryDirectory() as td:
                vp = Path(td) / "clip.mp4"
                w = cv2.VideoWriter(str(vp), cv2.VideoWriter_fourcc(*"mp4v"), 2.0, (32, 32))
                for i in range(6):
                    w.write(np.full((32, 32, 3), i * 40, dtype=np.uint8))
                w.release()
                with sessionmaker(bind=eng)() as db:
                    a = Asset(workspace_id="w1", kind="video", filename="clip.mp4", status="READY")
                    db.add(a)
                    db.flush()
                    v = AssetVersion(
                        asset_id=a.id, sha256="b" * 64, blob_key="w1/clip.mp4", mime="video/mp4", bytes=100
                    )
                    db.add(v)
                    db.commit()
                    cand = CandidateEvidence(
                        "c0", a.id, asset_version_id=v.id, modality="visual_vi", start_ms=0, end_ms=3000
                    )
                    img, frames, fts = load_visual_for_candidate(db, _CopyStore(vp), cand, Path(td), max_frames=4)
                    self.assertIsNone(img)
                    self.assertTrue(len(frames) >= 1 and len(frames) == len(fts))
        finally:
            eng.dispose()

    def test_load_evidence_items_caps_mixed_video_and_images_to_8(self) -> None:
        from apps.api.services.qa_evidence import _frames_per_video

        class _A:
            def __init__(self, kind: str) -> None:
                self.kind = kind

        self.assertEqual(_frames_per_video([_A("video"), _A("image"), _A("image")], requested=8), 4)
        self.assertEqual(_frames_per_video([_A("video"), _A("video"), _A("image"), _A("image")], requested=8), 3)
        self.assertEqual(_frames_per_video([_A("video")], requested=8), 4)


class TestV32PlannerSelectorAndCRAG(unittest.TestCase):
    def test_vietnamese_query_planner_intents_and_anchor(self) -> None:
        p_cmp = plan_vietnamese_query("So sánh doanh thu năm 2023 và năm 2024 của Vinamilk?")
        self.assertEqual(p_cmp.intent, "multi_image_comparison")
        self.assertEqual(p_cmp.expected_min_sources, 2)
        self.assertEqual(p_cmp.expanded_queries[0], p_cmp.original_query)
        self.assertEqual(plan_vietnamese_query("Tổng số ca nhiễm là bao nhiêu?").intent, "numeric_aggregation")
        self.assertEqual(plan_vietnamese_query("Đoạn video người đàn ông mở tủ lúc nào?").intent, "temporal_event")
        self.assertEqual(plan_vietnamese_query("Người nói gì trong buổi phỏng vấn?").intent, "speech_question")
        self.assertEqual(plan_vietnamese_query("Có tiếng còi xe cứu thương không?").intent, "acoustic_event")
        self.assertEqual(plan_vietnamese_query("Biểu đồ CPI tháng 8 ghi nhận bao nhiêu?").intent, "ocr_specific")
        self.assertEqual(plan_vietnamese_query("Thủ đô của Pháp là gì?").intent, "single_source_factual")

    def test_selector_prunes_single_distractor_and_protects_multi_source(self) -> None:
        p_single = plan_vietnamese_query("Chỉ số CPI tháng 8 là bao nhiêu?")
        c1 = CandidateEvidence(
            "c1", "a1", ocr_text="Chỉ số CPI tháng 8 tăng 0,45%", rerank_score=0.95, fused_score=0.92
        )
        c2 = CandidateEvidence("c2", "a2", ocr_text="bóng đá world cup", rerank_score=0.05, fused_score=0.10)
        res_s = select_budgeted_evidence(p_single, [c1, c2], max_images=3, use_rerank_pruning=True)
        self.assertEqual([c.evidence_id for c in res_s.selected], ["c1"])
        self.assertEqual(res_s.dropped_low_score, ["c2"])

        p_multi = plan_vietnamese_query("So sánh xuất khẩu Australia và vốn đầu tư từ Nhật Bản?")
        m1 = CandidateEvidence("m1", "a1", ocr_text="xuất khẩu Australia 356 tỷ", rerank_score=0.90, fused_score=0.85)
        m2 = CandidateEvidence("m2", "a2", ocr_text="bài viết khác", rerank_score=0.40, fused_score=0.45)
        m3 = CandidateEvidence(
            "m3", "a3", ocr_text="vốn đầu tư Nhật Bản 1,8 tỷ USD", rerank_score=0.70, fused_score=0.68
        )
        res_m = select_budgeted_evidence(p_multi, [m1, m2, m3], max_images=2, use_rerank_pruning=True)
        self.assertEqual({c.evidence_id for c in res_m.selected}, {"m1", "m3"})

    def test_adaptive_rag_bounded_single_round_and_grounding(self) -> None:
        plan = plan_vietnamese_query("So sánh xuất khẩu Australia và vốn đầu tư từ Nhật Bản?")
        calls: list[int] = []

        def retrieve(_p: Any, pool: int) -> list[CandidateEvidence]:
            calls.append(pool)
            if pool <= 10:
                return [
                    CandidateEvidence(
                        "m1", "a1", ocr_text="xuất khẩu Australia 356 tỷ", rerank_score=0.8, fused_score=0.8
                    )
                ]
            return [
                CandidateEvidence("m1", "a1", ocr_text="xuất khẩu Australia 356 tỷ", rerank_score=0.8, fused_score=0.8),
                CandidateEvidence(
                    "m2", "a2", ocr_text="vốn đầu tư Nhật Bản 1,8 tỷ", rerank_score=0.85, fused_score=0.85
                ),
            ]

        ans, cited, sel, trace, extra = execute_adaptive_rag_cycle(
            plan,
            retrieve_fn=retrieve,
            rerank_fn=lambda _p, cs: (cs, None, {"rerank_used": True}),
            select_fn=lambda p, cs: select_budgeted_evidence(p, cs, max_images=3),
            generate_fn=lambda _p, _s: ("xuất khẩu Australia 356 tỷ", ["m1"], {"status": "answered"}),
            max_corrective_rounds=1,
            candidate_pool_size=10,
            corrective_pool_size=20,
        )
        self.assertEqual(calls, [10, 20])
        self.assertEqual(trace.corrective_rounds, 1)
        self.assertEqual(trace.vlm_calls, 1)
        self.assertEqual(len(sel.selected), 2)
        self.assertIn("TARGETED_RETRIEVAL", trace.state_path)
        self.assertTrue(extra["grounding"].citation_id_valid)
        self.assertEqual(extra["grounding"].semantic_claim_support_status, "unannotated_not_evaluated")
        self.assertEqual(ans, "xuất khẩu Australia 356 tỷ")
        self.assertEqual(cited, ["m1"])
        self.assertEqual(try_grounded_arithmetic("sum", [(10.0, "tỷ"), (5.5, "tỷ")]), (15.5, "tỷ"))
        self.assertEqual(try_grounded_arithmetic("sum", [(10.0, "tỷ"), (5.5, "triệu")]), (None, "unit_mismatch"))
        ev = [CandidateEvidence("ev_0", "a1", asr_text="giá vàng ngày 5/3 đạt 66,5", start_ms=1000, end_ms=5000)]
        rep = evaluate_claim_grounding("giá vàng 66,5", ["ev_0"], ev, temporal_target_ms=(3000, 4000))
        self.assertTrue(rep.citation_id_valid)
        self.assertTrue(rep.temporal_grounding_valid)
        self.assertEqual(assess_evidence_sufficiency(plan, select_budgeted_evidence(plan, [])).status, "insufficient")

    def test_stage_a_helper_and_grounding_bridge(self) -> None:
        items = [{"question_id": "q1", "kind": "single", "question": "giá vàng 66,5", "image_paths": ["d3"]}]
        ocr = {"d1": "thời tiết hà nội", "d2": "bóng đá", "d3": "giá vàng ngày 5/3 là 66,5"}
        stub = _StubVLReranker(lambda _q, c: 0.99 if "66,5" in c.ocr_text else 0.01)
        s0, _ = evaluate_stage_a_variant(items, ocr, variant="R0")
        s2, _ = evaluate_stage_a_variant(items, ocr, variant="R2", adapter=stub)
        self.assertEqual(s0["overall"]["r3"], 1.0)
        self.assertEqual(s2["overall"]["sel_rec"], 1.0)
        self.assertEqual(score_ranking_item(["d3", "d1"], ["d3"], {"d3"})["ndcg10"], 1.0)
        ev_items = [EvidenceItem("ev_0", "a1", media_type="image", ocr_text="giá vàng 66,5")]
        bridge = audit_response_grounding("giá vàng 66,5", ["ev_0"], ev_items)
        self.assertTrue(bridge["citation_id_valid"])
        self.assertEqual(bridge["semantic_claim_support_status"], "unannotated_not_evaluated")

    def _mock_remote(self, fail: bool) -> Any:
        import httpx
        from fastapi.testclient import TestClient

        from src.vietmedia.serving.app import create_serving_app
        from src.vietmedia.serving.client import RemoteAIRuntime
        from src.vietmedia.serving.runtime import ServingSettings

        cfg = ServingSettings(ai_service_token="tok", ai_service_url="http://ai.local", ai_verify_adapter_files=False)

        class _FakeRT:
            def __init__(self) -> None:
                from src.vietmedia.config import RuntimePolicy, compute_active_generation

                self.lock_spec = ReleaseLock.from_file(cfg.release_lock_path)
                self.runtime_policy = (
                    RuntimePolicy.from_file(cfg.runtime_policy_path) if cfg.runtime_policy_path else None
                )
                self.active_generation = compute_active_generation(self.lock_spec, self.runtime_policy)

            def rerank_candidates(self, **kw: Any) -> Any:
                if fail:
                    raise RuntimeError("reranker_unavailable:down")
                cands = kw["candidates"]
                return [(c, 0.9 - i * 0.1, 0.9 - i * 0.1) for i, c in enumerate(cands)], None, {"rerank_used": True}

            def ready(self) -> Any:
                return True, {"status": "ok"}

        tc = TestClient(create_serving_app(cfg, runtime=_FakeRT()))

        def _dispatch(req: httpx.Request) -> httpx.Response:
            res = tc.request(req.method, req.url.path, headers=dict(req.headers), content=req.content)
            return httpx.Response(res.status_code, json=res.json())

        client = httpx.Client(
            base_url="http://ai.local",
            headers={"X-Internal-Token": "tok"},
            transport=httpx.MockTransport(_dispatch),
        )
        return tc, RemoteAIRuntime(cfg, http_client=client)

    def test_remote_rerank_endpoint_and_fail_closed(self) -> None:
        tc_ok, remote_ok = self._mock_remote(fail=False)
        unauth = tc_ok.post(
            "/internal/rerank", json={"query_vi": "q", "candidates": [{"evidence_id": "e1", "asset_id": "a1"}]}
        )
        self.assertEqual(unauth.status_code, 401)
        img_cand = RerankerCandidate("e1", "a1", ocr_text="66,5", image=Image.new("RGB", (32, 32)))
        rows, fb, meta = remote_ok.rerank_candidates(query_vi="q", candidates=[img_cand])
        self.assertIsNone(fb)
        self.assertTrue(meta["rerank_used"])
        self.assertEqual(rows[0][0].evidence_id, "e1")
        _tc_fail, remote_fail = self._mock_remote(fail=True)
        with self.assertRaises(RuntimeError):
            remote_fail.rerank_candidates(query_vi="q", candidates=[RerankerCandidate("e1", "a1", ocr_text="66,5")])

    def test_t4_residency_swap_and_evidence_refs_contract(self) -> None:
        from pydantic import ValidationError

        from apps.api.schemas import QARequest
        from src.vietmedia.serving.residency import ModelResidencyManager, ModelSlotSpec

        evicted: list[str] = []
        rm = ModelResidencyManager(budget_mb=14500)
        rm.acquire(ModelSlotSpec("qa_qwen3_vl", "evictable", 13420), lambda: evicted.append("qa"))
        rm.acquire(ModelSlotSpec("reranker_vl_2b", "evictable", 10500), lambda: evicted.append("rk"))
        self.assertEqual(evicted, ["qa"])
        self.assertEqual(rm.resident_models(), ["reranker_vl_2b"])
        rm.acquire(ModelSlotSpec("qa_qwen3_vl", "evictable", 13420), lambda: evicted.append("qa2"))
        self.assertEqual(evicted, ["qa", "rk"])
        req = QARequest(
            workspace_id="w1",
            question="giá vàng?",
            evidence_refs=[
                {"asset_id": "a1", "segment_id": "s1", "start_ms": 1000, "end_ms": 3000, "bbox": [0.1, 0.2, 0.8, 0.9]}
            ],
        )
        assert req.evidence_refs is not None
        self.assertEqual(req.evidence_refs[0].segment_id, "s1")
        with self.assertRaises(ValidationError):
            QARequest(
                workspace_id="w1", question="x", evidence_refs=[{"asset_id": "a1", "start_ms": 5000, "end_ms": 1000}]
            )
        with self.assertRaises(ValidationError):
            QARequest(workspace_id="w1", question="x", evidence_refs=[{"asset_id": "a1", "bbox": [0.8, 0.2, 0.1, 0.9]}])


if __name__ == "__main__":
    unittest.main()
