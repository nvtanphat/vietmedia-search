"""Unit tests for V3-5 QA grounding, V3-6 router/fusion, V3-7 residency, and V3 candidate manifests."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from src.vietmedia.config import ReleaseLock, RuntimePolicy, compute_active_generation
from src.vietmedia.grounding import EvidenceItem
from src.vietmedia.qa import (
    build_grounded_qa_prompt,
    build_multimodal_qa_context,
    compute_question_aware_allocation_weights,
    select_grounded_citations,
    wrap_direct_answer_as_grounded_response,
)
from src.vietmedia.retrieval import fuse_multimodal_rankings, route_multimodal_query
from src.vietmedia.serving import ModelResidencyManager, ModelSlotSpec

REPO_ROOT = Path(__file__).resolve().parents[3]


class TestV3QAGrounding(unittest.TestCase):
    def _sample_evidence(self) -> list[EvidenceItem]:
        return [
            EvidenceItem(
                evidence_id="ev_0",
                source_image_id="asset_1",
                media_type="image",
                ocr_text="Doanh thu năm 2024 đạt 150 tỷ đồng",
                bbox=(0.1, 0.2, 0.8, 0.7),
            ),
            EvidenceItem(
                evidence_id="ev_1",
                source_image_id="asset_2",
                media_type="video_keyframe",
                timestamp_ms=12000,
                end_timestamp_ms=18000,
                asr_text="Người phát biểu nói về thời tiết Hà Nội",
                audio_events=("applause",),
            ),
            EvidenceItem(
                evidence_id="ev_2",
                source_image_id="asset_3",
                media_type="image",
                ocr_text="Bản đồ du lịch Đà Nẵng",
            ),
        ]

    def test_allocation_weights_favor_question_matching_evidence(self) -> None:
        ev = self._sample_evidence()
        weights = compute_question_aware_allocation_weights(
            "Doanh thu năm 2024 là bao nhiêu?", ev, retrieval_scores=[1.0, 1.0, 1.0]
        )
        self.assertEqual(len(weights), 3)
        self.assertGreater(weights[0], weights[2])
        self.assertTrue(all(w > 0 for w in weights))

    def test_selective_citations_avoid_dumping_all_images(self) -> None:
        ev = self._sample_evidence()
        cited = select_grounded_citations("150 tỷ đồng", "Doanh thu năm 2024 là bao nhiêu?", ev)
        self.assertEqual(cited, ["ev_0"])
        self.assertLess(len(cited), len(ev))

    def test_selective_citations_no_unconditional_ev0_fallback_multi(self) -> None:
        ev = [EvidenceItem(evidence_id=f"ev_{i}", source_image_id=f"a{i}", media_type="image") for i in range(4)]
        self.assertEqual(select_grounded_citations("màu xanh", "Áo màu gì?", ev), [])
        self.assertEqual(select_grounded_citations("màu xanh", "Áo màu gì?", ev[:1]), ["ev_0"])
        self.assertEqual(select_grounded_citations("màu xanh", "Áo màu gì?", ev, allow_visual_fallback=True), ["ev_0"])

    def test_multimodal_context_and_prompt_include_asr_bbox_timestamps(self) -> None:
        ev = self._sample_evidence()
        ctx = build_multimodal_qa_context(ev)
        self.assertIn("bbox=[0.10,0.20,0.80,0.70]", ctx)
        self.assertIn("t=12000..18000ms", ctx)
        self.assertIn("ASR_transcript: Người phát biểu nói về thời tiết Hà Nội", ctx)
        self.assertIn("Acoustic_events: applause", ctx)
        prompt = build_grounded_qa_prompt("Doanh thu?", ev)
        self.assertIn("ev_0", prompt)
        self.assertIn("Doanh thu?", prompt)

    def test_wrap_direct_answer_selective_citations(self) -> None:
        ev = self._sample_evidence()
        resp = wrap_direct_answer_as_grounded_response(
            "150 tỷ đồng",
            ev,
            question_vi="Doanh thu năm 2024 là bao nhiêu?",
            use_selective_citations=True,
        )
        self.assertEqual(resp.status, "answered")
        self.assertEqual(resp.cited_evidence_ids, ["ev_0"])


class TestV3RouterAndFusion(unittest.TestCase):
    def test_route_multimodal_query_six_intents(self) -> None:
        r_i2m = route_multimodal_query("", has_query_image=True)
        self.assertEqual(r_i2m.intent, "image_to_media")
        self.assertEqual(r_i2m.branches, ("visual_vi",))

        r_i2m_txt = route_multimodal_query("bảng giá", has_query_image=True)
        self.assertEqual(r_i2m_txt.intent, "image_to_media")
        self.assertIn("ocr_bm25", r_i2m_txt.branches)

        r_aud = route_multimodal_query("tiếng mưa rơi")
        self.assertEqual(r_aud.intent, "acoustic_search")
        self.assertIn("audio_clap", r_aud.branches)

        r_sp = route_multimodal_query("phỏng vấn nói về AI")
        self.assertEqual(r_sp.intent, "speech_search")
        self.assertIn("asr_bm25", r_sp.branches)

        r_vid = route_multimodal_query("cảnh đang chạy xe", target_kind="video")
        self.assertEqual(r_vid.intent, "video_moment")
        self.assertEqual(set(r_vid.branches), {"visual_vi", "asr_bm25", "ocr_bm25"})

        r_txt = route_multimodal_query("biểu đồ doanh thu 2024")
        self.assertEqual(r_txt.intent, "text_heavy_image")
        self.assertGreater(r_txt.branch_weights["ocr_bm25"], r_txt.branch_weights["visual_vi"])

        r_gen = route_multimodal_query("hoàng hôn trên biển")
        self.assertEqual(r_gen.intent, "general_visual")

    def test_rank_space_fusion_methods(self) -> None:
        rankings = {"visual_vi": ["d1", "d2", "d3"], "ocr_bm25": ["d2", "d4", "d1"]}
        rrf = fuse_multimodal_rankings(rankings, method="rrf", top_k=3)
        self.assertEqual([d for d, _ in rrf[:2]], ["d2", "d1"])
        wrrf = fuse_multimodal_rankings(
            rankings, method="weighted_rrf", branch_weights={"visual_vi": 0.2, "ocr_bm25": 2.0}, top_k=3
        )
        self.assertEqual(wrrf[0][0], "d2")
        adaptive = fuse_multimodal_rankings(
            {"visual_vi": ["d1"], "ocr_bm25": []},
            method="query_adaptive",
            branch_weights={"visual_vi": 0.5, "ocr_bm25": 1.5},
            top_k=3,
        )
        self.assertEqual(adaptive[0][0], "d1")
        with self.assertRaises(ValueError):
            fuse_multimodal_rankings(rankings, method="raw_cosine_sum")


class TestV3ResidencyAndManifests(unittest.TestCase):
    def test_residency_evicts_lru_evictable_and_protects_pinned(self) -> None:
        unloaded: list[str] = []
        cleanups = 0

        def cleanup() -> None:
            nonlocal cleanups
            cleanups += 1

        mgr = ModelResidencyManager(budget_mb=10000, cleanup_fn=cleanup)
        mgr.acquire(ModelSlotSpec("qwen_qlora", "pinned", 5500), lambda: unloaded.append("qwen_qlora"))
        mgr.acquire(ModelSlotSpec("whisper", "evictable", 3000), lambda: unloaded.append("whisper"))
        mgr.acquire(ModelSlotSpec("clap", "evictable", 1500), lambda: unloaded.append("clap"))
        mgr.touch("whisper")  # clap becomes LRU
        evicted = mgr.acquire(ModelSlotSpec("siglip2", "pinned", 1200), lambda: unloaded.append("siglip2"))
        self.assertEqual(evicted, ["clap"])
        self.assertEqual(unloaded, ["clap"])
        self.assertGreaterEqual(cleanups, 1)
        with self.assertRaises(RuntimeError):
            mgr.acquire(ModelSlotSpec("huge", "pinned", 9000), lambda: unloaded.append("huge"))

    def test_candidate_manifests_validate_cleanly(self) -> None:
        lock_path = REPO_ROOT / "configs" / "releases" / "release_lock.json"
        v2_rp_path = REPO_ROOT / "configs" / "releases" / "runtime_policy.json"
        cand_lock_path = REPO_ROOT / "configs" / "releases" / "release_lock_unified_candidate.json"
        cand_rp_path = REPO_ROOT / "configs" / "releases" / "runtime_policy_unified_candidate.json"

        lock = ReleaseLock.from_file(lock_path)
        cand_lock_obj = ReleaseLock.from_file(cand_lock_path)
        v2_rp = RuntimePolicy.from_file(v2_rp_path)
        cand_rp = RuntimePolicy.from_file(cand_rp_path)
        v2_rp.validate(release_lock=lock)
        cand_rp.validate(release_lock=cand_lock_obj)
        self.assertNotEqual(
            compute_active_generation(lock, v2_rp),
            compute_active_generation(cand_lock_obj, cand_rp),
        )
        self.assertTrue(cand_rp.selective.enabled)
        self.assertTrue(cand_rp.reranker.enabled)
        cand_lock = json.loads(cand_lock_path.read_text(encoding="utf-8"))
        self.assertEqual(cand_lock["status"], "candidate")

    def test_esc50_vietnamese_prompts_and_openviic_dict_loader(self) -> None:
        import tempfile

        from offline.evaluation.multimodal.audio_prompts import ESC50_VI_QUERIES, get_esc50_vi_query
        from offline.evaluation.multimodal.image_ablation import load_openviic_split

        self.assertEqual(len(ESC50_VI_QUERIES), 50)
        self.assertEqual(get_esc50_vi_query("dog"), "tiếng chó sủa")
        self.assertEqual(get_esc50_vi_query("rain"), "tiếng mưa rơi")
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            img = root / "001.jpg"
            img.write_bytes(b"jpg")
            (root / "dev.json").write_text(
                json.dumps({"001.jpg": {"captions": ["con mèo", "mèo trắng"]}}, ensure_ascii=False),
                encoding="utf-8",
            )
            dids, paths, qs, t2i, i2t = load_openviic_split(root, "dev", {"001.jpg": img}, 10)
            self.assertEqual(dids, ["001.jpg"])
            self.assertEqual(len(paths), 1)
            self.assertEqual(len(qs), 2)
            self.assertEqual(t2i["q_0"], {"001.jpg"})
            self.assertEqual(i2t["001.jpg"], {"q_0", "q_1"})

    def test_cold_load_does_not_poison_scheduler_cost_model(self) -> None:
        import time

        from src.vietmedia.serving.scheduler import DeadlineScheduler, RequestCostSpec

        sched = DeadlineScheduler(policy="cost_aware_deadline", max_concurrency=1, max_queue=2)
        try:
            spec = RequestCostSpec(task_kind="qa_multi", num_images=4)
            base_pred = sched.cost_model.predict_ms(spec)
            sched.submit(lambda _ev: time.sleep(0.12), lane="qa", cost_spec=spec, timeout_s=15.0, observe_cost=False)
            self.assertEqual(sched.cost_model.predict_ms(spec), base_pred)
            sched.submit(lambda _ev: time.sleep(0.05), lane="qa", cost_spec=spec, timeout_s=15.0, observe_cost=True)
            self.assertNotEqual(sched.cost_model.predict_ms(spec), base_pred)
        finally:
            sched.shutdown()


if __name__ == "__main__":
    unittest.main()
