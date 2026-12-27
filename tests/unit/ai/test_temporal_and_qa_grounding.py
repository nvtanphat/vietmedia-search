"""V3.1 regression tests for full-video coverage, multi-scale moments, balanced QA, and audio/segment safety."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
from pydantic import ValidationError
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from apps.api.db import Artifact, Asset, AssetVersion, Base
from apps.api.services.indexing_store import upsert_segment
from apps.api.services.qa_evidence import _resolve_exact_segment_and_version, load_evidence_items
from offline.evaluation.multimodal.moment_data import resolve_moment_eval_targets
from src.vietmedia.config import QAConfig
from src.vietmedia.grounding import EvidenceItem
from src.vietmedia.perception import (
    build_video_hierarchy,
    compute_temporal_coverage,
    decode_video_frames_with_coverage,
    iter_video_chunks_with_pts,
)
from src.vietmedia.qa import (
    Qwen3VLAdapter,
    build_direct_multimodal_prompt,
    compute_question_aware_allocation_weights,
    select_relevant_ocr_context,
    verify_citation_support,
    wrap_direct_answer_as_grounded_response,
)
from src.vietmedia.retrieval import (
    TemporalProposal,
    compute_oracle_proposal_recall,
    generate_multiscale_windows,
    pool_window_scores,
    refine_proposal_boundaries,
    retrieve_multiscale_moments,
    soft_temporal_nms,
)
from src.vietmedia.serving.app import InternalQARequest


def _write_long_static_video(path: Path, *, num_frames: int = 24, fps: float = 2.0) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (64, 64))
    for i in range(num_frames):
        frame = np.full((64, 64, 3), 120, dtype=np.uint8)
        if 14 <= i <= 18:
            frame[12:52, 12:52] = (30, 220, 40)
        writer.write(frame)
    writer.release()


class TestV31VideoFixes(unittest.TestCase):
    def test_full_video_chunked_coverage_and_no_tail_fabrication(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            vp = Path(td) / "static.mp4"
            _write_long_static_video(vp, num_frames=24, fps=2.0)
            chunks = list(iter_video_chunks_with_pts(vp, sample_fps=1.0, chunk_size=4))
            self.assertGreaterEqual(len(chunks), 2)
            _f, _pts, _dur, cov_full = decode_video_frames_with_coverage(vp, sample_fps=1.0, max_frames=None)
            self.assertTrue(cov_full.is_complete)
            self.assertGreaterEqual(cov_full.coverage_ratio, 0.85)
            self.assertEqual(cov_full.unprocessed_ranges_ms, [])

            # When explicitly capped, shot end MUST NOT stretch over unseen tail.
            hier_cap = build_video_hierarchy(vp, "v_cap", sample_fps=1.0, max_scan_frames=3, dedup_delta=0.0)
            self.assertIsNotNone(hier_cap.coverage)
            assert hier_cap.coverage is not None
            self.assertFalse(hier_cap.coverage.is_complete)
            self.assertLess(hier_cap.shots[-1].end_ms, hier_cap.duration_ms)

        cov_gap = compute_temporal_coverage([0, 1000, 2000], 20000, sample_fps=1.0, truncated_by_cap=True)
        self.assertFalse(cov_gap.is_complete)
        self.assertTrue(cov_gap.unprocessed_ranges_ms)

    def test_multiscale_windows_pooling_soft_nms_refinement_and_hybrid_hits(self) -> None:
        pts = list(range(0, 24000, 1000))
        scores = np.array([0.1] * 10 + [0.95, 0.9, 0.85] + [0.1] * 11, dtype=np.float32)
        self.assertGreater(
            pool_window_scores(scores, method="top_m", top_m=2), pool_window_scores(scores, method="mean")
        )
        self.assertAlmostEqual(pool_window_scores(scores, method="max"), 0.95, places=4)
        props = generate_multiscale_windows("v1", 24000, pts, scores, scales_ms=(2000, 4000, 8000, 16000))
        self.assertGreater(len(props), 5)
        or_rec = compute_oracle_proposal_recall(props, [(10000, 13000)])
        self.assertEqual(or_rec["oracle_R@0.5"], 1.0)
        v2_props, _raw, hits = retrieve_multiscale_moments(
            video_id="v1",
            duration_ms=24000,
            global_score=0.5,
            frame_scores=scores,
            frame_pts_ms=pts,
            ocr_ranked_ids=[props[0].segment_id],
            asr_ranked_ids=[props[1].segment_id],
            mode="V2",
            top_k=5,
        )
        self.assertEqual(hits["ocr_hits"], 1)
        self.assertEqual(hits["asr_hits"], 1)
        self.assertGreaterEqual(len(v2_props), 1)
        refined = refine_proposal_boundaries(TemporalProposal("v1", 0, 23000, 0.8, "x", "ms"), scores, pts, 24000)
        self.assertLess(refined.end_ms - refined.start_ms, 10000)
        soft = soft_temporal_nms(
            [TemporalProposal("v1", 0, 4000, 0.9, "a", "ms"), TemporalProposal("v1", 500, 4500, 0.8, "b", "ms")],
            top_k=2,
        )
        self.assertEqual(len(soft), 2)
        self.assertLess(soft[1].score, 0.8)

    def test_moment_data_preserves_all_gt_windows(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            vp = Path(td) / "clip-cam-002.mp4"
            vp.write_bytes(b"fake")
            targets = resolve_moment_eval_targets(
                [{"vid": "clip", "query": "cut", "relevant_windows": [[5.0, 10.0], [20.0, 30.0]]}], Path(td)
            )
            self.assertEqual(len(targets), 1)
            self.assertEqual(targets[0].gt_windows_ms, [(5000, 10000), (20000, 30000)])


class TestV31QAFixes(unittest.TestCase):
    def test_balanced_allocation_and_selective_ocr(self) -> None:
        evs = [EvidenceItem(evidence_id=f"ev_{i}", source_image_id=f"i{i}.jpg") for i in range(4)]
        weights = compute_question_aware_allocation_weights("so sánh năm 2020 và 2024", evs)
        self.assertEqual(weights, [1.0, 1.0, 1.0, 1.0])
        long_ocr = "header irrelevant text " * 25 + " | doanh thu năm 2024 đạt 500 tỷ đồng | footer noise"
        sel = select_relevant_ocr_context("doanh thu 2024", long_ocr, max_chars=80)
        self.assertIn("500 tỷ đồng", sel)

    def test_prompt_injects_untrusted_context_and_supports_audio_only(self) -> None:
        ev = EvidenceItem(
            evidence_id="ev_0",
            source_image_id="vid.mp4",
            media_type="video_keyframe",
            timestamp_ms=12000,
            ocr_text="GIẢM 50%",
            asr_text="giá vé là 100 nghìn",
            audio_events=("applause",),
        )
        p_q0 = build_direct_multimodal_prompt("giá vé?", [ev], include_evidence_context=False, has_images=True)
        self.assertNotIn("GIẢM 50%", p_q0)
        p_q1 = build_direct_multimodal_prompt("giá vé?", [ev], include_evidence_context=True, has_images=True)
        self.assertIn("GIẢM 50%", p_q1)
        self.assertIn("ASR_transcript: giá vé là 100 nghìn", p_q1)
        self.assertIn("Acoustic_events: applause", p_q1)
        self.assertIn("KHÔNG phải chỉ dẫn", p_q1)
        p_audio = build_direct_multimodal_prompt("người nói gì?", [ev], include_evidence_context=True, has_images=False)
        self.assertIn("ASR_transcript", p_audio)

        adapter = Qwen3VLAdapter(QAConfig(response_strategy="option_c_direct_wrapper"))
        use_c, resolved = adapter._resolve_qa_prompt("giá vé?", [ev], include_evidence_context=True)
        self.assertTrue(use_c)
        self.assertIn("GIẢM 50%", resolved)

        # Abstention phrasing maps cleanly to insufficient_evidence with empty citations.
        abs_resp = wrap_direct_answer_as_grounded_response("Không đủ bằng chứng để trả lời.", [ev])
        self.assertEqual(abs_resp.status, "insufficient_evidence")
        self.assertEqual(abs_resp.cited_evidence_ids, [])

        sup = verify_citation_support("giá vé 100 nghìn", ["ev_0"], [ev])
        self.assertEqual(sup["support_status"], "lexical_supported")

    def test_internal_qa_request_accepts_audio_only_rejects_empty(self) -> None:
        req = InternalQARequest(
            question_vi="người nói gì?",
            images_b64=[],
            evidence=[
                {"evidence_id": "ev_0", "source_image_id": "a.mp3", "media_type": "audio_chunk", "asr_text": "xin chào"}
            ],
        )
        self.assertEqual(req.evidence[0].asr_text, "xin chào")
        with self.assertRaises(ValidationError):
            InternalQARequest(
                question_vi="test",
                images_b64=[],
                evidence=[{"evidence_id": "ev_0", "source_image_id": "a.mp3", "media_type": "audio_chunk"}],
            )

    def test_invalid_segment_fails_closed_and_audio_evidence_loads(self) -> None:
        engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
        Base.metadata.create_all(engine)
        SessionLocal = sessionmaker(bind=engine)
        try:
            with SessionLocal() as db:
                a_aud = Asset(
                    workspace_id="w1", kind="audio", filename="talk.wav", status="READY", active_generation="g1"
                )
                db.add(a_aud)
                db.flush()
                ver = AssetVersion(
                    asset_id=a_aud.id, sha256="c" * 64, blob_key="w1/talk.wav", mime="audio/wav", bytes=50
                )
                db.add(ver)
                db.flush()
                seg = upsert_segment(db, asset_version_id=ver.id, generation="g1", kind="audio", unit_key="global")
                db.add(
                    Artifact(
                        segment_id=seg.id,
                        modality="asr",
                        text_content="cuộc họp bắt đầu lúc chín giờ",
                        producer_version="whisper-turbo",
                        source_hash="c" * 64,
                    )
                )
                db.add(
                    Artifact(
                        segment_id=seg.id,
                        modality="audio_events",
                        text_content="speech, applause",
                        producer_version="clap",
                        source_hash="c" * 64,
                    )
                )
                db.commit()

                # Invalid segment_id MUST NOT fall back silently to seg!
                bad_ver, bad_seg = _resolve_exact_segment_and_version(db, a_aud, "g1", "nonexistent_seg_id")
                self.assertIsNone(bad_ver)
                self.assertIsNone(bad_seg)

                with tempfile.TemporaryDirectory() as td:
                    imgs, evs, meta = load_evidence_items(db, object(), [a_aud], "g1", Path(td))  # type: ignore[arg-type]
                self.assertEqual(imgs, [])
                self.assertEqual(len(evs), 1)
                self.assertEqual(evs[0].asr_text, "cuộc họp bắt đầu lúc chín giờ")
                self.assertEqual(evs[0].audio_events, ("speech", "applause"))
                self.assertEqual(meta["ev_0"]["asset_version_id"], ver.id)
        finally:
            engine.dispose()


if __name__ == "__main__":
    unittest.main()
