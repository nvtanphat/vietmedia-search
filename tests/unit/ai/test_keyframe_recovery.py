"""Unit & regression tests for G3 Option C grounding recovery, dynamic resolution, OCR context, and real video timestamps."""

from __future__ import annotations

import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from src.vietmedia.grounding import EvidenceItem
from src.vietmedia.perception import (
    VietnameseASRAdapter,
    format_ocr_context,
    select_adaptive_keyframes,
)
from src.vietmedia.qa.contracts import wrap_direct_answer_as_grounded_response
from src.vietmedia.qa.preprocessing import allocate_dynamic_image_sizes


class G3RecoveryAndPerceptionTests(unittest.TestCase):
    def test_option_c_wraps_direct_answer_without_fabricating_semantic_grounding(self):
        ev = [
            EvidenceItem(evidence_id="ev_0", source_image_id="images/1.jpg", media_type="image"),
            EvidenceItem(evidence_id="ev_1", source_image_id="images/2.jpg", media_type="image"),
        ]
        resp = wrap_direct_answer_as_grounded_response("25,5%", ev, qa_mode="QA-S", latency_ms=123.4)
        self.assertEqual(resp.status, "answered")
        self.assertEqual(resp.answer_vi, "25,5%")
        self.assertIsNone(resp.validation_error)
        self.assertEqual(resp.cited_evidence_ids, ["ev_0", "ev_1"])
        self.assertEqual(resp.claims[0].kind, "answer_level_source_scope")
        self.assertEqual(resp.grounding_audit.semantic_claim_support_status, "unannotated_not_evaluated")
        self.assertTrue(resp.grounding_audit.citation_reference_valid)
        self.assertTrue(resp.grounding_audit.citation_complete)

    def test_option_c_refuses_empty_answer_or_missing_evidence(self):
        ev = [EvidenceItem(evidence_id="ev_0", source_image_id="images/1.jpg", media_type="image")]
        empty_resp = wrap_direct_answer_as_grounded_response("   ", ev)
        self.assertEqual(empty_resp.status, "insufficient_evidence")
        no_ev_resp = wrap_direct_answer_as_grounded_response("42", [])
        self.assertEqual(no_ev_resp.status, "insufficient_evidence")

    def test_dynamic_image_size_allocation_preserves_aspect_and_patch_grid(self):
        single = allocate_dynamic_image_sizes([(1200, 2517)], total_pixel_budget=1_200_000)
        self.assertEqual(len(single), 1)
        w, h = single[0]
        # Qwen3-VL rev 0c351dd0: patch_size=16 * spatial_merge_size=2 = 32 (NOT 28).
        self.assertEqual(w % 32, 0)
        self.assertEqual(h % 32, 0)
        self.assertGreater(w * h, 700_000)
        self.assertLessEqual(h / w, 2.3)

        multi = allocate_dynamic_image_sizes([(1200, 2400), (1200, 2400), (1200, 2400)], total_pixel_budget=1_200_000)
        self.assertEqual(len(multi), 3)
        total_px = sum(tw * th for tw, th in multi)
        self.assertLessEqual(total_px, 1_200_000)
        for tw, th in multi:
            self.assertEqual(tw % 32, 0)
            self.assertEqual(th % 32, 0)

    def test_format_ocr_context_orders_dedups_and_preserves_vietnamese_numbers(self):
        spans = [
            {"text": "Tăng 10,5%", "confidence": 0.95, "polygon": [[10, 50], [90, 50], [90, 70], [10, 70]]},
            {"text": "Không đạt chỉ tiêu", "confidence": 0.92, "polygon": [[10, 10], [90, 10], [90, 30], [10, 30]]},
            {"text": "Tăng 10,5%", "confidence": 0.88, "polygon": [[12, 52], [90, 52], [90, 70], [12, 70]]},
            {"text": "nhiễu thấp", "confidence": 0.20, "polygon": [[10, 90], [90, 90], [90, 110], [10, 110]]},
        ]
        ctx = format_ocr_context(spans, source_image_id="images/1.jpg", min_confidence=0.5, max_chars=200)
        self.assertEqual(ctx, "[images/1.jpg] Không đạt chỉ tiêu | Tăng 10,5%")

    def test_adaptive_keyframes_uses_real_timestamps_ms(self):
        frames = [np.zeros((16, 16, 3), dtype=np.uint8), np.full((16, 16, 3), 255, dtype=np.uint8)]
        segs = select_adaptive_keyframes(frames, clip_id="c1", threshold=0.5, timestamps_ms=[0, 2500])
        self.assertEqual(len(segs), 2)
        self.assertEqual(segs[0].start_ms, 0)
        self.assertEqual(segs[0].end_ms, 2500)
        self.assertEqual(segs[1].start_ms, 2500)
        self.assertEqual(segs[1].keyframe_timestamps_ms, [2500])

    def test_asr_auto_detects_no_audio_stream(self):
        asr = VietnameseASRAdapter()
        with patch("src.vietmedia.perception.ocr_asr.detect_audio_stream", return_value=False):
            res = asr.transcribe(Path("dummy.avi"))
        self.assertEqual(res["status"], "no_audio_stream")

    def test_qa_config_and_release_lock_enforce_e2_dynamic_resolution_parity(self):
        from src.vietmedia.config import ReleaseLock

        lock = ReleaseLock.from_file(Path("configs/releases/release_lock.json"))
        lock.validate(require_locked=True)
        self.assertTrue(lock.qa.dynamic_resolution)
        self.assertEqual(lock.qa.total_pixel_budget, 1_200_000)
        self.assertEqual(lock.qa.patch_multiple, 28)
        self.assertEqual(lock.qa.response_strategy, "option_c_direct_wrapper")
        self.assertNotEqual(lock.qa.model_revision, "main")
        self.assertNotEqual(lock.qa.processor_revision, "main")
        self.assertNotEqual(lock.retrieval.model_revision, "main")


if __name__ == "__main__":
    unittest.main()
