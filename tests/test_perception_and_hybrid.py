import unittest
from pathlib import Path

import numpy as np

from src.vietmedia.perception import (
    VietnameseASRAdapter,
    detect_shot_boundaries,
    select_adaptive_keyframes,
)
from src.vietmedia.retrieval import (
    VietnameseBM25Index,
    deduplicate_by_parent_asset,
    route_query,
    rrf_fuse_rankings,
    tokenize_vi,
)


class PerceptionAndHybridTests(unittest.TestCase):
    def test_shot_detection_and_adaptive_keyframes(self):
        dark = np.zeros((32, 32, 3), dtype=np.uint8)
        bright = np.full((32, 32, 3), 240, dtype=np.uint8)
        frames = [dark, dark, bright, bright, bright]
        boundaries = detect_shot_boundaries(frames, threshold=0.5)
        self.assertEqual(boundaries, [0, 2])
        segs = select_adaptive_keyframes(frames, fps=2.0, clip_id="c1", threshold=0.5, max_keyframes=4)
        self.assertEqual(len(segs), 2)
        self.assertEqual(segs[0].start_ms, 0)
        self.assertEqual(segs[1].start_ms, 1000)

    def test_asr_handles_no_audio_stream_explicitly(self):
        res = VietnameseASRAdapter().transcribe(Path("nonexistent.wav"), has_audio_stream=False)
        self.assertEqual(res["status"], "no_audio_stream")
        self.assertEqual(res["text"], "")

    def test_vietnamese_bm25_preserves_diacritics(self):
        self.assertIn("phở", tokenize_vi("Phở bò Hà Nội"))
        self.assertNotIn("phó", tokenize_vi("Phở bò Hà Nội"))
        idx = VietnameseBM25Index(
            doc_ids=["d_pho", "d_pho_sec", "d_tea"],
            texts=["ăn phở bò tái lăn", "phó giám đốc công ty", "uống trà sữa trân châu"],
        )
        hits = idx.search("phở bò", top_k=2)
        self.assertEqual(hits[0][0], "d_pho")
        # Inverted index returns only matching documents with positive scores.
        self.assertEqual(len(hits), 1)

    def test_parent_asset_deduplication(self):
        ranked = [("clip1::seg0", 0.9), ("clip1::seg1", 0.7), ("clip2::seg0", 0.85)]
        parent_map = {"clip1::seg0": "clip1", "clip1::seg1": "clip1", "clip2::seg0": "clip2"}
        dedup = deduplicate_by_parent_asset(ranked, parent_map, top_k=2)
        self.assertEqual(dedup, [("clip1", 0.9), ("clip2", 0.85)])

    def test_rrf_fusion_and_query_routing(self):
        fused = rrf_fuse_rankings([["a", "b", "c"], ["b", "a", "d"]], k=60, top_n=2)
        self.assertEqual({x[0] for x in fused}, {"a", "b"})
        self.assertEqual(route_query("Tìm ảnh giống ảnh này", has_query_image=True), "image_to_media")
        self.assertEqual(route_query("Tổng doanh thu là bao nhiêu?"), "grounded_qa")
        self.assertEqual(route_query("tìm đoạn người đang nấu ăn"), "video_search")
        self.assertEqual(route_query("con mèo trắng trên ghế"), "image_search")


if __name__ == "__main__":
    unittest.main()
