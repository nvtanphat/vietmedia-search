"""CPU unit tests for GATE V3-2 image regions/I2I, V3-3 video moments, and V3-4 audio modules."""

from __future__ import annotations

import base64
import io
import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np
from PIL import Image

from apps.api.schemas import SearchRequest
from offline.evaluation.multimodal.common import paired_bootstrap_ci
from src.vietmedia.perception import (
    UnifiedASRAdapter,
    build_video_hierarchy,
    clamp_normalized_bbox,
    compute_wer_cer,
    crop_normalized_bbox,
    extract_audio_wav_16k,
    generate_multiscale_regions,
    slice_audio_windows,
    translate_acoustic_query_vi_to_en,
)
from src.vietmedia.retrieval import (
    TemporalProposal,
    compose_multimodal_query_vector,
    local_temporal_aggregate,
    rank_global_and_regions,
    retrieve_video_moments,
    search_sequential_events,
    temporal_iou,
    temporal_nms,
)


def _write_synthetic_multishot_video(path: Path) -> None:
    import cv2

    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 4.0, (64, 64))
    colors = [(10, 10, 220), (10, 220, 10), (240, 240, 240)]
    for col in colors:
        frame = np.full((64, 64, 3), col, dtype=np.uint8)
        for _ in range(4):
            writer.write(frame)
    writer.release()


def _write_wav(path: Path, samples: np.ndarray, sr: int = 16000) -> None:
    pcm = (np.clip(samples, -1.0, 1.0) * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


class TestV3ImageModalities(unittest.TestCase):
    def test_regions_and_bbox_crop(self) -> None:
        img = Image.new("RGB", (400, 200), color=(20, 40, 60))
        regs = generate_multiscale_regions(img, overlap=0.15, max_regions=6, min_side=128)
        self.assertEqual(len(regs), 6)
        self.assertEqual(regs[0].unit_key, "region_q0")
        self.assertEqual(regs[-1].scale_label, "wide_left")
        tiny = Image.new("RGB", (64, 64))
        self.assertEqual(generate_multiscale_regions(tiny, min_side=128), [])
        crop = crop_normalized_bbox(img, (0.0, 0.0, 0.5, 0.5))
        self.assertEqual(crop.size, (200, 100))
        with self.assertRaises(ValueError):
            clamp_normalized_bbox((0.6, 0.2, 0.4, 0.8))

    def test_multimodal_query_vector_and_i0_to_i4(self) -> None:
        iv = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        tv = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        fused = compose_multimodal_query_vector(iv, tv, image_weight=0.7, text_weight=0.3)
        self.assertAlmostEqual(float(np.linalg.norm(fused)), 1.0, places=5)
        self.assertGreater(float(fused[0]), float(fused[1]))

        docs = ["d1", "d2"]
        g_scores = np.array([0.5, 0.6], dtype=np.float32)
        r_scores = np.array([0.95, 0.2, 0.3], dtype=np.float32)
        r_parents = ["d1", "d1", "d2"]
        r_meta = [{"unit_key": "q0", "bbox_norm": [0, 0, 0.5, 0.5]}, {"unit_key": "q1"}, {"unit_key": "q0"}]
        i0 = rank_global_and_regions(doc_ids=docs, global_scores=g_scores, mode="I0")
        i1 = rank_global_and_regions(
            doc_ids=docs,
            global_scores=g_scores,
            region_scores=r_scores,
            region_parents=r_parents,
            region_meta=r_meta,
            mode="I1",
        )
        i2 = rank_global_and_regions(
            doc_ids=docs,
            global_scores=g_scores,
            region_scores=r_scores,
            region_parents=r_parents,
            region_meta=r_meta,
            mode="I2",
        )
        i4 = rank_global_and_regions(
            doc_ids=docs,
            global_scores=g_scores,
            region_scores=r_scores,
            region_parents=r_parents,
            region_meta=r_meta,
            ocr_ranked_ids=["d1", "d2"],
            ocr_by_id={"d1": "giá vàng hôm nay", "d2": "thời tiết"},
            query_text="giá vàng",
            mode="I4",
        )
        self.assertEqual(i0[0]["doc_id"], "d2")
        self.assertEqual(i1[0]["doc_id"], "d1")
        self.assertEqual(i1[0]["winning_unit"], "q0")
        self.assertEqual(i2[0]["doc_id"], "d1")
        self.assertEqual(i4[0]["doc_id"], "d1")

    def test_search_request_allows_image_only_query(self) -> None:
        buf = io.BytesIO()
        Image.new("RGB", (8, 8)).save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        req = SearchRequest(workspace_id="ws1", query=None, query_image_b64=b64, query_bbox=[0.1, 0.1, 0.9, 0.9])
        self.assertIsNone(req.query)
        with self.assertRaises(ValueError):
            SearchRequest(workspace_id="ws1", query="   ", query_image_b64=None)


class TestV3VideoMomentModalities(unittest.TestCase):
    def test_video_hierarchy_retains_all_shots_and_moments_v0_to_v5(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            vp = Path(td) / "shots.mp4"
            _write_synthetic_multishot_video(vp)
            hier = build_video_hierarchy(vp, "clip1", sample_fps=4.0, shot_threshold=0.5, global_num_frames=4)
            self.assertEqual(len(hier.global_frames), 4)
            self.assertGreaterEqual(len(hier.shots), 2)
            self.assertGreaterEqual(len(hier.keyframes), len(hier.shots))

    def test_temporal_iou_nms_smoothing_and_sequential_dp(self) -> None:
        self.assertAlmostEqual(temporal_iou(0, 1000, 500, 1500), 1.0 / 3.0, places=4)
        props = [
            TemporalProposal("v1", 0, 2000, 0.9, "s0", "kf"),
            TemporalProposal("v1", 200, 2200, 0.8, "s1", "kf"),
            TemporalProposal("v1", 5000, 7000, 0.7, "s2", "kf"),
        ]
        kept = temporal_nms(props, iou_threshold=0.5, top_k=5)
        self.assertEqual([p.segment_id for p in kept], ["s0", "s2"])
        smoothed = local_temporal_aggregate(
            np.array([0.1, 0.9, 0.1], dtype=np.float32), [0, 1000, 2000], window_ms=2000
        )
        self.assertLess(float(smoothed[1]), 0.9)
        self.assertGreater(float(smoothed[1]), float(smoothed[0]))

        for mode in ("V0", "V1", "V2", "V3", "V4", "V5"):
            out = retrieve_video_moments(
                video_id="v1",
                duration_ms=10000,
                global_score=0.5,
                keyframe_scores=np.array([0.1, 0.9, 0.2, 0.4], dtype=np.float32),
                keyframe_pts_ms=[0, 2500, 5000, 7500],
                shot_scores=np.array([0.8, 0.3], dtype=np.float32),
                shot_spans_ms=[(0, 5000), (5000, 10000)],
                ocr_ranked_ids=["v1::kf_1"],
                asr_ranked_ids=["v1::shot_0"],
                mode=mode,
                top_k=3,
            )
            self.assertGreaterEqual(len(out), 1)

        chains = search_sequential_events(
            [np.array([0.9, 0.1, 0.1]), np.array([0.1, 0.2, 0.95])],
            [0, 2000, 5000],
            min_gap_ms=1000,
            max_gap_ms=10000,
        )
        self.assertEqual(chains[0][0], [0, 5000])


class TestV3AudioModalities(unittest.TestCase):
    def test_wer_cer_edge_cases_windows_and_vi_en_mapping(self) -> None:
        wer, cer = compute_wer_cer("Xin chào Việt Nam", "xin chào viet nam")
        self.assertGreater(wer, 0.0)
        self.assertGreater(cer, 0.0)
        self.assertEqual(compute_wer_cer("Đà Nẵng đẹp", "đà nẵng đẹp"), (0.0, 0.0))

        with tempfile.TemporaryDirectory() as td:
            silent_wav = Path(td) / "silent.wav"
            _write_wav(silent_wav, np.zeros(16000, dtype=np.float32), 16000)
            self.assertEqual(extract_audio_wav_16k(Path(td) / "nope.mp4", Path(td) / "o.wav")["status"], "decode_error")
            self.assertEqual(extract_audio_wav_16k(silent_wav, Path(td) / "o2.wav")["status"], "silence")
            self.assertEqual(
                UnifiedASRAdapter().transcribe(silent_wav, has_audio_stream=False)["status"], "no_audio_stream"
            )

        sig = np.sin(np.linspace(0, 100, 48000 * 12)).astype(np.float32) * 0.2
        wins = slice_audio_windows(sig, sample_rate=48000, window_s=10.0, stride_s=5.0)
        self.assertEqual(len(wins), 2)
        self.assertEqual(translate_acoustic_query_vi_to_en("nghe tiếng chó sủa ngoài đường"), "dog barking")
        ci = paired_bootstrap_ci([0.1, 0.2, 0.3], [0.2, 0.4, 0.5])
        self.assertGreater(ci["mean_diff"], 0.0)


if __name__ == "__main__":
    unittest.main()
