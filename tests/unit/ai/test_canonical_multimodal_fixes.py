"""Regression tests for canonical audio, moment, QA grounding, bounds, and policy fixes."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from fastapi import HTTPException
from PIL import Image
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from apps.api.config import Settings
from apps.api.db import Asset, AssetVersion, Base, Segment, Workspace
from apps.api.services.assets import create_upload_intent
from apps.api.services.indexing_pipeline.audio_units import build_audio_track_units, build_standalone_audio_units
from apps.api.services.indexing_pipeline.unit_builders import encode_images_batched
from apps.api.services.qa_evidence import load_evidence_entries
from apps.api.services.qa_pipeline.media_loaders import resolve_hit_or_seg_bounds
from apps.api.services.search import _encode_query_vector, _SearchQuery
from apps.api.services.search_lexical import fuse_rankings
from apps.api.services.search_pipeline.multimodal import localize_video_moments
from apps.api.services.search_pipeline.query_branches import run_search_branches
from apps.api.storage import QdrantStore
from src.vietmedia.config import ReleaseLock, RuntimePolicy, compute_active_generation
from src.vietmedia.grounding import EvidenceItem
from src.vietmedia.qa.contracts import build_direct_multimodal_prompt
from src.vietmedia.qa.generation import build_image_labels
from src.vietmedia.serving.endpoints.audio_client import (
    encode_pil_images_batched_http,
    encode_pil_png_bounded,
    verify_response_identity,
)


def _fake_runtime(*, asr: bool = False, clap: bool = False, asr_res: dict | None = None, clap_res: dict | None = None):
    fe = SimpleNamespace(asr_enabled=asr, audio_clap_enabled=clap)
    rp = SimpleNamespace(feature_extraction=fe)
    return SimpleNamespace(
        embedding_dim=4,
        runtime_policy=rp,
        transcribe_audio=lambda *_a, **_k: asr_res or {"status": "silence", "text": "", "chunks": []},
        encode_audio_windows=lambda *_a, **_k: clap_res or {"status": "silence", "windows": []},
    )


def _make_sqlite_session() -> Session:
    eng = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(eng)
    return sessionmaker(bind=eng)()


class TestCanonicalMultimodalFixes(unittest.TestCase):
    def test_audio_units_statuses_and_disabled_guards(self) -> None:
        rt_off = _fake_runtime(asr=False, clap=False)
        with self.assertRaisesRegex(ValueError, "audio_indexing_requires_asr_or_clap_enabled"):
            build_standalone_audio_units(
                rt_off, Path("a.wav"), source_hash="h", has_audio_stream=True, duration_ms=1000
            )
        _u, _a, meta_off = build_audio_track_units(
            rt_off, Path("v.mp4"), source_hash="h", has_audio_stream=True, duration_ms=1000
        )
        self.assertEqual(meta_off["audio_status"], "feature_disabled")

        rt_on = _fake_runtime(asr=True, clap=True)
        _u, _a, meta_none = build_audio_track_units(
            rt_on, Path("v.mp4"), source_hash="h", has_audio_stream=False, duration_ms=1000
        )
        self.assertEqual(meta_none["audio_status"], "no_audio_stream")
        with self.assertRaisesRegex(ValueError, "audio_no_stream"):
            build_standalone_audio_units(
                rt_on, Path("a.wav"), source_hash="h", has_audio_stream=False, duration_ms=1000
            )

        rt_err = _fake_runtime(asr=True, clap=False, asr_res={"status": "decode_error", "error": "bad_hdr"})
        with self.assertRaisesRegex(ValueError, "audio_decode_error:bad_hdr"):
            build_standalone_audio_units(
                rt_err, Path("a.wav"), source_hash="h", has_audio_stream=True, duration_ms=1000
            )

    def test_audio_units_emit_asr_and_clap_512d(self) -> None:
        emb = [0.1] * 512
        rt = _fake_runtime(
            asr=True,
            clap=True,
            asr_res={
                "status": "ok",
                "text": "xin chào việt nam",
                "avg_confidence": 0.9,
                "chunks": [{"start_ms": 0, "end_ms": 2000, "text": "xin chào việt nam"}],
            },
            clap_res={
                "status": "ok",
                "model_id": "laion/clap-htsat-unfused",
                "windows": [{"unit_key": "aud_0", "start_ms": 0, "end_ms": 4000, "embedding": emb}],
            },
        )
        units, meta = build_standalone_audio_units(
            rt, Path("a.wav"), source_hash="sha1", has_audio_stream=True, duration_ms=4000
        )
        self.assertEqual(meta["audio_status"], "ok")
        self.assertEqual(units[0].artifacts[0].modality, "asr")
        self.assertEqual(units[1].vectors[QdrantStore.VECTOR_NAME_AUDIO].shape, (512,))
        self.assertEqual(units[1].artifacts[0].text_content, "xin chào việt nam")

    def test_qdrant_isolates_audio_collection_and_fuse_rank_space(self) -> None:
        store = QdrantStore(Settings(qdrant_url="http://invalid", qdrant_collection_prefix="vms"))
        vis_col = store.collection_name("g1+ab", QdrantStore.VECTOR_NAME_VISUAL)
        aud_col = store.collection_name("g1+ab", QdrantStore.VECTOR_NAME_AUDIO)
        self.assertNotEqual(vis_col, aud_col)
        self.assertTrue(aud_col.endswith("_audio_clap"))

        fused = fuse_rankings(
            [{"payload": {"segment_id": "s_v", "asset_id": "a1"}, "score": 0.9}],
            [("s_o", 10.0)],
            {"s_v": "a1", "s_o": "a2", "s_c": "a3", "s_a": "a4"},
            {
                "s_o": {"matched_modality": "ocr", "snippet": "giá"},
                "s_a": {"matched_modality": "asr", "snippet": "alo"},
            },
            rrf_k=60,
            top_k=4,
            clap_hits=[{"payload": {"segment_id": "s_c", "asset_id": "a3"}, "score": 0.7}],
            asr_ranked=[("s_a", 8.0)],
            branch_weights={"visual_vi": 0.1, "audio_clap": 1.0, "ocr_bm25": 0.1, "asr_bm25": 0.5},
        )
        self.assertEqual(fused[0]["asset_id"], "a3")
        self.assertEqual(fused[0]["matched_modality"], "audio_clap")
        self.assertEqual(fused[1]["asset_id"], "a4")

    def test_batched_image_encoding_and_bounded_png(self) -> None:
        batch_sizes: list[int] = []

        def _enc(imgs):
            batch_sizes.append(len(imgs))
            return np.ones((len(imgs), 4), dtype=np.float32)

        rt = SimpleNamespace(embedding_dim=4, encode_pil_images=_enc)
        imgs = [Image.new("RGB", (64, 64), (i, 0, 0)) for i in range(25)]
        out = encode_images_batched(rt, imgs)
        self.assertEqual(out.shape, (25, 4))
        self.assertTrue(all(b <= 12 for b in batch_sizes))

        http_sizes: list[int] = []

        def _post(path: str, payload: dict):
            self.assertEqual(path, "/internal/embed/pil-images")
            http_sizes.append(len(payload["images_b64"]))
            return {"embeddings": [[1.0, 0.0]] * len(payload["images_b64"])}

        out_h = encode_pil_images_batched_http(_post, imgs)
        self.assertEqual(out_h.shape, (25, 2))
        self.assertEqual(http_sizes, [12, 12, 1])

        big = Image.new("RGB", (2400, 1200), (10, 20, 30))
        b64 = encode_pil_png_bounded(big, max_side=512)
        self.assertTrue(len(b64) > 0)
        with self.assertRaisesRegex(RuntimeError, "ai_service_generation_mismatch"):
            verify_response_identity({"active_generation": "g_other"}, "g_expected")

    def test_prompt_gating_and_mixed_image_labels(self) -> None:
        ev_img = EvidenceItem("ev_0", "a1", "image", ocr_text="RAW OCR NOISE")
        self.assertEqual(
            build_direct_multimodal_prompt("Hỏi gì?", [ev_img], include_evidence_context=False, has_images=True),
            "Trả lời ngắn gọn bằng tiếng Việt dựa trên hình ảnh.\nCâu hỏi: Hỏi gì?",
        )
        ev_aud = EvidenceItem("ev_1", "a2", "audio_chunk", asr_text="doanh thu quý 1", audio_events=("applause",))
        cross = build_direct_multimodal_prompt(
            "Nghe gì?", [ev_img, ev_aud], include_evidence_context=False, has_images=True
        )
        self.assertIn("doanh thu quý 1", cross)
        self.assertNotIn("RAW OCR NOISE", cross)
        aud_only = build_direct_multimodal_prompt("Ai nói?", [ev_aud], has_images=False)
        self.assertIn("ASR_transcript", aud_only)
        ev_ts = EvidenceItem("ev_0", "a1", "video_keyframe", timestamp_ms=2500)
        self.assertEqual(build_image_labels([Image.new("RGB", (8, 8))], [ev_ts, ev_aud]), ["[ev_0 @ 2.5s]"])
        import httpx

        from src.vietmedia.qa.grounding_context import select_grounded_citations
        from src.vietmedia.serving.client import _raise_for_ai_status

        v_frames = [EvidenceItem(f"ev_{i}", "same_vid", "video_keyframe", timestamp_ms=i * 1000) for i in range(4)]
        self.assertEqual(select_grounded_citations("xanh đỏ vàng", "màu gì?", v_frames), ["ev_0", "ev_1", "ev_2"])
        multi_imgs = [EvidenceItem("ev_0", "img1", "image"), EvidenceItem("ev_1", "img2", "image")]
        self.assertEqual(select_grounded_citations("xanh đỏ", "màu gì?", multi_imgs), [])
        with self.assertRaisesRegex(ValueError, "missing_selective_feature:rerank_top1"):
            _raise_for_ai_status(httpx.Response(422, json={"detail": "missing_selective_feature:rerank_top1"}))

    def test_bounds_validation_and_multi_segment_preservation(self) -> None:
        db = _make_sqlite_session()
        ws = Workspace(id="w1", name="WS")
        asset = Asset(
            id="v1", workspace_id="w1", kind="video", filename="c.mp4", status="READY", active_generation="g1"
        )
        ver = AssetVersion(id="ver1", asset_id="v1", sha256="a" * 64, blob_key="k", mime="video/mp4", bytes=100)
        s0 = Segment(
            id="s0",
            asset_version_id="ver1",
            generation="g1",
            kind="keyframe",
            unit_key="kf_0",
            start_ms=1000,
            end_ms=5000,
            bbox_json=[0.1, 0.2, 0.5, 0.6],
        )
        s1 = Segment(
            id="s1",
            asset_version_id="ver1",
            generation="g1",
            kind="keyframe",
            unit_key="kf_1",
            start_ms=20000,
            end_ms=25000,
        )
        db.add_all([ws, asset, ver, s0, s1])
        db.commit()

        with self.assertRaisesRegex(ValueError, "segment_bounds_out_of_range"):
            resolve_hit_or_seg_bounds(s0, {"start_ms": 0, "end_ms": 5000})
        _st, _en, bbox = resolve_hit_or_seg_bounds(s0, {"bbox": [0.0, 0.0, 1.0, 1.0]})
        self.assertEqual(bbox, [0.1, 0.2, 0.5, 0.6])

        with tempfile.TemporaryDirectory() as td:
            fake_store = SimpleNamespace(download_to_file=lambda _k, p: Path(p).write_bytes(b"mp4"))
            with patch("apps.api.services.qa_evidence.sample_video_segment_frames") as mock_samp:
                mock_samp.side_effect = lambda *_a, **_k: [(Image.new("RGB", (32, 32)), 1500)]
                imgs, evs, _meta = load_evidence_entries(
                    db, fake_store, [(asset, {"segment_id": "s0"}), (asset, {"segment_id": "s1"})], "g1", Path(td)
                )
        self.assertEqual(len(imgs), 2)
        self.assertEqual([e.segment_id for e in evs], ["s0", "s1"])

    def test_video_moment_localization_and_audio_branch_skip(self) -> None:
        db = _make_sqlite_session()
        asset = Asset(
            id="v1", workspace_id="w1", kind="video", filename="c.mp4", status="READY", active_generation="g1"
        )
        ver = AssetVersion(
            id="ver1", asset_id="v1", sha256="b" * 64, blob_key="k", mime="video/mp4", bytes=100, duration_ms=64000
        )
        segs = [
            Segment(
                id=f"kf_{i}",
                asset_version_id="ver1",
                generation="g1",
                kind="keyframe",
                unit_key=f"kf_{i}",
                start_ms=i * 8000,
                end_ms=(i + 1) * 8000,
            )
            for i in range(8)
        ]
        db.add_all([asset, ver, *segs])
        db.commit()
        hits = [
            {"payload": {"asset_id": "v1", "segment_id": f"kf_{i}", "kind": "video"}, "score": 0.9 if i == 4 else 0.1}
            for i in range(8)
        ]
        moments = localize_video_moments(db, generation="g1", dense_hits=hits, top_k=3)
        self.assertTrue(moments)
        self.assertEqual(moments[0]["asset_id"], "v1")
        self.assertIn(moments[0]["segment_id"], {f"kf_{i}" for i in range(8)})

        called = {"dense": 0}
        sq = _SearchQuery("w1", "tiếng mưa", "audio", 5, "hybrid", False)
        run_search_branches(
            db, None, None, sq, "g1", 10, lambda *_a, **_k: called.__setitem__("dense", 1) or ([], False, False, None)
        )
        self.assertEqual(called["dense"], 0)

    def test_upload_quota_idempotency_and_invalid_image_query(self) -> None:
        db = _make_sqlite_session()
        db.add(Workspace(id="w1", name="WS", quota_bytes=50))
        db.commit()
        store = SimpleNamespace(presign_put=lambda k, _m: f"https://put/{k}")
        cfg = Settings(database_url="sqlite:///:memory:", auth_jwt_secret="x" * 32)
        with self.assertRaises(HTTPException) as ctx_q:
            create_upload_intent(
                db,
                store,
                cfg,
                workspace_id="w1",
                filename="a.jpg",
                mime="image/jpeg",
                size_bytes=100,
                sha256="a" * 64,
                idempotency_key="k1",
                generation="g1",
            )
        self.assertEqual(ctx_q.exception.status_code, 413)
        first = create_upload_intent(
            db,
            store,
            cfg,
            workspace_id="w1",
            filename="a.jpg",
            mime="image/jpeg",
            size_bytes=20,
            sha256="a" * 64,
            idempotency_key="k2",
            generation="g1",
        )
        with self.assertRaises(HTTPException) as ctx_c:
            create_upload_intent(
                db,
                store,
                cfg,
                workspace_id="w1",
                filename="a.jpg",
                mime="image/jpeg",
                size_bytes=20,
                sha256="b" * 64,
                idempotency_key="k2",
                generation="g1",
            )
        self.assertEqual(ctx_c.exception.status_code, 409)
        asset = db.get(Asset, first["asset_id"])
        asset.status = "READY"
        db.commit()
        replay = create_upload_intent(
            db,
            store,
            cfg,
            workspace_id="w1",
            filename="a.jpg",
            mime="image/jpeg",
            size_bytes=20,
            sha256="a" * 64,
            idempotency_key="k2",
            generation="g1",
        )
        self.assertEqual(replay["upload_url"], "")
        with self.assertRaisesRegex(ValueError, "invalid_query_image"):
            _encode_query_vector(
                SimpleNamespace(), _SearchQuery("w1", "", None, 5, "dense", False, query_image_b64="!!!")
            )

    def test_unified_policy_feature_extraction_changes_generation(self) -> None:
        uni_lock = ReleaseLock.from_file(Path("releases/vms-unified-joint-bal-rerank2b-candidate/release_lock.json"))
        uni_pol = RuntimePolicy.from_file(Path("configs/releases/runtime_policy_unified_candidate.json"))
        self.assertTrue(uni_pol.feature_extraction.asr_enabled)
        self.assertTrue(uni_pol.feature_extraction.audio_clap_enabled)
        self.assertTrue(uni_pol.feature_extraction.video_hierarchical_enabled)
        base_lock = ReleaseLock.from_file(Path("configs/releases/release_lock.json"))
        base_pol = RuntimePolicy.from_file(Path("configs/releases/runtime_policy.json"))
        self.assertNotEqual(
            compute_active_generation(base_lock, base_pol), compute_active_generation(uni_lock, uni_pol)
        )


if __name__ == "__main__":
    unittest.main()
