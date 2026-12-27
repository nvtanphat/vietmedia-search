"""Regression tests for final audit findings F-01 through F-14."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from apps.api.db import Asset, AssetVersion, Base, EmbeddingRef, Segment, Workspace
from apps.api.services.qa import execute_grounded_qa
from apps.api.services.qa_pipeline.media_loaders import resolve_hit_or_seg_bounds
from apps.api.services.search_pipeline.multimodal import localize_video_moments
from apps.api.services.search_pipeline.query_branches import merge_multimodal_union_pool
from src.vietmedia.config import ReleaseLock, RuntimePolicy
from src.vietmedia.perception.audio_clap import translate_acoustic_query_vi_to_en
from src.vietmedia.perception.video_moments import iter_selected_keyframes, plan_video_hierarchy
from src.vietmedia.retrieval import CANONICAL_MOMENT_CONFIG, RerankerCandidate
from src.vietmedia.retrieval.reranker_types import candidate_cache_key
from src.vietmedia.serving.app import create_serving_app
from src.vietmedia.serving.contracts import ServingSettings


def _make_db() -> Session:
    eng = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool, future=True)
    Base.metadata.create_all(eng)
    return sessionmaker(bind=eng, expire_on_commit=False)()


def _seed_video(db: Session, n_frames: int = 12) -> tuple[Asset, Segment, list[Segment]]:
    ws = Workspace(id="w1", name="WS", quota_bytes=10_000_000)
    asset = Asset(id="v1", workspace_id="w1", kind="video", filename="cook.mp4", status="READY", active_generation="g1")
    ver = AssetVersion(
        id="ver1",
        asset_id="v1",
        sha256="a" * 64,
        blob_key="k.mp4",
        mime="video/mp4",
        bytes=100,
        duration_ms=n_frames * 4000,
    )
    glob = Segment(
        id="clip_global",
        asset_version_id="ver1",
        generation="g1",
        kind="clip",
        unit_key="global",
        start_ms=0,
        end_ms=n_frames * 4000,
    )
    kfs = [
        Segment(
            id=f"kf_{i}",
            asset_version_id="ver1",
            generation="g1",
            kind="keyframe",
            unit_key=f"kf_{i}",
            start_ms=i * 4000,
            end_ms=(i + 1) * 4000,
        )
        for i in range(n_frames)
    ]
    refs = [
        EmbeddingRef(
            segment_id=f"kf_{i}",
            generation="g1",
            point_id=f"p_{i}",
            vector_name="visual_vi",
            embedding_hash=f"{i:064x}",
        )
        for i in range(n_frames)
    ]
    db.add_all([ws, asset, ver, glob, *kfs, *refs])
    db.commit()
    return asset, glob, kfs


def _make_tiny_mp4(path: Path, frames: int = 24, fps: int = 4) -> None:
    import cv2

    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (64, 64))
    for i in range(frames):
        color = (255, 0, 0) if i < frames // 2 else (0, 255, 0)
        img = np.full((64, 64, 3), color, dtype=np.uint8)
        writer.write(img)
    writer.release()


class FinalAuditRegressionTests(unittest.TestCase):
    def test_f01_internal_auth_fails_closed_in_production(self) -> None:
        stub = SimpleNamespace(
            lock_spec=ReleaseLock.from_file(Path("configs/releases/release_lock.json")),
            active_generation="g1",
            metadata=lambda: {"ok": True},
            last_call_timing=lambda: {},
            shutdown=lambda: None,
        )
        prod_cfg = ServingSettings(environment="production", ai_service_token="", ai_verify_adapter_files=False)
        with TestClient(create_serving_app(prod_cfg, runtime=stub)) as c_prod:
            r = c_prod.get("/internal/meta")
            self.assertEqual(r.status_code, 503)
            self.assertEqual(r.json()["detail"], "internal_service_token_not_configured")
        tok_cfg = ServingSettings(environment="production", ai_service_token="sec123", ai_verify_adapter_files=False)
        with TestClient(create_serving_app(tok_cfg, runtime=stub)) as c_tok:
            self.assertEqual(c_tok.get("/internal/meta").status_code, 401)
            ok = c_tok.get("/internal/meta", headers={"X-Internal-Token": "sec123", "X-Request-ID": "trace-xyz"})
            self.assertEqual(ok.status_code, 200)
            self.assertEqual(ok.headers.get("X-Request-ID"), "trace-xyz")

    def test_f02_compose_pins_minio_digest_and_requires_internal_token(self) -> None:
        txt = Path("deployment/docker-compose.yml").read_text(encoding="utf-8")
        self.assertNotIn(":latest", txt)
        self.assertIn("cgr.dev/chainguard/minio@sha256:", txt)
        self.assertIn("VMS_AI_SERVICE_TOKEN:?Set VMS_AI_SERVICE_TOKEN in .env", txt)

    def test_f03_f04_f05_coarse_to_fine_moments_and_qa_interval_contract(self) -> None:
        db = _make_db()
        _asset, glob, kfs = _seed_video(db, n_frames=16)
        qvec = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)

        class _FakeQdrant:
            VECTOR_NAME_VISUAL = "visual_vi"

            def fetch_segment_vectors(self, **_kw: object) -> list[dict[str, object]]:
                # Strong action lives at frames 10..12 even though dense_hits only contained frame 0.
                return [
                    {
                        "point_id": f"p_{i}",
                        "payload": {
                            "workspace_id": "w1",
                            "asset_id": "v1",
                            "asset_version_id": "ver1",
                            "generation": "g1",
                            "segment_id": f"kf_{i}",
                            "kind": "video",
                            "segment_kind": "keyframe",
                            "start_ms": i * 4000,
                            "end_ms": (i + 1) * 4000,
                        },
                        "vector": ([1.0, 0.0, 0.0, 0.0] if 10 <= i <= 12 else [0.0, 1.0, 0.0, 0.0]),
                    }
                    for i in range(16)
                ]

        dense_only_kf0 = [{"payload": {"asset_id": "v1", "segment_id": "kf_0", "kind": "video"}, "score": 0.2}]
        moments = localize_video_moments(
            db,
            generation="g1",
            dense_hits=dense_only_kf0,
            qdrant=_FakeQdrant(),  # type: ignore[arg-type]
            workspace_id="w1",
            query_vector=qvec,
            top_k=3,
        )
        self.assertIsNone(moments.reason)
        self.assertTrue(moments.moments)
        top = moments.moments[0]
        self.assertEqual(top["segment_id"], "clip_global")
        self.assertIn(top["anchor_segment_id"], {k.id for k in kfs})
        self.assertGreaterEqual(top["start_ms"], 0)
        self.assertLessEqual(top["end_ms"], 64000)
        self.assertGreaterEqual(top["end_ms"], 40000)
        # Moment passed back to QA-S must validate cleanly against its covering global segment.
        s_ms, e_ms, _bb = resolve_hit_or_seg_bounds(glob, top)
        self.assertEqual((s_ms, e_ms), (top["start_ms"], top["end_ms"]))
        self.assertEqual(CANONICAL_MOMENT_CONFIG.scales_ms, (16000, 32000, 48000))
        self.assertEqual(CANONICAL_MOMENT_CONFIG.smooth_kernel, 5)
        self.assertEqual(CANONICAL_MOMENT_CONFIG.use_shots, False)

    def test_f06_streaming_plan_holds_no_keyframe_pil_and_yields_bounded_batches(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            vp = Path(td) / "stream.mp4"
            _make_tiny_mp4(vp, frames=24, fps=4)
            hier = plan_video_hierarchy(vp, "v_s", sample_fps=2.0, uniform_stride_s=1.0, global_num_frames=4)
            self.assertTrue(hier.keyframes)
            self.assertTrue(all(k.image is None for k in hier.keyframes))
            batches = list(iter_selected_keyframes(vp, hier.keyframes, sample_fps=2.0, batch_size=2))
            self.assertTrue(batches)
            self.assertTrue(all(len(b) <= 2 for b in batches))
            self.assertTrue(all(k.image is not None for b in batches for k in b))

    def test_f07_qas_rejects_oob_bounds_before_gpu_reranker(self) -> None:
        db = _make_db()
        _seed_video(db, n_frames=2)
        lock = ReleaseLock.from_file(Path("configs/releases/release_lock_unified_candidate.json"))
        rp = RuntimePolicy.from_file(Path("configs/releases/runtime_policy_unified_candidate.json"))
        called = {"rerank": 0}

        class _SpyRT:
            lock_spec = lock
            runtime_policy = rp
            effective_qa_config = rp.effective_qa_config(lock)
            effective_retrieval_config = rp.effective_retrieval_config(lock)
            active_generation = "g1"

            def rerank_candidates(self, **_kw: object) -> None:
                called["rerank"] += 1
                raise AssertionError("reranker must NOT execute on invalid OOB evidence_ref")

        with self.assertRaisesRegex(ValueError, "segment_bounds_out_of_range"):
            execute_grounded_qa(
                db,
                store=None,  # type: ignore[arg-type]
                qdrant=None,  # type: ignore[arg-type]
                runtime=_SpyRT(),  # type: ignore[arg-type]
                workspace_id="w1",
                question_vi="Cảnh nào?",
                evidence_refs=[{"asset_id": "v1", "segment_id": "kf_0", "start_ms": 0, "end_ms": 99999}],
            )
        self.assertEqual(called["rerank"], 0)

    def test_f08_multimodal_union_preserves_distinct_segments_with_asset_cap(self) -> None:
        base = [{"asset_id": "img1", "segment_id": "g0", "score": 1.0, "matched_modality": "ocr"}]
        clap = [
            {"payload": {"asset_id": "aud1", "segment_id": "a0"}, "score": 0.9},
            {"payload": {"asset_id": "aud1", "segment_id": "a1"}, "score": 0.8},
            {"payload": {"asset_id": "aud1", "segment_id": "a2"}, "score": 0.7},
        ]
        moms = [
            {"asset_id": "v1", "segment_id": "clip_g", "start_ms": 0, "end_ms": 16000, "score": 0.6, "modality": "m"},
            {"asset_id": "v1", "segment_id": "clip_g", "start_ms": 0, "end_ms": 16000, "score": 0.6, "modality": "m"},
        ]
        merged = merge_multimodal_union_pool(base, clap, [], {}, {}, moms)
        aud_ids = [m["segment_id"] for m in merged if m["asset_id"] == "aud1"]
        self.assertEqual(aud_ids, ["a0", "a1"])
        self.assertEqual(sum(1 for m in merged if m["asset_id"] == "v1"), 1)

    def test_f09_vl_reranker_cache_key_distinguishes_small_digit_changes(self) -> None:
        im1 = Image.new("RGB", (64, 64), (255, 255, 255))
        im2 = im1.copy()
        ImageDraw.Draw(im2).rectangle([28, 28, 30, 30], fill=(0, 0, 0))
        c1 = RerankerCandidate("e1", "a1", "image", image=im1)
        c2 = RerankerCandidate("e1", "a1", "image", image=im2)
        self.assertNotEqual(
            candidate_cache_key("rev", "inst", "gia vang", c1),
            candidate_cache_key("rev", "inst", "gia vang", c2),
        )

    def test_f12_audio_clap_vi_en_handles_diacritic_free_synonyms_and_oov(self) -> None:
        self.assertEqual(translate_acoustic_query_vi_to_en("tiếng chó sủa"), "dog barking")
        self.assertEqual(translate_acoustic_query_vi_to_en("cho dang sua ngoai san"), "dog barking")
        self.assertEqual(translate_acoustic_query_vi_to_en("tieng mua roi"), "rain falling")
        self.assertEqual(translate_acoustic_query_vi_to_en("em be khoc"), "crying baby")
        self.assertEqual(translate_acoustic_query_vi_to_en("tiếng đàn bầu cổ"), "tiếng đàn bầu cổ")


if __name__ == "__main__":
    unittest.main()
