"""Regression tests locking every P0/P1/P2 finding from the deep commit 83fd3f6 audit."""

from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from apps.api.db import Artifact, Asset, AssetVersion, Base, EmbeddingRef, Job, Segment, Workspace
from apps.api.routes.auth import _LOGIN_ATTEMPTS, _LOGIN_MAX_KEYS, _check_login_rate_limit
from apps.api.services.indexing_batch import (
    IndexedBatchCommit,
    PreparedSegmentUnit,
    upsert_qdrant_batch_from_units,
)
from apps.api.services.indexing_pipeline.segment_commit import cleanup_stale_segments
from apps.api.services.indexing_pipeline.unit_builders import build_hierarchical_video_units
from apps.api.services.jobs import claim_job_atomic, renew_job_lease
from apps.api.services.qa_pipeline.candidate_media import fetch_verified_blob
from apps.api.services.qa_pipeline.media_loaders import load_segment_multimodal_texts
from apps.api.services.qa_pipeline.rag_orchestrator import _resolve_modality_and_text
from apps.api.services.search_lexical import corpus_sig, fuse_rankings, run_lexical_branch
from apps.api.services.search_pipeline.hydration import _build_evidence_list
from apps.api.services.search_pipeline.moment_localization import _build_proposal_candidates
from apps.api.services.search_pipeline.multimodal import _candidate_video_ids
from apps.api.services.search_pipeline.provenance import load_video_evidence_spans
from offline.evaluation.validation.common import build_connected_component_splits, compute_paired_bootstrap_ci
from offline.training.joint.balanced_qa import build_balanced_train_split
from src.vietmedia.grounding import EvidenceItem
from src.vietmedia.perception.audio_asr import extract_audio_wav_pcm
from src.vietmedia.perception.audio_clap import translate_acoustic_query_vi_to_en
from src.vietmedia.qa.adaptive_rag import evaluate_claim_grounding
from src.vietmedia.qa.context_selector import CandidateEvidence
from src.vietmedia.qa.contracts import wrap_direct_answer_as_grounded_response
from src.vietmedia.qa.grounding_context import (
    has_numeric_conflict,
    parse_numeric_values,
    parse_quantities,
    verify_citation_support,
)
from src.vietmedia.retrieval import TemporalEvidenceSpan, TemporalProposal, fuse_temporal_modalities


def _sqlite_session():
    eng = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    Base.metadata.create_all(eng)
    return sessionmaker(bind=eng)()


class TestVideoFusionOcrAndClap(unittest.TestCase):
    def test_temporal_fusion_uses_overlap_and_never_fakes_hybrid(self) -> None:
        props = [
            TemporalProposal("v1", 0, 10000, 0.4, "v1::w_10s_0", "multiscale"),
            TemporalProposal("v1", 10000, 20000, 0.8, "v1::w_10s_1", "multiscale"),
        ]
        # Disjoint DB UUID ID with NO timestamp overlap -> must NOT label hybrid_moment.
        out_no, hits_no = fuse_temporal_modalities(props, clap_ranked_ids=["db-uuid-999"])
        self.assertEqual(hits_no["clap_hits"], 0)
        self.assertTrue(all(p.modality == "multiscale" for p in out_no))

        # Timestamp-aligned span with different segment UUID overlaps prop 0 -> hybrid_moment!
        clap_sp = [TemporalEvidenceSpan("db-clap-uuid", 2000, 8000, 0.9, "clap", "v1")]
        out_ov, hits_ov = fuse_temporal_modalities(props, clap_spans=clap_sp)
        self.assertEqual(hits_ov["clap_hits"], 1)
        by_id = {p.segment_id: p.modality for p in out_ov}
        self.assertEqual(by_id["v1::w_10s_0"], "hybrid_moment")
        self.assertEqual(by_id["v1::w_10s_1"], "multiscale")

    def test_candidate_video_ids_include_audio_and_aux_hits(self) -> None:
        clap_hits = [{"payload": {"kind": "video", "asset_id": "v_aud"}}]
        vids = _candidate_video_ids([], clap_hits=clap_hits, aux_asset_ids=["v_ocr"])
        self.assertEqual(vids, ["v_aud", "v_ocr"])
        dense_full = [{"payload": {"kind": "video", "asset_id": f"v{i}"}} for i in range(6)]
        fair = _candidate_video_ids(dense_full, clap_hits=clap_hits, aux_asset_ids=["v_ocr"], cap=5)
        self.assertIn("v_aud", fair)
        self.assertIn("v_ocr", fair)

    def test_spans_for_video_never_leak_cross_video_or_root_thumb_ocr(self) -> None:
        db = _sqlite_session()
        ws = Workspace(id="w1", name="WS")
        a_vid = Asset(id="A", workspace_id="w1", kind="video", filename="a.mp4", status="READY", active_generation="g1")
        b_vid = Asset(id="B", workspace_id="w1", kind="video", filename="b.mp4", status="READY", active_generation="g1")
        va = AssetVersion(id="va", asset_id="A", sha256="1" * 64, blob_key="ka", mime="video/mp4", bytes=10)
        vb = AssetVersion(id="vb", asset_id="B", sha256="2" * 64, blob_key="kb", mime="video/mp4", bytes=10)
        s_a_kf = Segment(
            id="s_a_kf",
            asset_version_id="va",
            generation="g1",
            kind="keyframe",
            unit_key="kf_0",
            start_ms=1000,
            end_ms=5000,
            feature_state="ready",
        )
        s_a_root = Segment(
            id="s_a_root",
            asset_version_id="va",
            generation="g1",
            kind="clip",
            unit_key="global",
            start_ms=0,
            end_ms=30000,
            feature_state="ready",
        )
        a_ocr = Artifact(
            segment_id="s_a_kf",
            modality="ocr",
            text_content="Slide 1 doanh thu",
            producer_version="easyocr@1",
            source_hash="1" * 64,
        )
        s_a_no_ocr = Segment(
            id="s_a_no_ocr",
            asset_version_id="va",
            generation="g1",
            kind="keyframe",
            unit_key="kf_1",
            start_ms=5000,
            end_ms=9000,
            feature_state="ready",
        )
        db.add_all([ws, a_vid, b_vid, va, vb, s_a_kf, s_a_no_ocr, s_a_root, a_ocr])
        db.commit()
        ranked = [("s_a_kf", 2.5), ("s_a_no_ocr", 2.2), ("s_a_root", 1.5)]
        self.assertEqual(load_video_evidence_spans(db, "w1", "g1", "B", ranked, "ocr"), [])
        spans_a = load_video_evidence_spans(db, "w1", "g1", "A", ranked, "ocr")
        self.assertEqual([sp.segment_id for sp in spans_a], ["s_a_kf"])

    def test_hierarchical_video_units_attach_ocr_source_path(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            vp = Path(td) / "demo.mp4"
            w = cv2.VideoWriter(str(vp), cv2.VideoWriter_fourcc(*"mp4v"), 2.0, (32, 32))
            for i in range(6):
                w.write(np.full((32, 32, 3), i * 40, dtype=np.uint8))
            w.release()
            thumb = Path(td) / "thumb.jpg"
            thumb.write_bytes(b"jpg")
            rt = SimpleNamespace(
                embedding_dim=4,
                lock_spec=SimpleNamespace(retrieval=SimpleNamespace(num_video_frames=2)),
                encode_pil_images=lambda imgs: np.ones((len(imgs), 4), dtype=np.float32),
            )
            units = build_hierarchical_video_units(
                rt,
                "v1",
                vp,
                "tkey",
                np.ones(4, dtype=np.float32),
                [0, 1000],
                3000,
                tmp_dir=Path(td),
                ocr_source_path=thumb,
            )
            root = next(u for u in units if u.unit_key == "global")
            kfs = [u for u in units if u.kind == "keyframe"]
            self.assertEqual(root.ocr_source_path, thumb)
            self.assertTrue(kfs and all(k.ocr_source_path is not None and k.ocr_source_path.is_file() for k in kfs))

    def test_clap_vi_to_en_preserves_multi_event_and_negation(self) -> None:
        self.assertEqual(
            translate_acoustic_query_vi_to_en("Tìm video tiếng chó sủa và tiếng mưa"), "dog barking and rain falling"
        )
        self.assertEqual(translate_acoustic_query_vi_to_en("Không có tiếng chó sủa"), "without dog barking")
        self.assertEqual(
            translate_acoustic_query_vi_to_en("Tiếng xe chạy trong hẻm ban đêm"), "tiếng xe chạy trong hẻm ban đêm"
        )

    def test_ffmpeg_timeout_returns_decode_error(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mp4 = Path(td) / "a.mp4"
            mp4.write_bytes(b"x")
            with (
                patch("src.vietmedia.perception.audio_asr.detect_audio_stream", return_value=True),
                patch("src.vietmedia.perception.audio_asr.shutil.which", return_value="ffmpeg"),
                patch(
                    "src.vietmedia.perception.audio_asr.subprocess.run",
                    side_effect=subprocess.TimeoutExpired("ffmpeg", 1),
                ),
            ):
                res = extract_audio_wav_pcm(mp4, Path(td) / "o.wav", timeout_s=1.0)
            self.assertEqual(res["status"], "decode_error")
            self.assertIn("ffmpeg_timeout", res["error"])


class TestSearchFusionAndQAGrounding(unittest.TestCase):
    def test_no_false_hybrid_label_and_asset_score_accumulation(self) -> None:
        dense = [
            {"score": 0.9, "payload": {"segment_id": "vB_k0", "asset_id": "B"}},
            {"score": 0.8, "payload": {"segment_id": "vA_k0", "asset_id": "A"}},
        ]
        clap = [{"score": 0.9, "payload": {"segment_id": "vA_aud", "asset_id": "A"}}]
        bm25 = [("vA_shot", 2.0)]
        s2a = {"vB_k0": "B", "vA_k0": "A", "vA_aud": "A", "vA_shot": "A"}
        lex_meta = {
            "vB_k0": {"matched_modality": "filename", "snippet": "videoB.mp4"},
            "vA_shot": {"matched_modality": "ocr", "snippet": "biểu đồ 2024"},
        }
        res = fuse_rankings(dense, bm25, s2a, lex_meta, rrf_k=60, top_k=5, clap_hits=clap)
        self.assertEqual(res[0]["asset_id"], "A")
        self.assertIn("visual_vi", res[0]["matched_modality"])
        self.assertIn("audio_clap", res[0]["matched_modality"])
        self.assertIn("ocr", res[0]["matched_modality"])
        b_hit = next(h for h in res if h["asset_id"] == "B")
        self.assertEqual(b_hit["matched_modality"], "visual_vi")
        self.assertIsNone(b_hit["snippet"])

    def test_asset_fusion_no_long_video_bias_and_bm25_content_sig(self) -> None:
        # 10 weak segments on A must NOT outrank 1 strong segment on B within the same modality.
        weak_a = [{"score": 0.12, "payload": {"segment_id": f"a_{i}", "asset_id": "A"}} for i in range(10)]
        strong_b = [{"score": 0.95, "payload": {"segment_id": "b_0", "asset_id": "B"}}]
        s2a = {**{f"a_{i}": "A" for i in range(10)}, "b_0": "B"}
        res = fuse_rankings(weak_a + strong_b, [], s2a, {}, rrf_k=60, top_k=5)
        self.assertEqual(res[0]["asset_id"], "B")
        self.assertAlmostEqual(res[0]["score"], 0.95, places=4)
        self.assertAlmostEqual(res[1]["score"], 0.12, places=4)
        # Same segment ID and same length text ("17 triệu" vs "99 triệu") must produce different BM25 cache keys.
        self.assertNotEqual(corpus_sig(["seg_1"], ["17 triệu"]), corpus_sig(["seg_1"], ["99 triệu"]))

    def test_lexical_branch_excludes_asr_when_dedicated_asr_runs(self) -> None:
        db = _sqlite_session()
        ws = Workspace(id="w1", name="WS")
        a = Asset(id="a1", workspace_id="w1", kind="video", filename="clip.mp4", status="READY", active_generation="g1")
        v = AssetVersion(id="v1", asset_id="a1", sha256="1" * 64, blob_key="k", mime="video/mp4", bytes=10)
        s = Segment(id="s1", asset_version_id="v1", generation="g1", kind="clip", feature_state="ready")
        art = Artifact(
            segment_id="s1",
            modality="asr",
            text_content="từ khóa đặc biệt",
            producer_version="whisper",
            source_hash="1" * 64,
        )
        db.add_all([ws, a, v, s, art])
        db.commit()
        ranked_no, _, _, srcs_no = run_lexical_branch(
            db,
            workspace_id="w1",
            generation="g1",
            query_vi="từ khóa đặc biệt",
            target_kind=None,
            top_k=5,
            bm25_top_k_cfg=10,
            lexical_only_ocr=False,
            include_asr=False,
        )
        self.assertEqual(ranked_no, [])
        self.assertNotIn("asr", srcs_no)
        ranked_yes, _, _, srcs_yes = run_lexical_branch(
            db,
            workspace_id="w1",
            generation="g1",
            query_vi="từ khóa đặc biệt",
            target_kind=None,
            top_k=5,
            bm25_top_k_cfg=10,
            lexical_only_ocr=False,
            include_asr=True,
        )
        self.assertEqual(ranked_yes[0][0], "s1")
        self.assertIn("asr", srcs_yes)

    def test_temporal_join_and_no_asr_in_ocr_text(self) -> None:
        db = _sqlite_session()
        ws = Workspace(id="w1", name="WS")
        a = Asset(id="a1", workspace_id="w1", kind="video", filename="vid.mp4", status="READY", active_generation="g1")
        v = AssetVersion(id="v1", asset_id="a1", sha256="2" * 64, blob_key="k", mime="video/mp4", bytes=10)
        clip = Segment(
            id="clip",
            asset_version_id="v1",
            generation="g1",
            kind="clip",
            start_ms=0,
            end_ms=60000,
            feature_state="ready",
        )
        s_early = Segment(
            id="s_early",
            asset_version_id="v1",
            generation="g1",
            kind="audio_chunk",
            unit_key="aud_0",
            start_ms=0,
            end_ms=10000,
            feature_state="ready",
        )
        s_target = Segment(
            id="s_target",
            asset_version_id="v1",
            generation="g1",
            kind="audio_chunk",
            unit_key="aud_1",
            start_ms=40000,
            end_ms=50000,
            feature_state="ready",
        )
        db.add_all(
            [
                ws,
                a,
                v,
                clip,
                s_early,
                s_target,
                Artifact(
                    segment_id="s_early",
                    modality="asr",
                    text_content="nội dung đầu video",
                    producer_version="w",
                    source_hash="a",
                ),
                Artifact(
                    segment_id="s_target",
                    modality="asr",
                    text_content="đoạn đúng giây 45",
                    producer_version="w",
                    source_hash="b",
                ),
            ]
        )
        db.commit()
        _ocr, asr, _ev = load_segment_multimodal_texts(db, clip, start_ms=40000, end_ms=50000)
        self.assertEqual(asr, "đoạn đúng giây 45")
        _mod, f_ocr, f_asr, _aud = _resolve_modality_and_text(
            db, None, {"matched_modality": "asr", "snippet": "chỉ là lời nói"}
        )
        self.assertEqual(f_ocr, "")
        self.assertEqual(f_asr, "chỉ là lời nói")

    def test_numeric_hallucination_rejected_by_grounding(self) -> None:
        ev = [EvidenceItem("ev_0", "a1", "image", ocr_text="Doanh thu năm 2024 là 17 triệu đồng.")]
        bad = wrap_direct_answer_as_grounded_response(
            "Doanh thu năm 2024 là 99 triệu đồng.", ev, question_vi="Doanh thu năm 2024 là bao nhiêu?"
        )
        self.assertEqual(bad.status, "invalid_output")
        self.assertEqual(bad.validation_error, "numeric_conflict_with_evidence")
        sup = verify_citation_support(
            "Doanh thu năm 2024 là 99 triệu đồng.", ["ev_0"], ev, question_vi="Doanh thu năm 2024 là bao nhiêu?"
        )
        self.assertEqual(sup["support_status"], "numeric_mismatch")
        self.assertTrue(sup["numeric_conflict"])
        rep = evaluate_claim_grounding(
            "Doanh thu năm 2024 là 99 triệu đồng.",
            ["ev_0"],
            [CandidateEvidence("ev_0", "a1", ocr_text="Doanh thu năm 2024 là 17 triệu đồng.")],
        )
        self.assertEqual(rep.lexical_claim_support, 0.0)
        ok = wrap_direct_answer_as_grounded_response(
            "Doanh thu năm 2024 là 17 triệu đồng.", ev, question_vi="Doanh thu năm 2024 là bao nhiêu?"
        )
        self.assertEqual(ok.status, "answered")
        # Adversarial numeric cases from commit 27ee466 audit:
        self.assertEqual(parse_numeric_values("1.234.567 đồng"), [1234567.0])
        self.assertEqual(parse_numeric_values("1.234.567,89"), [1234567.89])
        self.assertEqual(parse_numeric_values("0,125"), [0.125])
        self.assertEqual(parse_numeric_values("0.125"), [0.125])
        self.assertTrue(has_numeric_conflict("2024: 99 triệu; 2025: 17 triệu", ["2024: 17 triệu; 2025: 99 triệu"]))
        self.assertFalse(has_numeric_conflict("Tổng 30 triệu", ["10 triệu và 20 triệu"]))
        self.assertFalse(has_numeric_conflict("2024: 17 triệu; 2025: 99 triệu", ["2024: 17 triệu; 2025: 99 triệu"]))
        self.assertFalse(has_numeric_conflict("1 tỷ", ["1.000 triệu"]))
        self.assertTrue(has_numeric_conflict("10 tỷ", ["10 triệu"]))
        self.assertTrue(has_numeric_conflict("50%", ["50 triệu"]))
        self.assertTrue(has_numeric_conflict("Tổng thống nói 30", ["10 và 20"]))
        self.assertTrue(has_numeric_conflict("Tổng cộng 30 tỷ", ["10 triệu và 20 triệu"]))
        self.assertEqual(parse_quantities("50%")[0][1], "percent")

    def test_qa_temporal_join_skips_wider_parent_untimed_ocr_and_asr(self) -> None:
        db = _sqlite_session()
        ws = Workspace(id="w1", name="WS")
        a = Asset(id="a1", workspace_id="w1", kind="video", filename="v.mp4", status="READY", active_generation="g1")
        v = AssetVersion(id="v1", asset_id="a1", sha256="3" * 64, blob_key="k", mime="video/mp4", bytes=10)
        clip = Segment(
            id="clip",
            asset_version_id="v1",
            generation="g1",
            kind="clip",
            unit_key="global",
            start_ms=0,
            end_ms=60000,
            feature_state="ready",
        )
        kf = Segment(
            id="kf45",
            asset_version_id="v1",
            generation="g1",
            kind="keyframe",
            unit_key="kf_45",
            start_ms=40000,
            end_ms=50000,
            feature_state="ready",
        )
        db.add_all(
            [
                ws,
                a,
                v,
                clip,
                kf,
                Artifact(
                    segment_id="clip",
                    modality="ocr",
                    text_content="chữ thumbnail giây 0",
                    producer_version="o",
                    source_hash="1",
                ),
                Artifact(
                    segment_id="kf45",
                    modality="ocr",
                    text_content="chữ slide giây 45",
                    producer_version="o",
                    source_hash="2",
                ),
            ]
        )
        db.commit()
        ocr, _asr, _ev = load_segment_multimodal_texts(db, clip, start_ms=40000, end_ms=50000)
        self.assertEqual(ocr, "chữ slide giây 45")


class TestIntegrityLeakageAndBatchSafety(unittest.TestCase):
    def test_job_lease_renewal_respects_fence_token(self) -> None:
        db = _sqlite_session()
        now = datetime.now(UTC)
        j = Job(
            id="j1",
            workspace_id="w1",
            asset_id="a1",
            generation="g1",
            job_type="ingest",
            state="QUEUED",
            stage="QUEUED",
            attempt=0,
        )
        db.add(j)
        db.commit()
        fence = claim_job_atomic(db, "j1", lease_seconds=60, now=now)
        assert fence is not None
        self.assertFalse(renew_job_lease(db, "j1", fence_attempt=fence + 1, lease_seconds=120, now=now))
        self.assertTrue(
            renew_job_lease(db, "j1", fence_attempt=fence, lease_seconds=300, now=now + timedelta(seconds=10))
        )

    def test_partial_qdrant_failure_compensates_and_stale_cleanup(self) -> None:
        deleted: list[str] = []

        class _PartialQdrant:
            VECTOR_NAME = "visual_vi"

            def upsert_segment_vectors(self, *, vector_name: str = "visual_vi", points, **_kw):
                if vector_name == "audio_clap":
                    raise RuntimeError("clap down")
                return ["vis-pt-1"]

            def delete_points_by_ids(self, *, point_ids, **_kw):
                deleted.extend(point_ids)

        db = _sqlite_session()
        a = Asset(id="a1", workspace_id="w1", kind="video", filename="c.mp4", status="READY", active_generation="g1")
        v = AssetVersion(id="v1", asset_id="a1", sha256="f" * 64, blob_key="k", mime="video/mp4", bytes=10)
        s_keep = Segment(id="s_keep", asset_version_id="v1", generation="g1", kind="clip", unit_key="global")
        s_old = Segment(id="s_old", asset_version_id="v1", generation="g1", kind="keyframe", unit_key="kf_old")
        db.add_all(
            [
                a,
                v,
                s_keep,
                s_old,
                EmbeddingRef(
                    segment_id="s_old", generation="g1", vector_name="visual_vi", point_id="old-pt", embedding_hash="h"
                ),
            ]
        )
        db.commit()
        units = [
            PreparedSegmentUnit(
                "global",
                "clip",
                vectors={"visual_vi": np.ones(4, np.float32), "audio_clap": np.ones(4, np.float32)},
            )
        ]
        rt = SimpleNamespace(embedding_dim=4)
        with self.assertRaisesRegex(RuntimeError, "clap down"):
            upsert_qdrant_batch_from_units(
                _PartialQdrant(),
                rt,
                asset=a,
                version=v,
                units=units,
                segments=[s_keep],
                generation="g1",
                indexing_mode="whole_clip",
                owner_token="j1:1",
            )
        self.assertEqual(deleted, ["vis-pt-1"])
        payload = IndexedBatchCommit(
            "w1", "a1", "v1", "f" * 64, "g1", "whole_clip", units, [s_keep], {}, None, None, None
        )
        stale_pids = cleanup_stale_segments(db, payload)
        db.commit()
        self.assertEqual(stale_pids, ["old-pt"])
        self.assertEqual(list(db.scalars(select(Segment.id))), ["s_keep"])

    def test_fetch_verified_blob_rejects_tampered_sha256(self) -> None:
        ver = AssetVersion(id="v1", asset_id="a1", sha256="a" * 64, blob_key="k.png", mime="image/png", bytes=10)
        bad_store = SimpleNamespace(download_to_file=lambda _k, p: (Path(p).write_bytes(b"tampered"), "b" * 64)[1])
        with tempfile.TemporaryDirectory() as td, self.assertRaisesRegex(ValueError, "blob_integrity_mismatch"):
            fetch_verified_blob(bad_store, ver, Path(td), {})

    def test_leakage_guards_and_bootstrap_fail_closed(self) -> None:
        two_groups = [{"image_paths": ["A"]} for _ in range(3)] + [{"image_paths": ["B"]} for _ in range(3)]
        with self.assertRaisesRegex(ValueError, "insufficient_disjoint_groups_for_split"):
            build_connected_component_splits(two_groups)
        with self.assertRaisesRegex(ValueError, "paired_bootstrap_length_mismatch"):
            compute_paired_bootstrap_ci([1.0, 0.5], [1.0])
        with tempfile.TemporaryDirectory() as td:
            elig = Path(td) / "elig.jsonl"
            elig.write_text(
                "\n".join(
                    [
                        json.dumps({"image_paths": ["i1"], "answer_source": "single"}),
                        json.dumps({"image_paths": [], "answer_source": "empty"}),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            with self.assertRaises(FileNotFoundError):
                build_balanced_train_split(elig, [Path(td) / "missing_test.jsonl"], Path(td) / "out.jsonl")
            forb = Path(td) / "forb.jsonl"
            forb.write_text("", encoding="utf-8")
            rep = build_balanced_train_split(elig, [forb], Path(td) / "out.jsonl")
            self.assertEqual(rep["multi"], 0)
            self.assertEqual(rep["single"], 1)


class TestInvariantGuarantees(unittest.TestCase):
    def test_winning_segment_uses_rank_not_raw_score_and_preserves_provenance(self) -> None:
        # Target asset A is rank 1 in visual (raw 0.8) and rank 5 in BM25 (raw 50.0).
        dense = [{"score": 0.8, "payload": {"segment_id": "a_vis", "asset_id": "A"}}]
        bm25 = [(f"x_{i}", 100.0 - i) for i in range(4)] + [("a_ocr", 50.0)]
        s2a = {"a_vis": "A", "a_ocr": "A", **{f"x_{i}": f"X{i}" for i in range(4)}}
        lex_meta = {"a_ocr": {"matched_modality": "ocr", "snippet": "slide"}}
        res = fuse_rankings(dense, bm25, s2a, lex_meta, rrf_k=60, top_k=5)
        hit_a = next(h for h in res if h["asset_id"] == "A")
        self.assertEqual(hit_a["segment_id"], "a_vis")
        self.assertEqual({c["segment_id"] for c in hit_a["contributing_segments"]}, {"a_vis", "a_ocr"})
        # Hydration must drop contributing segments from another asset or version.
        asset_a = Asset(
            id="A", workspace_id="w1", kind="video", filename="a.mp4", status="READY", active_generation="g1"
        )
        seg_v1 = Segment(id="a_vis", asset_version_id="v1", generation="g1", kind="keyframe", start_ms=0, end_ms=1000)
        seg_o1 = Segment(id="a_ocr", asset_version_id="v1", generation="g1", kind="shot", start_ms=0, end_ms=5000)
        seg_bad = Segment(id="a_old", asset_version_id="v0", generation="g1", kind="shot", start_ms=0, end_ms=5000)
        rows = {
            ("A", "a_vis"): (asset_a, seg_v1),
            ("A", "a_ocr"): (asset_a, seg_o1),
            ("A", "a_old"): (asset_a, seg_bad),
        }
        hit_a["contributing_segments"].append({"modality": "asr", "segment_id": "a_old", "rank": 1})
        ev = _build_evidence_list(asset_a, seg_v1, hit_a, "whole_clip", rows)
        self.assertEqual({e["segment_id"] for e in ev}, {"a_vis", "a_ocr"})

    def test_temporal_coverage_f1_prefers_tight_proposal_over_long_window(self) -> None:
        props = [
            TemporalProposal("v1", 0, 64000, 0.5, "long", "multiscale"),
            TemporalProposal("v1", 10000, 14000, 0.5, "tight", "multiscale"),
        ]
        spans = [TemporalEvidenceSpan("s1", 10500, 13500, 1.0, "asr", "v1", "mốc thời gian")]
        out, hits = fuse_temporal_modalities(props, asr_spans=spans)
        self.assertEqual(hits["asr_hits"], 1)
        self.assertEqual(out[0].segment_id, "tight")
        self.assertEqual(out[0].modality, "hybrid_moment")
        self.assertEqual(out[1].modality, "multiscale")

    def test_moment_reranker_attaches_only_overlapping_same_video_spans(self) -> None:
        props = [TemporalProposal("v1", 10000, 15000, 0.5, "p1", "multiscale")]
        ocr_sp = [
            TemporalEvidenceSpan("o_hit", 11000, 14000, 1.0, "ocr", "v1", "OCR đúng đoạn"),
            TemporalEvidenceSpan("o_far", 30000, 35000, 1.0, "ocr", "v1", "OCR ngoài đoạn"),
            TemporalEvidenceSpan("o_other", 11000, 14000, 1.0, "ocr", "v2", "OCR video khác"),
        ]
        asr_sp = [
            TemporalEvidenceSpan(
                "a_timed",
                0,
                60000,
                1.0,
                "asr",
                "v1",
                "full transcript leak",
                timed_spans=((1000, 4000, "đầu"), (11000, 13000, "giữa đúng"), (40000, 45000, "cuối")),
            ),
            TemporalEvidenceSpan("a_untimed_wide", 0, 60000, 0.9, "asr", "v1", "untimed clip leak"),
        ]
        with patch(
            "apps.api.services.search_pipeline.moment_localization.sample_video_segment_frames",
            return_value=[(object(), 12000)],
        ):
            cands = _build_proposal_candidates(Path("x.mp4"), "v1", props, 1, aux_spans=(ocr_sp, asr_sp, []))
        self.assertEqual(cands[0].ocr_text, "OCR đúng đoạn")
        self.assertEqual(cands[0].asr_text, "giữa đúng")

    def test_temporal_span_fusion_is_invariant_to_db_row_order(self) -> None:
        from src.vietmedia.retrieval.temporal_fusion import _map_spans_to_proposals

        props = [
            TemporalProposal("v1", 0, 10000, 0.5, "p_a", "multiscale"),
            TemporalProposal("v1", 10000, 20000, 0.5, "p_b", "multiscale"),
        ]
        sp_low = TemporalEvidenceSpan("s_low", 1000, 9000, 0.2, "asr", "v1")
        sp_high = TemporalEvidenceSpan("s_high", 11000, 19000, 0.9, "asr", "v1")
        mapped1, _ = _map_spans_to_proposals(props, [sp_low, sp_high])
        mapped2, _ = _map_spans_to_proposals(props, [sp_high, sp_low])
        self.assertEqual(mapped1, ["p_b", "p_a"])
        self.assertEqual(mapped1, mapped2)
        out1, _ = fuse_temporal_modalities(props, asr_spans=[sp_low, sp_high])
        out2, _ = fuse_temporal_modalities(props, asr_spans=[sp_high, sp_low])
        self.assertEqual([p.segment_id for p in out1], [p.segment_id for p in out2])

    def test_qa_temporal_join_keeps_overlapping_keyframe_when_audio_chunk_exists(self) -> None:
        db = _sqlite_session()
        ws = Workspace(id="w1", name="WS")
        a = Asset(id="a1", workspace_id="w1", kind="video", filename="v.mp4", status="READY", active_generation="g1")
        v = AssetVersion(id="v1", asset_id="a1", sha256="4" * 64, blob_key="k", mime="video/mp4", bytes=10)
        clip = Segment(
            id="clip",
            asset_version_id="v1",
            generation="g1",
            kind="clip",
            unit_key="global",
            start_ms=0,
            end_ms=60000,
        )
        kf = Segment(
            id="kf38",
            asset_version_id="v1",
            generation="g1",
            kind="keyframe",
            unit_key="kf_38",
            start_ms=38000,
            end_ms=42000,
        )
        aud = Segment(
            id="aud41",
            asset_version_id="v1",
            generation="g1",
            kind="audio_chunk",
            unit_key="aud_41",
            start_ms=41000,
            end_ms=43000,
        )
        db.add_all(
            [
                ws,
                a,
                v,
                clip,
                kf,
                aud,
                Artifact(
                    segment_id="clip", modality="ocr", text_content="thumb0", producer_version="o", source_hash="0"
                ),
                Artifact(
                    segment_id="kf38", modality="ocr", text_content="slide38", producer_version="o", source_hash="1"
                ),
            ]
        )
        db.commit()
        ocr, _asr, _ev = load_segment_multimodal_texts(db, clip, start_ms=40000, end_ms=50000)
        self.assertEqual(ocr, "slide38")

    def test_login_rate_limiter_stays_bounded(self) -> None:
        _LOGIN_ATTEMPTS.clear()
        for i in range(_LOGIN_MAX_KEYS + 10):
            _check_login_rate_limit(f"10.0.0.1:u{i}@example.com")
        self.assertLessEqual(len(_LOGIN_ATTEMPTS), _LOGIN_MAX_KEYS)
        _LOGIN_ATTEMPTS.clear()


if __name__ == "__main__":
    unittest.main()
