"""Regression tests for RuntimePolicy, exact token-estimation contract, and un-hardcoded RAG parity."""

from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from apps.api.db import Artifact, Asset, AssetVersion, Base, EmbeddingRef, Segment
from apps.api.services.qa import execute_grounded_qa
from apps.api.services.search import execute_search
from apps.api.storage import QdrantStore
from offline.evaluation.validation import (
    attribute_counterfactual_gaps,
    compute_independent_sustainable_rps,
    compute_overload_metrics,
    select_candidates_by_policy,
)
from src.vietmedia.config import ReleaseLock, RuntimePolicy, canonical_json_sha256, load_runtime_policy
from src.vietmedia.grounding import EvidenceCandidate
from src.vietmedia.perception import format_ocr_context
from src.vietmedia.qa import QAResponse, Qwen3VLAdapter, SelectiveAnswerPolicy, build_ocr_bm25_index
from src.vietmedia.serving.app import create_serving_app
from src.vietmedia.serving.client import RemoteAIRuntime
from src.vietmedia.serving.runtime import AIRuntime, ServingSettings

REPO_ROOT = Path(__file__).resolve().parents[3]


class RuntimePolicyParityTests(unittest.TestCase):
    def test_runtime_policy_validates_against_immutable_release_lock(self) -> None:
        lock_path = REPO_ROOT / "configs/releases/release_lock.json"
        rp_path = REPO_ROOT / "configs/releases/runtime_policy.json"
        lock = ReleaseLock.from_file(lock_path)
        rp = RuntimePolicy.from_file(rp_path)
        rp.validate(release_lock=lock, release_lock_path=lock_path)
        # Historical release_lock.json stays untouched at 28; effective runtime policy enforces 32.
        self.assertEqual(lock.qa.patch_multiple, 28)
        self.assertEqual(rp.qa_effective.patch_multiple, 32)

    def test_runtime_policy_rejects_tampered_selective_checksum(self) -> None:
        lock_path = REPO_ROOT / "configs/releases/release_lock.json"
        lock = ReleaseLock.from_file(lock_path)
        rp_raw = json.loads((REPO_ROOT / "configs/releases/runtime_policy.json").read_text(encoding="utf-8"))
        sel = {
            "enabled": True,
            "variant": "a2_fast",
            "fit_split": "dev_60_disjoint_fit",
            "threshold": 0.65,
            "bias": 0.1,
            "feature_schema": ["top1_visual"],
            "weights": {"top1_visual": 1.2},
            "model_revision": lock.qa.model_revision,
            "adapter_sha256": lock.qa.adapter.sha256,
        }
        sel["policy_sha256"] = canonical_json_sha256(sel)
        rp_raw["selective"] = sel
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "rp.json"
            p.write_text(json.dumps(rp_raw), encoding="utf-8")
            rp = RuntimePolicy.from_file(p)
            rp.validate(release_lock=lock, release_lock_path=lock_path)
            rp_raw["selective"]["weights"]["top1_visual"] = 9.9
            p.write_text(json.dumps(rp_raw), encoding="utf-8")
            with self.assertRaises(ValueError):
                RuntimePolicy.from_file(p).validate(release_lock=lock, release_lock_path=lock_path)

    def test_airuntime_uses_effective_32px_grid_without_mutating_lock(self) -> None:
        lock_path = REPO_ROOT / "configs/releases/release_lock.json"
        rp_path = REPO_ROOT / "configs/releases/runtime_policy.json"
        rt = AIRuntime(
            ServingSettings(
                release_lock_path=lock_path,
                runtime_policy_path=rp_path,
                release_base_dir=REPO_ROOT,
                ai_verify_adapter_files=False,
                ai_enable_local_load=False,
            )
        )
        try:
            self.assertEqual(rt.lock_spec.qa.patch_multiple, 28)
            self.assertEqual(rt.effective_qa_config.patch_multiple, 32)
            self.assertEqual(rt.metadata()["effective_patch_multiple"], 32)
        finally:
            rt.shutdown()

    def test_estimate_request_tokens_uses_processor_grid_when_loaded(self) -> None:
        adapter = Qwen3VLAdapter()
        fake_proc = MagicMock()
        fake_ids = MagicMock()
        fake_ids.shape = (1, 1280)
        fake_proc.apply_chat_template.return_value = {
            "input_ids": fake_ids,
            "image_grid_thw": [[1, 64, 64]],  # 4096 / 4 = 1024 visual tokens
        }
        adapter.processor = fake_proc
        img = Image.new("RGB", (640, 640))
        info = adapter.estimate_request_tokens("Câu hỏi kiểm thử", [img])
        self.assertTrue(info["exact"])
        self.assertEqual(info["input_tokens"], 1280)
        self.assertEqual(info["visual_tokens"], 1024)
        self.assertEqual(info["text_tokens"], 256)
        self.assertEqual(info["spatial_factor"], 32)

    def test_selective_fast_feature_subset_fitting(self) -> None:
        sigs = [
            {
                "top1_visual": 0.9,
                "visual_margin": 0.2,
                "ocr_overlap": 0.8,
                "bm25_top1": 8.0,
                "mean_logprob": -0.05,
                "source_coverage": 0.5,
            },
            {
                "top1_visual": 0.8,
                "visual_margin": 0.1,
                "ocr_overlap": 0.7,
                "bm25_top1": 6.0,
                "mean_logprob": -0.1,
                "source_coverage": 1.0,
            },
            {
                "top1_visual": 0.1,
                "visual_margin": 0.0,
                "ocr_overlap": 0.0,
                "bm25_top1": 0.0,
                "mean_logprob": -0.9,
                "source_coverage": 0.5,
            },
            {
                "top1_visual": 0.2,
                "visual_margin": 0.01,
                "ocr_overlap": 0.0,
                "bm25_top1": 0.2,
                "mean_logprob": -0.8,
                "source_coverage": 0.5,
            },
        ]
        pol = SelectiveAnswerPolicy.fit_logistic_calibrated(
            sigs,
            [1, 1, 0, 0],
            feature_keys=["top1_visual", "ocr_overlap", "mean_logprob"],
        )
        self.assertEqual(set(pol.weights.keys()), {"top1_visual", "ocr_overlap", "mean_logprob"})
        self.assertGreater(pol.score(sigs[0]), pol.score(sigs[2]))

    def test_selection_policies_and_counterfactual_attribution(self) -> None:
        cands = [
            EvidenceCandidate("a.png", "a.png", 0.032, 1, "rrf_hybrid", parent_id="a.png"),
            EvidenceCandidate("b.png", "b.png", 0.025, 2, "rrf_hybrid", parent_id="b.png"),
            EvidenceCandidate("c.png", "c.png", 0.010, 3, "rrf_hybrid", parent_id="c.png"),
            EvidenceCandidate("d.png", "d.png", 0.008, 4, "rrf_hybrid", parent_id="d.png"),
        ]
        self.assertEqual(len(select_candidates_by_policy(cands, "giá bao nhiêu", policy="fixed_k2")), 2)
        self.assertEqual(len(select_candidates_by_policy(cands, "giá bao nhiêu", policy="fixed_k4")), 4)
        rel_aw = select_candidates_by_policy(
            cands,
            "doanh thu năm 2024",
            policy="relevance_aware_rrf",
            ocr_by_id={"a.png": "biểu đồ", "b.png": "khác", "c.png": "doanh thu năm 2024", "d.png": "x"},
        )
        self.assertEqual([c.source_id for c in rel_aw], ["a.png", "b.png", "c.png"])

        items = [
            {
                "question_id": "q1",
                "kind": "single",
                "answer": "50%",
                "answer_source": "image-span",
                "image_paths": ["a.png"],
            },
            {
                "question_id": "q2",
                "kind": "single",
                "answer": "tăng",
                "answer_source": "non-extractive",
                "image_paths": ["z.png"],
            },
        ]
        cf = attribute_counterfactual_gaps(
            items,
            oracle_preds=[{"anls": 1.0}, {"anls": 1.0}],
            rag_preds=[
                {"anls": 0.2, "token_f1": 0.1, "supplied_images": ["a.png", "b.png"]},
                {"anls": 0.0, "token_f1": 0.0, "supplied_images": ["a.png"]},
            ],
            rel_only_preds=[{"anls": 1.0}, {"anls": 0.0}],
        )
        self.assertEqual(cf["cause_by_qid"]["q1"], "distractor_interference")
        self.assertEqual(cf["cause_by_qid"]["q2"], "missing_relevant_sources")
        self.assertAlmostEqual(cf["total_oracle_to_rag_gap"], -0.9, places=3)

    def test_independent_sustainable_rps_calculation(self) -> None:
        rps = compute_independent_sustainable_rps(
            {
                "retrieval_text_uncached": {"avg_ms": 40.0},
                "qa_single_1img": {"latency": {"avg_ms": 3500.0}},
                "qa_multi_2img": {"latency": {"avg_ms": 4500.0}},
            }
        )
        self.assertGreater(rps, 0.30)
        self.assertLess(rps, 0.40)

    def test_runtime_policy_missing_fails_closed(self) -> None:
        lock_path = REPO_ROOT / "configs/releases/release_lock.json"
        missing = REPO_ROOT / "configs/releases/does_not_exist_policy.json"
        with self.assertRaises(FileNotFoundError):
            AIRuntime(
                ServingSettings(
                    release_lock_path=lock_path,
                    runtime_policy_path=missing,
                    release_base_dir=REPO_ROOT,
                    ai_verify_adapter_files=False,
                    ai_enable_local_load=False,
                )
            )
        lock = ReleaseLock.from_file(lock_path)
        with self.assertRaises(FileNotFoundError):
            load_runtime_policy(
                ServingSettings(release_lock_path=lock_path, runtime_policy_path=missing, release_base_dir=REPO_ROOT),
                lock,
                lock_path,
            )
        # Explicit None disables runtime policy intentionally.
        self.assertIsNone(
            load_runtime_policy(
                ServingSettings(release_lock_path=lock_path, runtime_policy_path=None, release_base_dir=REPO_ROOT),
                lock,
                lock_path,
            )
        )

    def test_remote_runtime_and_serving_app_propagate_mean_logprob(self) -> None:
        lock_path = REPO_ROOT / "configs/releases/release_lock.json"
        rp_path = REPO_ROOT / "configs/releases/runtime_policy.json"
        settings = ServingSettings(
            release_lock_path=lock_path,
            runtime_policy_path=rp_path,
            release_base_dir=REPO_ROOT,
            ai_service_url="http://testserver",
            ai_service_token="test-internal-token",
            ai_verify_adapter_files=False,
            ai_enable_local_load=False,
        )
        lock = ReleaseLock.from_file(lock_path)
        seen_kwargs: dict = {}

        class _StubRT:
            def __init__(self) -> None:
                from src.vietmedia.config import RuntimePolicy, compute_active_generation

                self.lock_spec = lock
                self.active_generation = compute_active_generation(lock, RuntimePolicy.from_file(rp_path))

            def ready(self):
                return True, {"status": "ok"}

            def answer_qa(self, **kwargs):
                seen_kwargs.update(kwargs)
                return QAResponse(
                    status="answered",
                    answer_vi="42%",
                    cited_evidence_ids=["ev_0"],
                    latency_ms=111.0,
                    mean_logprob=-0.1234,
                )

            def shutdown(self):
                return None

        app = create_serving_app(settings, runtime=_StubRT())
        with TestClient(app) as client:
            remote = RemoteAIRuntime(settings, http_client=client)
            from src.vietmedia.grounding import EvidenceItem

            resp = remote.answer_qa(
                question_vi="Tỷ lệ là bao nhiêu?",
                images=[Image.new("RGB", (32, 32))],
                evidence=[EvidenceItem("ev_0", "img_0", "image")],
                qa_mode="QA-C0",
                return_logprobs=True,
            )
        self.assertTrue(seen_kwargs.get("return_logprobs"))
        self.assertAlmostEqual(resp.mean_logprob or 0.0, -0.1234, places=4)

    def test_clean_ocr_bm25_parity_and_bm25_visual_signals_and_e2e_latency(self) -> None:
        engine = create_engine(
            "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool, future=True
        )
        Base.metadata.create_all(engine)
        Session = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)

        with tempfile.TemporaryDirectory() as td:
            img_path = Path(td) / "a.png"
            Image.new("RGB", (32, 32), color=(50, 100, 150)).save(img_path)

            class _MemStore:
                def download_to_file(self, key: str, dest: Path) -> str:
                    dest.write_bytes(img_path.read_bytes())
                    return "0" * 64

                def presign_get(self, key: str) -> str:
                    return f"http://mem/{key}"

            captured_qa_kwargs: dict = {}
            captured_sel_kwargs: dict = {}
            lock = ReleaseLock.from_file(REPO_ROOT / "configs/releases/release_lock.json")
            rp = RuntimePolicy.from_file(REPO_ROOT / "configs/releases/runtime_policy.json")

            class _RT:
                active_generation = "g_test000000000000"
                embedding_dim = 4
                lock_spec = lock
                runtime_policy = rp
                effective_qa_config = lock.qa

                def encode_query_text(self, q: str):
                    return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), False

                def answer_qa(self, **kwargs):
                    captured_qa_kwargs.update(kwargs)
                    return QAResponse(
                        status="answered",
                        answer_vi="15%",
                        cited_evidence_ids=["ev_0"],
                        latency_ms=50.0,
                        mean_logprob=-0.08,
                    )

                def evaluate_selective_gate(self, **kwargs):
                    captured_sel_kwargs.update(kwargs)
                    return {
                        "enabled": True,
                        "should_answer": True,
                        "score": 0.91,
                        "threshold": 0.7755,
                        "verify_latency_ms": 120.5,
                    }

            class _Qdrant:
                def search_vectors(self, **kwargs):
                    return [
                        {
                            "point_id": "pt1",
                            "score": 0.82,
                            "payload": {
                                "workspace_id": "ws1",
                                "asset_id": "a1",
                                "segment_id": "s1",
                                "asset_version_id": "v_a1",
                                "generation": _RT.active_generation,
                                "kind": "image",
                                "segment_kind": "image",
                            },
                        },
                        {
                            "point_id": "pt2",
                            "score": 0.61,
                            "payload": {
                                "workspace_id": "ws1",
                                "asset_id": "a2",
                                "segment_id": "s2",
                                "asset_version_id": "v_a2",
                                "generation": _RT.active_generation,
                                "kind": "image",
                                "segment_kind": "image",
                            },
                        },
                    ]

            clean_a = format_ocr_context(
                [
                    {
                        "text": "Doanh thu quý 1 tăng 15%",
                        "confidence": 0.9,
                        "polygon": [[0, 0], [10, 0], [10, 10], [0, 10]],
                    }
                ],
                source_image_id=None,
                min_confidence=0.25,
            )
            clean_b = format_ocr_context(
                [
                    {
                        "text": "Thời tiết hôm nay nắng đẹp",
                        "confidence": 0.9,
                        "polygon": [[0, 0], [10, 0], [10, 10], [0, 10]],
                    }
                ],
                source_image_id=None,
                min_confidence=0.25,
            )
            self.assertFalse(clean_a.startswith("["))

            with Session() as db:
                for aid, sid, pid, fname, ocr_txt, cap_txt in [
                    ("a1", "s1", "pt1", "chart_alpha.png", clean_a, "thời tiết"),
                    ("a2", "s2", "pt2", "doanh_thu_quy_1_tang_15.png", clean_b, "doanh thu quý 1 tăng 15%"),
                ]:
                    db.add(
                        Asset(
                            id=aid,
                            workspace_id="ws1",
                            kind="image",
                            filename=fname,
                            status="READY",
                            active_generation="g_test000000000000",
                        )
                    )
                    db.add(
                        AssetVersion(
                            id=f"v_{aid}",
                            asset_id=aid,
                            blob_key=f"{aid}.png",
                            mime="image/png",
                            bytes=10,
                            sha256="0" * 64,
                        )
                    )
                    db.add(
                        Segment(
                            id=sid,
                            asset_version_id=f"v_{aid}",
                            generation="g_test000000000000",
                            kind="image",
                            thumbnail_key=f"{aid}.png",
                            feature_state="ready",
                        )
                    )
                    db.add(
                        EmbeddingRef(
                            segment_id=sid,
                            generation="g_test000000000000",
                            vector_name=QdrantStore.VECTOR_NAME,
                            point_id=pid,
                            embedding_hash="1" * 64,
                        )
                    )
                    db.add(
                        Artifact(
                            segment_id=sid,
                            modality="ocr",
                            text_content=ocr_txt,
                            confidence=0.9,
                            producer_version="easyocr-vi",
                            source_hash="0" * 64,
                        )
                    )
                    db.add(
                        Artifact(
                            segment_id=sid,
                            modality="caption",
                            text_content=cap_txt,
                            confidence=0.9,
                            producer_version="cap",
                            source_hash="0" * 64,
                        )
                    )
                db.commit()

                # Clean OCR-BM25 parity: must match offline build_ocr_bm25_index and ignore filename/caption!
                offline_bm25 = build_ocr_bm25_index({"s1": clean_a, "s2": clean_b})
                off_top = offline_bm25.search("doanh thu quý 1 tăng 15%", top_k=2)[0]
                prod_res = execute_search(
                    db,
                    _MemStore(),
                    _Qdrant(),
                    _RT(),
                    workspace_id="ws1",
                    query_vi="doanh thu quý 1 tăng 15%",
                    top_k=2,
                    mode="bm25",
                    lexical_only_ocr=True,
                )
                self.assertEqual(prod_res["results"][0]["segment_id"], off_top[0])
                self.assertAlmostEqual(prod_res["results"][0]["ranking_score"], off_top[1], places=5)
                self.assertEqual(prod_res["lexical_sources"], ["ocr"])

                # QA end-to-end: gets real top1_visual/visual_margin, mean_logprob, and includes verify latency!
                out = execute_grounded_qa(
                    db, _MemStore(), _Qdrant(), _RT(), workspace_id="ws1", question_vi="doanh thu quý 1 tăng 15%"
                )
                self.assertTrue(captured_qa_kwargs.get("return_logprobs"))
                self.assertAlmostEqual(captured_sel_kwargs.get("mean_logprob") or 0.0, -0.08, places=4)
                rsig = captured_sel_kwargs.get("retrieval_signals") or {}
                self.assertAlmostEqual(rsig.get("top1_visual", 0.0), 0.82, places=4)
                self.assertAlmostEqual(rsig.get("visual_margin", 0.0), 0.21, places=4)
                self.assertGreaterEqual(out["latency_breakdown_ms"]["selective_verify_ms"], 120.5)
                self.assertGreaterEqual(out["latency_ms"], 170.0)

    def test_overload_metrics_includes_unserved_rejection_rate(self) -> None:
        m = compute_overload_metrics(
            offered=84,
            completed=52,
            rejected_capacity=20,
            rejected_deadline=12,
            timeout_queue=0,
            timeout_exec=0,
            failed_oom=0,
            failed_other=0,
            observation_window_s=90.0,
            slo_met=52,
            sustainable_budget_requests=58,
        )
        self.assertEqual(m["excess_offered"], 26)
        self.assertEqual(m["overload_rejection_rate"], 1.0)
        self.assertEqual(m["unserved_rejection_rate"], 1.0)

    def test_rag_ablation_gates_active_winner_not_hardcoded_r2(self) -> None:
        ab_src = (REPO_ROOT / "offline/evaluation/validation/rag/ablation.py").read_text(encoding="utf-8")
        rep_src = (REPO_ROOT / "offline/evaluation/validation/rag/ablation_reports.py").read_text(encoding="utf-8")
        self.assertNotIn('gate("evidence_recall_at_5_r2"', ab_src + rep_src)
        self.assertIn('"evidence_recall_at_5_active"', rep_src)

    def test_active_generation_changes_with_embedding_generation_tag(self) -> None:
        lock_path = REPO_ROOT / "configs/releases/release_lock.json"
        rp_path = REPO_ROOT / "configs/releases/runtime_policy.json"
        rt_base = AIRuntime(
            ServingSettings(
                release_lock_path=lock_path,
                runtime_policy_path=None,
                release_base_dir=REPO_ROOT,
                ai_verify_adapter_files=False,
                ai_enable_local_load=False,
            )
        )
        rt_pol = AIRuntime(
            ServingSettings(
                release_lock_path=lock_path,
                runtime_policy_path=rp_path,
                release_base_dir=REPO_ROOT,
                ai_verify_adapter_files=False,
                ai_enable_local_load=False,
            )
        )
        try:
            self.assertNotEqual(rt_base.active_generation, rt_pol.active_generation)
            # Default production policy keeps E0 (no unpromoted E2 default).
            self.assertEqual(
                rt_pol.effective_retrieval_config.adapter.sha256, rt_base.lock_spec.retrieval.adapter.sha256
            )
            self.assertEqual(rt_pol.runtime_policy.retrieval.mode, "bm25")
        finally:
            rt_base.shutdown()
            rt_pol.shutdown()

    def test_effective_adapter_override_requires_path_and_changes_generation(self) -> None:
        lock_path = REPO_ROOT / "configs/releases/release_lock.json"
        lock = ReleaseLock.from_file(lock_path)
        rp_raw = json.loads((REPO_ROOT / "configs/releases/runtime_policy.json").read_text(encoding="utf-8"))

        # Override SHA without explicit path MUST fail closed (blocks E0-loaded-as-E2 bug!).
        rp_bad = dict(rp_raw)
        rp_bad["retrieval"] = {**rp_raw["retrieval"], "effective_adapter_sha256": "d" * 64}
        rp_bad["retrieval"].pop("effective_adapter_path", None)
        with tempfile.TemporaryDirectory() as td:
            p_bad = Path(td) / "bad.json"
            p_bad.write_text(json.dumps(rp_bad), encoding="utf-8")
            with self.assertRaises(ValueError):
                RuntimePolicy.from_file(p_bad).validate(release_lock=lock)

            # Valid explicit override changes effective_retrieval_config AND active_generation (even with same tag).
            fake_ad = Path(td) / "adapter_model.safetensors"
            fake_ad.write_bytes(b"weights")
            (Path(td) / "adapter_config.json").write_text(
                json.dumps({"base_model_name_or_path": lock.retrieval.model_id}), encoding="utf-8"
            )
            rp_ok = dict(rp_raw)
            rp_ok["retrieval"] = {
                **rp_raw["retrieval"],
                "effective_adapter_path": str(fake_ad),
                "effective_adapter_sha256": "e" * 64,
            }
            p_ok = Path(td) / "ok.json"
            p_ok.write_text(json.dumps(rp_ok), encoding="utf-8")
            pol_e0 = RuntimePolicy.from_file(REPO_ROOT / "configs/releases/runtime_policy.json")
            pol_ok = RuntimePolicy.from_file(p_ok)
            pol_ok.validate(release_lock=lock)
            self.assertEqual(pol_ok.effective_retrieval_config(lock).adapter.sha256, "e" * 64)
            self.assertEqual(pol_ok.effective_retrieval_config(lock).adapter.path, str(fake_ad))
            self.assertNotEqual(pol_ok.compute_active_generation(lock), pol_e0.compute_active_generation(lock))

            # AIRuntime with verify_adapter_files=True MUST fail closed on mismatched E2 checksum at startup.
            # Build a self-contained temp lock pointing to a valid temp base adapter so this test never depends on gitignored runs/.
            base_ad = Path(td) / "base_adapter_model.safetensors"
            base_ad.write_bytes(b"base-weights")
            base_sha = hashlib.sha256(b"base-weights").hexdigest()
            (Path(td) / "adapter_config.json").write_text(
                json.dumps({"base_model_name_or_path": lock.retrieval.model_id}), encoding="utf-8"
            )
            qa_ad = Path(td) / "qa_adapter_model.safetensors"
            qa_ad.write_bytes(b"qa-weights")
            qa_sha = hashlib.sha256(b"qa-weights").hexdigest()
            tmp_lock_raw = json.loads(lock_path.read_text(encoding="utf-8"))
            tmp_lock_raw["retrieval"]["adapter"]["path"] = str(base_ad)
            tmp_lock_raw["retrieval"]["adapter"]["sha256"] = base_sha
            tmp_lock_raw["qa"]["adapter"]["path"] = str(qa_ad)
            tmp_lock_raw["qa"]["adapter"]["sha256"] = qa_sha
            tmp_lock_p = Path(td) / "release_lock.json"
            tmp_lock_p.write_text(json.dumps(tmp_lock_raw), encoding="utf-8")
            rp_ok["base_retrieval_adapter_sha256"] = base_sha
            rp_ok["base_qa_adapter_sha256"] = qa_sha
            rp_ok["selective"] = {"enabled": False}
            p_ok_ci = Path(td) / "ok_ci.json"
            p_ok_ci.write_text(json.dumps(rp_ok), encoding="utf-8")
            with self.assertRaises(ValueError):
                AIRuntime(
                    ServingSettings(
                        release_lock_path=tmp_lock_p,
                        runtime_policy_path=p_ok_ci,
                        release_base_dir=Path(td),
                        ai_verify_adapter_files=True,
                        ai_enable_local_load=False,
                    )
                )

    def test_remote_runtime_ready_rejects_policy_or_generation_mismatch(self) -> None:
        lock_path = REPO_ROOT / "configs/releases/release_lock.json"
        rp_path = REPO_ROOT / "configs/releases/runtime_policy.json"
        lock = ReleaseLock.from_file(lock_path)
        settings = ServingSettings(
            release_lock_path=lock_path,
            runtime_policy_path=rp_path,
            release_base_dir=REPO_ROOT,
            ai_service_url="http://testserver",
            ai_service_token="test-internal-token",
            ai_verify_adapter_files=False,
            ai_enable_local_load=False,
        )

        class _MismatchRT:
            def __init__(self, gen: str, pol_ck: str) -> None:
                self.lock_spec = lock
                self.active_generation = gen
                self._pol_ck = pol_ck

            def ready(self):
                return True, {
                    "status": "ok",
                    "active_generation": self.active_generation,
                    "runtime_policy_checksum": self._pol_ck,
                }

            def shutdown(self):
                return None

        pol = RuntimePolicy.from_file(rp_path)
        good_gen = pol.compute_active_generation(lock)
        good_ck = pol.checksum()

        with TestClient(create_serving_app(settings, runtime=_MismatchRT(good_gen, "bad_ck"))) as c1:
            ok1, info1 = RemoteAIRuntime(settings, http_client=c1).ready()
            self.assertFalse(ok1)
            self.assertEqual(info1["status"], "runtime_policy_checksum_mismatch")

        with TestClient(create_serving_app(settings, runtime=_MismatchRT("g_wrong", good_ck))) as c2:
            ok2, info2 = RemoteAIRuntime(settings, http_client=c2).ready()
            self.assertFalse(ok2)
            self.assertEqual(info2["status"], "active_generation_mismatch")

        with TestClient(create_serving_app(settings, runtime=_MismatchRT(good_gen, good_ck))) as c3:
            ok3, _info3 = RemoteAIRuntime(settings, http_client=c3).ready()
            self.assertTrue(ok3)


if __name__ == "__main__":
    unittest.main()
