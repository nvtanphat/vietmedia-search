"""Regression tests for RuntimePolicy, exact token-estimation contract, and un-hardcoded RAG parity."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock

from PIL import Image

from offline.evaluation.validation import (
    attribute_counterfactual_gaps,
    compute_independent_sustainable_rps,
    select_candidates_by_policy,
)
from src.vietmedia.config import ReleaseLock, RuntimePolicy, canonical_json_sha256
from src.vietmedia.grounding import EvidenceCandidate
from src.vietmedia.qa import Qwen3VLAdapter, SelectiveAnswerPolicy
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
        self.assertEqual(rp.qa_effective["patch_multiple"], 32)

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
            {"top1_visual": 0.9, "visual_margin": 0.2, "ocr_overlap": 0.8, "bm25_top1": 8.0, "mean_logprob": -0.05, "source_coverage": 0.5},
            {"top1_visual": 0.8, "visual_margin": 0.1, "ocr_overlap": 0.7, "bm25_top1": 6.0, "mean_logprob": -0.1, "source_coverage": 1.0},
            {"top1_visual": 0.1, "visual_margin": 0.0, "ocr_overlap": 0.0, "bm25_top1": 0.0, "mean_logprob": -0.9, "source_coverage": 0.5},
            {"top1_visual": 0.2, "visual_margin": 0.01, "ocr_overlap": 0.0, "bm25_top1": 0.2, "mean_logprob": -0.8, "source_coverage": 0.5},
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
            {"question_id": "q1", "kind": "single", "answer": "50%", "answer_source": "image-span", "image_paths": ["a.png"]},
            {"question_id": "q2", "kind": "single", "answer": "tăng", "answer_source": "non-extractive", "image_paths": ["z.png"]},
        ]
        cf = attribute_counterfactual_gaps(
            items,
            oracle_preds=[{"anls": 1.0}, {"anls": 1.0}],
            rag_preds=[{"anls": 0.2, "token_f1": 0.1, "supplied_images": ["a.png", "b.png"]}, {"anls": 0.0, "token_f1": 0.0, "supplied_images": ["a.png"]}],
            rel_only_preds=[{"anls": 1.0}, {"anls": 0.0}],
        )
        self.assertEqual(cf["cause_by_qid"]["q1"], "distractor_interference")
        self.assertEqual(cf["cause_by_qid"]["q2"], "missing_relevant_sources")
        self.assertAlmostEqual(cf["total_oracle_to_rag_gap"], -0.9, places=3)

    def test_independent_sustainable_rps_calculation(self) -> None:
        rps = compute_independent_sustainable_rps({
            "retrieval_text_uncached": {"avg_ms": 40.0},
            "qa_single_1img": {"latency": {"avg_ms": 3500.0}},
            "qa_multi_2img": {"latency": {"avg_ms": 4500.0}},
        })
        self.assertGreater(rps, 0.30)
        self.assertLess(rps, 0.40)


if __name__ == "__main__":
    unittest.main()
