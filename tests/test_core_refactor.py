import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts.package_core import build_core_bundle
from src.vietmedia.configuration import LoRAAdapterSpec, QAConfig, ReleaseLock
from src.vietmedia.eval.qa_metrics import compute_exact_match, normalize_answer_vi
from src.vietmedia.grounding import EvidenceItem, QAClaim, validate_claims
from src.vietmedia.qa import AdapterVerificationError, Qwen3VLAdapter, QwenVLConfig, parse_structured_qa_output
from src.vietmedia.retrieval import (
    chunked_exact_topk,
    normalize_query_vi,
    validate_and_normalize_embeddings,
    validate_unique_ids,
)
from src.vietmedia.training import CheckpointMetadata, validate_resumable_checkpoint


class CoreRefactorTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.addCleanup(self.temp.cleanup)

    def test_release_lock_file_valid_as_draft_and_rejects_frozen_when_unlocked(self):
        lock_path = Path("configs/releases/release_lock.json")
        lock = ReleaseLock.from_file(lock_path)
        lock.validate(require_locked=False)
        with self.assertRaisesRegex(ValueError, "status='locked'"):
            lock.validate(require_locked=True)

    def test_lora_adapter_missing_or_bad_checksum_never_falls_back(self):
        bad_spec = LoRAAdapterSpec(
            path=str(self.root / "missing.safetensors"),
            sha256="0" * 64,
            base_model_id="Qwen/Qwen3-VL-8B-Instruct",
        )
        cfg = QwenVLConfig(mode="qlora", adapter=bad_spec)
        with self.assertRaises(AdapterVerificationError):
            Qwen3VLAdapter(cfg).load()

        real_file = self.root / "adapter.safetensors"
        real_file.write_bytes(b"fake-weights")
        wrong_sha = LoRAAdapterSpec(
            path=str(real_file),
            sha256="f" * 64,
            base_model_id="Qwen/Qwen3-VL-8B-Instruct",
        )
        with self.assertRaisesRegex(AdapterVerificationError, "checksum mismatch"):
            Qwen3VLAdapter(QwenVLConfig(mode="qlora", adapter=wrong_sha)).load()

    def test_qa_config_rejects_fa2_and_non_qwen(self):
        with self.assertRaisesRegex(ValueError, "FlashAttention-2"):
            QAConfig(attn_implementation="flash_attention_2").validate()
        with self.assertRaisesRegex(ValueError, "Only Qwen/Qwen3-VL-8B-Instruct"):
            QAConfig(model_id="some/other-vlm").validate()

    def test_grounding_separates_ref_validity_source_and_semantic(self):
        ev = [EvidenceItem(evidence_id="ev_1", source_image_id="img_a.jpg", ocr_text="Doanh thu 10,5%")]
        audit = validate_claims(
            [QAClaim(text_vi="Tăng 10,5%", evidence_ids=["ev_1"], quote="10,5%")],
            ev,
            annotated_relevant_sources={"img_b.jpg"},
        )
        self.assertTrue(audit.citation_reference_valid)
        self.assertTrue(audit.citation_complete)
        self.assertFalse(audit.source_correct)
        self.assertEqual(audit.quote_verified_claims, 1)
        self.assertEqual(audit.semantic_claim_support_status, "unannotated_not_evaluated")

    def test_answered_without_claims_is_invalid_output(self):
        ev = [EvidenceItem(evidence_id="ev_1", source_image_id="img_a.jpg")]
        resp = parse_structured_qa_output('{"status":"answered","answer_vi":"10%","claims":[]}', ev)
        self.assertEqual(resp.status, "invalid_output")
        self.assertEqual(resp.validation_error, "answered_without_claims")

    def test_numeric_safe_vietnamese_normalization(self):
        self.assertNotEqual(normalize_answer_vi("10,5%"), normalize_answer_vi("105%"))
        self.assertEqual(normalize_answer_vi("10,5%"), normalize_answer_vi("10.5%"))
        self.assertEqual(compute_exact_match("10,5%", "10.5%"), 1.0)
        self.assertEqual(compute_exact_match("10,5%", "105%"), 0.0)

    def test_retrieval_validation_and_chunked_topk(self):
        self.assertEqual(normalize_query_vi("  Người  Đang Đi "), "người đang đi")
        with self.assertRaisesRegex(ValueError, "zero-norm"):
            validate_and_normalize_embeddings(np.array([[0.0, 0.0]], dtype=np.float32))
        with self.assertRaisesRegex(ValueError, "NaN"):
            validate_and_normalize_embeddings(np.array([[1.0, float("nan")]], dtype=np.float32))
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            validate_unique_ids(["a", "b", "a"])

        q = np.array([[1.0, 0.0]], dtype=np.float32)
        d = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float32)
        ids, scores = chunked_exact_topk(q, d, ["d0", "d1"], top_k=2, query_chunk_size=1)
        self.assertEqual(ids[0], ["d1", "d0"])
        self.assertAlmostEqual(scores[0][0], 1.0, places=5)

    def test_resumable_checkpoint_validation(self):
        ckpt = self.root / "ckpt"
        ckpt.mkdir()
        weights = ckpt / "adapter_model.safetensors"
        weights.write_bytes(b"weights")
        sha = hashlib.sha256(b"weights").hexdigest()
        for fn in ("optimizer.pt", "scheduler.pt", "rng.pt"):
            (ckpt / fn).write_bytes(b"state")

        meta = CheckpointMetadata(
            checkpoint_kind="resumable_training",
            base_model_id="Qwen/Qwen3-VL-8B-Instruct",
            base_model_revision="main",
            global_step=10,
            epoch=1,
            dataset_hash="abc",
            config_hash="def",
            adapter_weights_file=weights.name,
            adapter_weights_sha256=sha,
            optimizer_state_file="optimizer.pt",
            scheduler_state_file="scheduler.pt",
            rng_state_file="rng.pt",
        )
        meta.save(ckpt)
        loaded = validate_resumable_checkpoint(ckpt)
        self.assertEqual(loaded.global_step, 10)

        # Deployable-only checkpoint must NOT be accepted for resume
        bad = self.root / "deploy_only"
        bad.mkdir()
        (bad / "checkpoint_metadata.json").write_text(
            json.dumps({**meta.to_dict(), "checkpoint_kind": "deployable_adapter"}), encoding="utf-8"
        )
        with self.assertRaisesRegex(ValueError, "cannot resume"):
            validate_resumable_checkpoint(bad)

    def test_package_core_bundle_is_deterministic(self):
        b1 = build_core_bundle(self.root / "b1")
        b2 = build_core_bundle(self.root / "b2")
        self.assertEqual(b1["bundle_sha256"], b2["bundle_sha256"])
        self.assertGreaterEqual(b1["file_count"], 10)


if __name__ == "__main__":
    unittest.main()
