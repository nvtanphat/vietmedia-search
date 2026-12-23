import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from offline.evaluation.qa_metrics import compute_exact_match, normalize_answer_vi
from offline.kaggle.package_core import build_core_bundle
from offline.training import CheckpointMetadata, restore_resumable_checkpoint, validate_resumable_checkpoint
from src.vietmedia.config import LoRAAdapterSpec, QAConfig, ReleaseLock
from src.vietmedia.grounding import EvidenceItem, QAClaim, validate_claims
from src.vietmedia.qa import (
    AdapterVerificationError,
    Qwen3VLAdapter,
    parse_structured_qa_output,
    run_qa_c0,
    run_qa_c1,
    run_qa_s,
)
from src.vietmedia.retrieval import (
    chunked_exact_topk,
    normalize_query_vi,
    validate_and_normalize_embeddings,
    validate_unique_ids,
)


class CoreRefactorTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.addCleanup(self.temp.cleanup)

    def test_release_lock_file_is_locked_and_draft_rejects_frozen(self):
        lock_path = Path("configs/releases/release_lock.json")
        lock = ReleaseLock.from_file(lock_path)
        lock.validate(require_locked=True)
        self.assertEqual(lock.status, "locked")
        self.assertEqual(lock.qa.mode, "qlora")
        self.assertIsNotNone(lock.qa.adapter)

        import dataclasses

        draft_lock = dataclasses.replace(lock, status="draft")
        draft_lock.validate(require_locked=False)
        with self.assertRaisesRegex(ValueError, "status='locked'"):
            draft_lock.validate(require_locked=True)

    def test_lora_adapter_missing_or_bad_checksum_never_falls_back(self):
        bad_spec = LoRAAdapterSpec(
            path=str(self.root / "missing.safetensors"),
            sha256="0" * 64,
            base_model_id="Qwen/Qwen3-VL-8B-Instruct",
        )
        cfg = QAConfig(mode="qlora", adapter=bad_spec)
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
            Qwen3VLAdapter(QAConfig(mode="qlora", adapter=wrong_sha)).load()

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
        state_sha = hashlib.sha256(b"state").hexdigest()
        for fn in ("optimizer.pt", "scheduler.pt", "rng.pt"):
            (ckpt / fn).write_bytes(b"state")

        meta = CheckpointMetadata(
            checkpoint_kind="resumable_training",
            base_model_id="Qwen/Qwen3-VL-8B-Instruct",
            base_model_revision="0c351dd01ed87e9c1b53cbc748cba10e6187ff3b",
            global_step=10,
            epoch=1,
            dataset_hash="abc",
            config_hash="def",
            adapter_weights_file=weights.name,
            adapter_weights_sha256=sha,
            optimizer_state_file="optimizer.pt",
            optimizer_state_sha256=state_sha,
            scheduler_state_file="scheduler.pt",
            scheduler_state_sha256=state_sha,
            rng_state_file="rng.pt",
            rng_state_sha256=state_sha,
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

        # Verify restore_resumable_checkpoint restores optimizer/scheduler/RNG and rejects mismatched hashes.
        class _FakeStateObj:
            def __init__(self):
                self.state = None

            def load_state_dict(self, s):
                self.state = s

        class _FakeCuda:
            @staticmethod
            def is_available():
                return False

            @staticmethod
            def set_rng_state_all(s):
                pass

        class _FakeTorch:
            cuda = _FakeCuda()

            def __init__(self):
                self.rng = None

            def load(self, path, map_location="cpu", weights_only=True):
                name = Path(path).name
                if name == "optimizer.pt":
                    return {"opt_step": 10}
                if name == "scheduler.pt":
                    return {"last_epoch": 10}
                return {"torch_cpu": "cpu-rng-10"}

            def set_rng_state(self, s):
                self.rng = s

        opt, sched, ft = _FakeStateObj(), _FakeStateObj(), _FakeTorch()
        restored = restore_resumable_checkpoint(
            ckpt, opt, sched, ft, expected_dataset_hash="abc", expected_config_hash="def"
        )
        self.assertEqual(restored.global_step, 10)
        self.assertEqual(opt.state, {"opt_step": 10})
        self.assertEqual(sched.state, {"last_epoch": 10})
        self.assertEqual(ft.rng, "cpu-rng-10")
        with self.assertRaisesRegex(ValueError, "dataset_hash mismatch"):
            restore_resumable_checkpoint(ckpt, opt, sched, ft, expected_dataset_hash="WRONG")
        with self.assertRaisesRegex(ValueError, "config_hash mismatch"):
            restore_resumable_checkpoint(ckpt, opt, sched, ft, expected_config_hash="WRONG")

    def test_package_core_bundle_is_deterministic(self):
        b1 = build_core_bundle(self.root / "b1")
        b2 = build_core_bundle(self.root / "b2")
        self.assertEqual(b1["bundle_sha256"], b2["bundle_sha256"])
        self.assertGreaterEqual(b1["file_count"], 10)

    def test_multimodal_rag_pipelines_retrieve_without_gt_ids(self):
        class _FakeReader:
            def __init__(self):
                self.last_evidence = []
                self.last_mode = None

            def answer(self, question_vi, images, evidence, qa_mode="QA-S", annotated_relevant_sources=None):
                self.last_evidence = evidence
                self.last_mode = qa_mode
                return parse_structured_qa_output(
                    '{"status":"answered","answer_vi":"10,5%","claims":[{"text_vi":"10,5%","evidence_ids":["ev_0"]}]}',
                    evidence,
                    qa_mode=qa_mode,
                    annotated_relevant_sources=annotated_relevant_sources,
                )

        reader = _FakeReader()
        q_emb = np.array([1.0, 0.0], dtype=np.float32)
        c_embs = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float32)
        c_ids = ["wrong.jpg", "right.jpg"]
        resp_c0, ret_ids, _ = run_qa_c0(
            reader, "Tỷ lệ?", q_emb, c_embs, c_ids, image_loader=lambda x: f"IMG({x})", top_k=1
        )
        self.assertEqual(ret_ids, ["right.jpg"])
        self.assertEqual(resp_c0.qa_mode, "QA-C0")
        self.assertEqual(reader.last_evidence[0].source_image_id, "right.jpg")

        resp_c1, _, _ = run_qa_c1(
            reader,
            "Tỷ lệ?",
            q_emb,
            c_embs,
            c_ids,
            image_loader=lambda x: f"IMG({x})",
            ocr_by_id={"right.jpg": "Tỷ lệ 10,5%"},
            top_k=1,
        )
        self.assertEqual(resp_c1.qa_mode, "QA-C1")
        self.assertEqual(reader.last_evidence[0].ocr_text, "Tỷ lệ 10,5%")

        resp_s = run_qa_s(reader, "Tỷ lệ?", ["IMG"], ["supplied.jpg"])
        self.assertEqual(resp_s.qa_mode, "QA-S")

    def test_migrated_kernels_import_shared_core_and_have_no_legacy_duplicates(self):
        migrated = [
            "offline/kaggle/kernels/smoke/retrieval.py",
            "offline/kaggle/kernels/smoke/qa.py",
            "offline/kaggle/kernels/baselines/image_retrieval.py",
            "offline/kaggle/kernels/baselines/video_retrieval.py",
            "offline/kaggle/kernels/ablation/retrieval_dev.py",
            "offline/kaggle/kernels/ablation/qa_dev.py",
            "offline/kaggle/kernels/ablation/video_pooling.py",
            "offline/kaggle/kernels/training/qwen_qlora.py",
            "offline/kaggle/kernels/training/msvd_siglip2.py",
            "offline/kaggle/kernels/evaluation/retrieval.py",
            "offline/kaggle/kernels/evaluation/qa.py",
        ]
        forbidden = (
            "def _to_tensor(",
            "def _lev(",
            "def _evaluate(",
            "def _sample_frames(",
            "def _build_sft_batch(",
            "def _eval_subset(",
            "def _sha256_file(",
        )
        for rel in migrated:
            text = Path(rel).read_text(encoding="utf-8")
            self.assertIn("from src.vietmedia.", text, f"{rel} does not import shared AI core")
            for pat in forbidden:
                self.assertNotIn(pat, text, f"{rel} still contains duplicate helper {pat}")

    def test_production_backend_never_imports_eval_or_training(self) -> None:
        forbidden_prod = (
            "offline.",
            "from offline",
            "import offline",
            "backend.",
            "from backend",
            "import backend",
            "scripts.",
            "from scripts",
            "import scripts",
            "kaggle.",
            "from kaggle",
            "import kaggle",
        )
        for base in ("apps/api", "apps/worker", "src/vietmedia"):
            for py in sorted(Path(base).rglob("*.py")):
                text = py.read_text(encoding="utf-8")
                for bad in forbidden_prod:
                    self.assertNotIn(bad, text, f"Production module {py} must not import {bad}")
        for py in sorted(Path("src/vietmedia").rglob("*.py")):
            text = py.read_text(encoding="utf-8")
            for bad in ("apps.", "from apps", "import apps"):
                self.assertNotIn(bad, text, f"Core runtime module {py} must not depend upward on {bad}")
        for py in sorted(Path("offline/kaggle/kernels").rglob("*.py")):
            self.assertNotIn("def _sha256_file(", py.read_text(encoding="utf-8"), f"Duplicate _sha256_file in {py}")


if __name__ == "__main__":
    unittest.main()
