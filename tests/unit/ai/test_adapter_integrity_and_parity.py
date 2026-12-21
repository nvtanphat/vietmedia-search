"""Regression tests for strict LoRA adapter integrity, compatibility, and G4 entrypoint parity."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

from src.vietmedia.configuration import LoRAAdapterSpec, QAConfig, ReleaseLock, RetrievalConfig
from src.vietmedia.qa import AdapterVerificationError, Qwen3VLAdapter
from src.vietmedia.retrieval import RetrievalAdapterError, SiglipRetrievalEncoder


def _make_fake_adapter(dirpath: Path, base_model_id: str, weights: bytes = b"fake-safetensors-bytes") -> LoRAAdapterSpec:
    dirpath.mkdir(parents=True, exist_ok=True)
    wp = dirpath / "adapter_model.safetensors"
    wp.write_bytes(weights)
    (dirpath / "adapter_config.json").write_text(
        json.dumps({"base_model_name_or_path": base_model_id, "r": 16, "lora_alpha": 32}),
        encoding="utf-8",
    )
    sha = hashlib.sha256(weights).hexdigest()
    return LoRAAdapterSpec(path=str(wp), sha256=sha, base_model_id=base_model_id)


class AdapterIntegrityAndParityTests(unittest.TestCase):
    def test_siglip_encoder_rejects_tampered_checksum_and_mismatch_without_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            spec = _make_fake_adapter(Path(td) / "good", "google/siglip2-so400m-patch14-384")
            cfg = RetrievalConfig(
                model_id="google/siglip2-so400m-patch14-384",
                model_revision="e8e487298228002f3d8a82e0cd5c8ea9c567f57f",
                processor_revision="e8e487298228002f3d8a82e0cd5c8ea9c567f57f",
                adapter=LoRAAdapterSpec(path=spec.path, sha256="0" * 64, base_model_id=spec.base_model_id),
            )
            enc = SiglipRetrievalEncoder(cfg, device="cpu")
            with self.assertRaises(RetrievalAdapterError):
                enc.load()

            bad_cfg_spec = _make_fake_adapter(Path(td) / "bad_base", "other/model-id")
            enc_bad = SiglipRetrievalEncoder(
                RetrievalConfig(
                    model_id="google/siglip2-so400m-patch14-384",
                    model_revision="e8e487298228002f3d8a82e0cd5c8ea9c567f57f",
                    processor_revision="e8e487298228002f3d8a82e0cd5c8ea9c567f57f",
                    adapter=LoRAAdapterSpec(
                        path=bad_cfg_spec.path,
                        sha256=bad_cfg_spec.sha256,
                        base_model_id="google/siglip2-so400m-patch14-384",
                    ),
                ),
                device="cpu",
            )
            with self.assertRaises(RetrievalAdapterError):
                enc_bad.load()

    def test_qwen_adapter_rejects_missing_or_mismatched_adapter_config(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td) / "no_cfg"
            d.mkdir()
            wp = d / "adapter_model.safetensors"
            wp.write_bytes(b"weights")
            sha = hashlib.sha256(b"weights").hexdigest()
            cfg = QAConfig(
                mode="qlora",
                adapter=LoRAAdapterSpec(path=str(wp), sha256=sha, base_model_id="Qwen/Qwen3-VL-8B-Instruct"),
            )
            with self.assertRaises(AdapterVerificationError):
                Qwen3VLAdapter(cfg).load()

            bad = _make_fake_adapter(Path(td) / "wrong_base", "Qwen/Other-Model")
            cfg_bad = QAConfig(
                mode="qlora",
                adapter=LoRAAdapterSpec(path=bad.path, sha256=bad.sha256, base_model_id="Qwen/Qwen3-VL-8B-Instruct"),
            )
            with self.assertRaises(AdapterVerificationError):
                Qwen3VLAdapter(cfg_bad).load()

    def test_release_lock_rejects_corrupt_retrieval_adapter_when_verifying(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ret_spec = _make_fake_adapter(Path(td) / "ret", "google/siglip2-so400m-patch14-384")
            qa_spec = _make_fake_adapter(Path(td) / "qa", "Qwen/Qwen3-VL-8B-Instruct")
            lock = ReleaseLock(
                schema_version=1,
                release_id="test-lock",
                status="locked",
                dataset_revisions={"openviic": "v1", "msvd_vi": "v1", "viinfographicvqa": "v1"},
                split_hashes={},
                retrieval=RetrievalConfig(
                    model_id="google/siglip2-so400m-patch14-384",
                    model_revision="e8e487298228002f3d8a82e0cd5c8ea9c567f57f",
                    processor_revision="e8e487298228002f3d8a82e0cd5c8ea9c567f57f",
                    adapter=LoRAAdapterSpec(path=ret_spec.path, sha256="f" * 64, base_model_id=ret_spec.base_model_id),
                ),
                qa=QAConfig(mode="qlora", adapter=qa_spec),
                metric_version="v2",
                grounding_policy_version="v3",
            )
            with self.assertRaises(ValueError):
                lock.validate(require_locked=True, verify_adapter_files=True)

    def test_canonical_g4_entrypoints_import_cleanly(self) -> None:
        sys.path.insert(0, ".")
        for idx, path in enumerate(
            ("kaggle/kernels/evaluation/frozen_retrieval_eval.py", "kaggle/kernels/evaluation/frozen_qa_eval.py")
        ):
            spec = importlib.util.spec_from_file_location(f"vms_g4_ep_{idx}", path)
            assert spec is not None and spec.loader is not None
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)


if __name__ == "__main__":
    unittest.main()
