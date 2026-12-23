"""Unit tests for portable release bundle build and verification."""

from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from offline.release.build_bundle import build_bundle, verify_bundle
from src.vietmedia.config import LoRAAdapterSpec, QAConfig, ReleaseLock, RetrievalConfig


def _write_adapter(dirpath: Path, base_model_id: str, data: bytes) -> str:
    dirpath.mkdir(parents=True, exist_ok=True)
    (dirpath / "adapter_model.safetensors").write_bytes(data)
    (dirpath / "adapter_config.json").write_text(
        json.dumps({"base_model_name_or_path": base_model_id}),
        encoding="utf-8",
    )
    return hashlib.sha256(data).hexdigest()


class ReleaseBundleTests(unittest.TestCase):
    def test_build_and_verify_portable_bundle_and_detect_tampering(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td) / "repo"
            ret_sha = _write_adapter(repo / "r_ad", "google/siglip2-so400m-patch14-384", b"ret-weights")
            qa_sha = _write_adapter(repo / "q_ad", "Qwen/Qwen3-VL-8B-Instruct", b"qa-weights")
            (repo / "configs").mkdir(parents=True, exist_ok=True)
            (repo / "configs" / "models.json").write_text("{}", encoding="utf-8")
            (repo / "configs" / "stages.json").write_text("{}", encoding="utf-8")
            lock = ReleaseLock(
                schema_version=1,
                release_id="test-portable-v1",
                status="locked",
                dataset_revisions={"openviic": "v1", "msvd_vi": "v1", "viinfographicvqa": "v1"},
                split_hashes={},
                retrieval=RetrievalConfig(
                    model_id="google/siglip2-so400m-patch14-384",
                    model_revision="e8e487298228002f3d8a82e0cd5c8ea9c567f57f",
                    processor_revision="e8e487298228002f3d8a82e0cd5c8ea9c567f57f",
                    adapter=LoRAAdapterSpec(
                        "r_ad/adapter_model.safetensors", ret_sha, "google/siglip2-so400m-patch14-384"
                    ),
                ),
                qa=QAConfig(
                    mode="qlora",
                    adapter=LoRAAdapterSpec("q_ad/adapter_model.safetensors", qa_sha, "Qwen/Qwen3-VL-8B-Instruct"),
                ),
                metric_version="v2",
                grounding_policy_version="v3",
            )
            lock_path = repo / "release_lock.json"
            lock_path.write_text(json.dumps(lock.to_dict(), indent=2), encoding="utf-8")

            out_dir = Path(td) / "bundle"
            build_bundle(lock_path, repo, out_dir, include_rollback=False)
            verify_bundle(out_dir)

            # Tampering any file must cause verify_bundle to fail loudly.
            (out_dir / "adapters" / "retrieval" / "adapter_model.safetensors").write_bytes(b"corrupted")
            with self.assertRaises(ValueError):
                verify_bundle(out_dir)


if __name__ == "__main__":
    unittest.main()
