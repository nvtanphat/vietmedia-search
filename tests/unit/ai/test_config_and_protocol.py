"""Regression tests for typed configuration parity, versioned evaluation protocol, and runtime contracts."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from apps.api.config import Settings
from offline.evaluation.validation.common import EVAL_PROTOCOL, G4_REF, THRESHOLDS, load_evaluation_protocol
from src.vietmedia.config import (
    OCRPolicyConfig,
    QAPolicyConfig,
    ReleaseLock,
    RetrievalPolicyConfig,
    RuntimePolicy,
    SchedulerPolicyConfig,
    resolve_scheduler_config,
)
from src.vietmedia.serving.client import RemoteAIRuntime
from src.vietmedia.serving.runtime import (
    AIRuntime,
    RuntimeProtocol,
    ServingConfigProtocol,
    ServingSettings,
    resolve_effective_configs,
)


class TestConfigAndProtocol(unittest.TestCase):
    def test_api_settings_share_serving_defaults_without_drift(self) -> None:
        api_cfg = Settings(_env_file=None)
        srv_cfg = ServingSettings()
        for field_name in (
            "release_lock_path",
            "runtime_policy_path",
            "release_base_dir",
            "ai_service_url",
            "ai_service_token",
            "ai_device",
            "ai_inference_timeout_s",
            "ai_gpu_concurrency",
            "ai_queue_max_size",
            "ai_scheduler_policy",
            "ai_anti_starvation_max_retrieval",
            "ai_verify_adapter_files",
            "ai_enable_local_load",
            "ai_preload_models",
        ):
            self.assertEqual(getattr(api_cfg, field_name), getattr(srv_cfg, field_name), msg=f"drift on {field_name}")
        self.assertIsInstance(api_cfg, ServingConfigProtocol)
        self.assertIsInstance(srv_cfg, ServingConfigProtocol)

    def test_evaluation_protocol_loads_and_fails_closed(self) -> None:
        self.assertEqual(EVAL_PROTOCOL.protocol_id, "vms-eval-protocol-v1")
        self.assertEqual(G4_REF["msvd_t2v_r1"], 0.672)
        self.assertEqual(THRESHOLDS["rag_anls_min"], 0.68)
        self.assertEqual(THRESHOLDS["evidence_recall5_min"], 0.90)
        self.assertEqual(THRESHOLDS["multi_anls_min"], 0.60)

        with tempfile.TemporaryDirectory() as td:
            missing = Path(td) / "missing.json"
            with self.assertRaises(FileNotFoundError):
                load_evaluation_protocol(missing)

            bad_schema = Path(td) / "bad_schema.json"
            bad_schema.write_text(json.dumps({"schema_version": 99}), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_evaluation_protocol(bad_schema)

            incomplete = Path(td) / "incomplete.json"
            incomplete.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "protocol_id": "x",
                        "reference_release_id": "y",
                        "reference_baselines": {},
                        "thresholds": {},
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                load_evaluation_protocol(incomplete)

    def test_resolve_effective_configs_falls_back_to_lock_only_when_policy_is_none(self) -> None:
        lock = ReleaseLock.from_file(Path("configs/releases/release_lock.json"))
        ret_cfg, qa_cfg = resolve_effective_configs(lock, None)
        self.assertIs(ret_cfg, lock.retrieval)
        self.assertIs(qa_cfg, lock.qa)

    def test_runtime_classes_declare_protocol_methods(self) -> None:
        required_members = (
            "active_generation",
            "embedding_dim",
            "encode_query_text",
            "answer_qa",
            "evaluate_selective_gate",
        )
        for cls in (AIRuntime, RemoteAIRuntime):
            for name in required_members:
                self.assertTrue(hasattr(cls, name), msg=f"{cls.__name__} missing {name}")
        self.assertTrue(callable(getattr(RuntimeProtocol, "answer_qa", None)))

    def test_scheduler_precedence_and_typed_policy_validation(self) -> None:
        rp = RuntimePolicy(
            schema_version=1,
            policy_id="test-policy",
            base_release_id="r1",
            scheduler=SchedulerPolicyConfig(
                policy="bounded_fifo",
                max_concurrency=2,
                max_queue=16,
                anti_starvation_max_retrieval=6,
                inference_timeout_s=45.0,
            ),
        )
        # Default ServingSettings must NOT override RuntimePolicy.scheduler
        eff = resolve_scheduler_config(ServingSettings(), rp)
        self.assertEqual(eff.policy, "bounded_fifo")
        self.assertEqual(eff.max_concurrency, 2)
        self.assertEqual(eff.max_queue, 16)
        self.assertEqual(eff.inference_timeout_s, 45.0)

        # Explicit settings override RuntimePolicy.scheduler
        eff_override = resolve_scheduler_config(
            ServingSettings(ai_scheduler_policy="edf_dual_lane", ai_gpu_concurrency=4), rp
        )
        self.assertEqual(eff_override.policy, "edf_dual_lane")
        self.assertEqual(eff_override.max_concurrency, 4)
        self.assertEqual(eff_override.max_queue, 16)

        with self.assertRaises(ValueError):
            OCRPolicyConfig(backend="invalid").validate()
        with self.assertRaises(ValueError):
            RetrievalPolicyConfig(mode="invalid").validate()
        with self.assertRaises(ValueError):
            SchedulerPolicyConfig(policy="invalid").validate()
        with self.assertRaises(ValueError):
            QAPolicyConfig(patch_size=14, spatial_merge_size=2, patch_multiple=32).validate()
        with self.assertRaises(ValueError):
            QAPolicyConfig(response_strategy="invalid_strat").validate()

    def test_effective_qa_config_propagates_all_qa_effective_fields(self) -> None:
        lock = ReleaseLock.from_file(Path("configs/releases/release_lock.json"))
        rp = RuntimePolicy.from_file(Path("configs/releases/runtime_policy.json"))
        rp.validate(release_lock=lock)
        custom_rp = RuntimePolicy(
            schema_version=1,
            policy_id="qa-eff-test",
            base_release_id=lock.release_id,
            qa_effective=QAPolicyConfig(
                patch_multiple=32,
                patch_size=16,
                spatial_merge_size=2,
                total_pixel_budget=960_000,
                per_image_min_pixels=150_528,
                per_image_max_pixels=802_816,
                max_new_tokens=128,
                temperature=0.2,
                response_strategy="grounded_json",
            ),
        )
        eff_qa = custom_rp.effective_qa_config(lock)
        self.assertEqual(eff_qa.patch_multiple, 32)
        self.assertEqual(eff_qa.total_pixel_budget, 960_000)
        self.assertEqual(eff_qa.per_image_min_pixels, 150_528)
        self.assertEqual(eff_qa.per_image_max_pixels, 802_816)
        self.assertEqual(eff_qa.max_new_tokens, 128)
        self.assertEqual(eff_qa.temperature, 0.2)
        self.assertEqual(eff_qa.response_strategy, "grounded_json")


if __name__ == "__main__":
    unittest.main()
