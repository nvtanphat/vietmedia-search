"""Regression tests for final training infrastructure hardening (atomic checkpoints, checksums, resume, time budget, metrics)."""
from __future__ import annotations

import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock

from scripts import kaggle_cli as cli
from src.vietmedia.eval.qa_metrics import compute_anls, compute_exact_match, compute_paper_anls
from src.vietmedia.training import (
    CheckpointMetadata,
    SessionTimeBudget,
    atomic_write_text,
    restore_resumable_checkpoint,
    validate_resumable_checkpoint,
)


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class TrainingInfraTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)

    def _make_ckpt(self, ckpt_dir: Path) -> CheckpointMetadata:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        files = {
            "adapter_model.safetensors": b"adapter-weights",
            "optimizer.pt": b"opt-state",
            "scheduler.pt": b"sched-state",
            "rng.pt": b"rng-state",
        }
        shas = {}
        for name, content in files.items():
            (ckpt_dir / name).write_bytes(content)
            shas[name] = _sha(content)
        meta = CheckpointMetadata(
            checkpoint_kind="resumable_training",
            base_model_id="Qwen/Qwen3-VL-8B-Instruct",
            base_model_revision="0c351dd01ed87e9c1b53cbc748cba10e6187ff3b",
            global_step=100,
            epoch=1,
            dataset_hash="ds-abc",
            config_hash="cfg-xyz",
            adapter_weights_file="adapter_model.safetensors",
            adapter_weights_sha256=shas["adapter_model.safetensors"],
            optimizer_state_file="optimizer.pt",
            optimizer_state_sha256=shas["optimizer.pt"],
            scheduler_state_file="scheduler.pt",
            scheduler_state_sha256=shas["scheduler.pt"],
            rng_state_file="rng.pt",
            rng_state_sha256=shas["rng.pt"],
            data_cursor=1600,
            exposure_count=3200,
            best_val_metric=0.7084,
        )
        meta.save(ckpt_dir)
        return meta

    def test_atomic_write_leaves_no_tmp_files(self):
        target = self.root / "out.json"
        atomic_write_text(target, '{"ok": true}\n')
        self.assertEqual(target.read_text(encoding="utf-8"), '{"ok": true}\n')
        self.assertEqual(list(self.root.glob("*.tmp")), [])

    def test_validate_resumable_checkpoint_detects_state_corruption(self):
        ckpt = self.root / "ckpt_100"
        self._make_ckpt(ckpt)
        meta = validate_resumable_checkpoint(ckpt)
        self.assertEqual(meta.exposure_count, 3200)
        self.assertEqual(meta.best_val_metric, 0.7084)

        for fname in ("optimizer.pt", "scheduler.pt", "rng.pt"):
            orig = (ckpt / fname).read_bytes()
            (ckpt / fname).write_bytes(b"corrupted!")
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                validate_resumable_checkpoint(ckpt)
            (ckpt / fname).write_bytes(orig)

    def test_restore_rejects_mismatched_base_model_revision(self):
        ckpt = self.root / "ckpt_rev"
        self._make_ckpt(ckpt)
        fake_torch = MagicMock()
        with self.assertRaisesRegex(ValueError, "base_model_revision mismatch"):
            restore_resumable_checkpoint(
                ckpt,
                MagicMock(),
                MagicMock(),
                fake_torch,
                expected_base_model_revision="deadbeef",
            )

    def test_session_time_budget_graceful_stop(self):
        budget = SessionTimeBudget(max_seconds=1000.0, safety_margin_seconds=200.0, start_time=10.0)
        self.assertFalse(budget.should_stop(now=500.0))
        self.assertTrue(budget.should_stop(now=810.0))
        self.assertAlmostEqual(budget.remaining_seconds(now=600.0), 410.0)
        with self.assertRaises(ValueError):
            SessionTimeBudget(max_seconds=100.0, safety_margin_seconds=100.0)

    def test_kaggle_cli_resume_inherits_entrypoint_and_env(self):
        custom_ep = Path("kaggle/kernels/nb05_qa_qlora/train_qlora.py")
        prev = cli.prepare(
            "nb05-qa-qlora",
            "demo_owner",
            "t4",
            self.root / "runs",
            entrypoint=custom_ep,
            internet=True,
            dataset_sources=["demo_owner/vms-qlora-corpus-v2"],
            extra_env={"VMS_TRAIN_MODE": "warm_start", "VMS_LR": "5e-5", "VMS_GRAD_ACCUM": "16"},
        )
        resumed = cli.resume(prev, checkpoint="checkpoint_step_1600", extra_env={"VMS_LR": "2e-5"})
        spec = cli.load(resumed / "run.json")
        self.assertEqual(spec["entrypoint_path"], "kaggle/kernels/nb05_qa_qlora/train_qlora.py")
        # Must ALWAYS switch warm_start -> exact_resume automatically.
        self.assertEqual(spec["extra_env"]["VMS_TRAIN_MODE"], "exact_resume")
        self.assertEqual(spec["extra_env"]["VMS_LR"], "2e-5")
        self.assertEqual(spec["extra_env"]["VMS_GRAD_ACCUM"], "16")
        self.assertIn("VMS_RESUME_CKPT", spec["extra_env"])

    def test_validate_output_accepts_manifest_v2_and_dataset_hash_rejects_empty_sha_map(self):
        import json
        from src.vietmedia.training import compute_dataset_hash

        out = self.root / "run_out"
        out.mkdir()
        report = out / "train_report.json"
        report.write_text('{"status": "RESUMABLE_STOP"}\n', encoding="utf-8")
        spec = {"run_id": "abc123", "source_sha256": "dead", "stage": "nb05-qa-qlora"}
        (out / "SUCCESS").write_text("abc123\n", encoding="utf-8")
        (out / "manifest.json").write_text(
            json.dumps(
                {
                    "schema_version": 2,
                    "run_id": "abc123",
                    "source_sha256": "dead",
                    "stage": "nb05-qa-qlora",
                    "files": {"train_report.json": _sha(report.read_bytes())},
                }
            ),
            encoding="utf-8",
        )
        self.assertEqual(cli.validate_output(out, spec)["schema_version"], 2)

        bad_manifest = self.root / "bad_manifest.json"
        bad_manifest.write_text('{"schema_version": 3}\n', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "non-empty 'sha256'"):
            compute_dataset_hash(bad_manifest)

    def test_paper_anls_vs_vietmedia_anls_distinction(self):
        # Vietnamese decimal separator: VietMedia normalizes ',' to '.', paper keeps raw punctuation.
        self.assertEqual(compute_anls("10,5%", "10.5%"), 1.0)
        self.assertLess(compute_paper_anls("10,5%", "10.5%"), 1.0)
        self.assertEqual(compute_exact_match("10,5%", "105%"), 0.0)
        self.assertEqual(compute_exact_match("10,5%", "10.5%"), 1.0)
        self.assertEqual(compute_paper_anls("", "42"), 0.0)
        self.assertEqual(compute_paper_anls("", ""), 1.0)
        self.assertLess(compute_paper_anls("Hà Nội.", "hà nội"), 1.0)
        self.assertEqual(compute_anls("Hà Nội.", "hà nội"), 1.0)


if __name__ == "__main__":
    unittest.main()
