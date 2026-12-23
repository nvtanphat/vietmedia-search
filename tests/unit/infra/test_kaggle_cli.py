import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from offline.kaggle import cli, cli_ops


class ControllerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.addCleanup(self.temp.cleanup)

    def run_dir(self, device="cpu"):
        return cli.prepare("infra-smoke", "test-owner", device, self.root)

    def smoke_output(self, run):
        _, spec = cli.validate_run(run)
        output = self.root / "output"
        env = dict(
            os.environ,
            VMS_RUN_ID=spec["run_id"],
            VMS_DEVICE="cpu",
            VMS_SOURCE_SHA256=spec["source_sha256"],
            VMS_OUTPUT_DIR=str(output),
        )
        subprocess.run(
            [sys.executable, str(cli.ROOT / "offline/kaggle/kernels/smoke/infra.py")],
            env=env,
            check=True,
            capture_output=True,
        )
        return output, spec

    def test_private_metadata_unique_runs(self):
        a, b = self.run_dir(), self.run_dir()
        self.assertNotEqual(a, b)
        metadata = cli.load(a / "kernel-metadata.json")
        self.assertTrue(metadata["is_private"])
        self.assertFalse(metadata["enable_gpu"])
        self.assertFalse(metadata["enable_internet"])
        self.assertEqual(metadata["dataset_sources"], [])
        compile((a / "entrypoint.py").read_text(), "entrypoint.py", "exec")
        cli.validate_run(a)

    def test_planned_stage_rejected(self):
        orig_load = cli.load

        def _fake_load(path):
            data = orig_load(path)
            if path == cli.CATALOG:
                data = {
                    "schema_version": 2,
                    "stages": {
                        **data["stages"],
                        "image-baseline": {**data["stages"]["image-baseline"], "state": "planned"},
                    },
                }
            return data

        with patch.object(cli, "load", side_effect=_fake_load), self.assertRaisesRegex(ValueError, "PLANNED"):
            cli.prepare("image-baseline", "test-owner", "t4", self.root)

    def test_smoke_no_internet(self):
        with self.assertRaises(ValueError):
            cli.prepare("infra-smoke", "test-owner", "cpu", self.root, internet=True)

    def test_dry_run_t4(self):
        run = self.run_dir("t4")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            cli.submit(run, 600, dry=True)
        command = json.loads(buf.getvalue())
        self.assertIn("NvidiaTeslaT4", command)
        self.assertFalse((run / "submission.json").exists())

    def test_duplicate_submission_blocked(self):
        run = self.run_dir()
        with patch.object(cli_ops.shutil, "which", return_value="kaggle"), patch.object(cli_ops, "command") as command:
            cli.submit(run, 600)
            with self.assertRaisesRegex(ValueError, "already attempted"):
                cli.submit(run, 600)
            command.assert_called_once()

    def test_tamper_detected(self):
        run = self.run_dir()
        (run / "entrypoint.py").write_text("# changed")
        with self.assertRaisesRegex(ValueError, "modified"):
            cli.validate_run(run)

    def test_local_smoke_and_digest(self):
        run = self.run_dir()
        out, spec = self.smoke_output(run)
        self.assertEqual(cli.validate_output(out, spec)["kind"], "infrastructure_smoke")
        (out / "smoke_report.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "corrupted"):
            cli.validate_output(out, spec)

    def test_wrong_run_or_version(self):
        run = self.run_dir()
        out, spec = self.smoke_output(run)
        with self.assertRaisesRegex(ValueError, "Wrong run"):
            cli.validate_output(out, dict(spec, run_id="another-run"))
        with self.assertRaises(ValueError):
            cli.ref(run, 0)

    def test_collect_offline_with_mock_cli(self):
        run = self.run_dir()
        out, spec = self.smoke_output(run)

        def fake_command(argv, dry=False):
            self.assertEqual(argv[:3], ["kernels", "output", spec["kernel"] + "/1"])
            for file in out.iterdir():
                (Path(argv[-1]) / file.name).write_bytes(file.read_bytes())

        dest = self.root / "verified"
        with patch.object(cli_ops, "command", side_effect=fake_command):
            cli.collect(run, 1, dest)
        cli.validate_output(dest, spec)
        with self.assertRaisesRegex(ValueError, "no overwrite"):
            cli.collect(run, 1, dest)

    def test_resume_mounts_previous_kernel_and_sets_checkpoint_env(self):
        prev = cli.prepare(
            "qa-qlora",
            "demo_user",
            "t4",
            self.root / "runs",
            internet=True,
            dataset_sources=["demo_user/vms-qlora-corpus-v2"],
            extra_env={"VMS_QLORA_MODE": "extended"},
        )
        prev_spec = cli.load(prev / "run.json")
        resumed = cli.resume(
            prev,
            checkpoint="checkpoint_step_800",
            mode="extended",
            max_samples=3200,
        )
        resumed_meta = cli.load(resumed / "kernel-metadata.json")
        resumed_spec = cli.load(resumed / "run.json")
        self.assertIn(prev_spec["kernel"], resumed_meta["kernel_sources"])
        self.assertEqual(resumed_meta["dataset_sources"], ["demo_user/vms-qlora-corpus-v2"])
        self.assertTrue(resumed_meta["enable_internet"])
        self.assertEqual(resumed_spec["resumed_from_run_id"], prev_spec["run_id"])
        self.assertEqual(resumed_spec["resumed_checkpoint"], "checkpoint_step_800")
        entry = (resumed / "entrypoint.py").read_text(encoding="utf-8")
        prev_owner, prev_slug = prev_spec["kernel"].split("/", 1)
        self.assertIn(f"/kaggle/input/notebooks/{prev_owner}/{prev_slug}/vms-output/checkpoint_step_800", entry)
        self.assertIn("os.environ['VMS_MAX_TRAIN_SAMPLES'] = '3200'", entry)

    def test_resume_rejects_path_traversal_checkpoint(self):
        prev = self.run_dir()
        with self.assertRaisesRegex(ValueError, "Invalid checkpoint"):
            cli.resume(prev, checkpoint="../evil")

    def test_resume_migrates_legacy_pre_refactor_stage_and_entrypoint(self):
        legacy_run = self.root / "legacy_run"
        legacy_run.mkdir(parents=True)
        entry_bytes = b"# legacy wrapper\n"
        meta = {
            "id": "demo_user/vms-nb05-qa-qlora-1111222233334444",
            "title": "VMS NB05-QA-QLORA",
            "code_file": "entrypoint.py",
            "language": "python",
            "kernel_type": "script",
            "is_private": True,
            "enable_gpu": True,
            "enable_internet": True,
            "dataset_sources": ["demo_user/vms-qlora-corpus-v2"],
            "kernel_sources": [],
        }
        (legacy_run / "entrypoint.py").write_bytes(entry_bytes)
        cli.dump(legacy_run / "kernel-metadata.json", meta)
        run_spec = {
            "schema_version": 1,
            "run_id": "1111222233334444",
            "stage": "nb05-qa-qlora",
            "kernel": meta["id"],
            "device": "t4",
            "entrypoint_path": "kaggle/kernels/nb05_qa_qlora/train_qlora.py",
            "extra_env": {"VMS_TRAIN_MODE": "warm_start", "VMS_LR": "3e-5"},
            "source_sha256": cli.sha(entry_bytes),
            "entrypoint_sha256": cli.sha(entry_bytes),
            "metadata_sha256": cli.sha((legacy_run / "kernel-metadata.json").read_bytes()),
        }
        cli.dump(legacy_run / "run.json", run_spec)

        resumed = cli.resume(legacy_run, checkpoint="checkpoint_step_6080")
        resumed_spec = cli.load(resumed / "run.json")
        self.assertEqual(resumed_spec["stage"], "qa-qlora")
        self.assertEqual(resumed_spec["entrypoint_path"], "offline/kaggle/kernels/training/qwen_qlora.py")
        self.assertEqual(resumed_spec["resumed_from_legacy_stage"], "nb05-qa-qlora")
        self.assertEqual(resumed_spec["resumed_from_legacy_entrypoint"], "kaggle/kernels/nb05_qa_qlora/train_qlora.py")
        self.assertEqual(resumed_spec["extra_env"]["VMS_TRAIN_MODE"], "exact_resume")
        self.assertEqual(resumed_spec["extra_env"]["VMS_LR"], "3e-5")

        with self.assertRaisesRegex(ValueError, "Unknown stage"):
            cli.resolve_stage_and_entrypoint("nonexistent-stage", None)

        st_ret, ep_ret = cli.resolve_stage_and_entrypoint(
            "nb05-retrieval-ft", "kaggle/kernels/nb05_retrieval_ft/msvd_full_train_hf.py"
        )
        self.assertEqual(st_ret, "retrieval-ft")
        self.assertEqual(ep_ret, "offline/kaggle/kernels/training/msvd_siglip2.py")
        _, ep_smoke = cli.resolve_stage_and_entrypoint("retrieval-pilot", "kaggle/kernels/training/siglip2.py")
        self.assertEqual(ep_smoke, "offline/kaggle/kernels/smoke/retrieval_ft.py")
        for old_ret in (
            "kaggle/kernels/evaluation/retrieval_frozen.py",
            "kaggle/kernels/evaluation/openviic_transfer.py",
            "kaggle/kernels/nb06/frozen_retrieval_eval.py",
            "kaggle/kernels/evaluation/retrieval.py",
        ):
            _, ep = cli.resolve_stage_and_entrypoint("frozen-retrieval-eval", old_ret)
            self.assertEqual(ep, "offline/kaggle/kernels/evaluation/retrieval.py")
        for old_qa in (
            "kaggle/kernels/evaluation/qa_frozen.py",
            "kaggle/kernels/evaluation/qwen_eval.py",
            "kaggle/kernels/nb06_qa/frozen_qa_eval.py",
            "kaggle/kernels/evaluation/qa.py",
        ):
            _, ep = cli.resolve_stage_and_entrypoint("frozen-qa-eval", old_qa)
            self.assertEqual(ep, "offline/kaggle/kernels/evaluation/qa.py")


if __name__ == "__main__":
    unittest.main()
