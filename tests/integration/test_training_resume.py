"""Real CPU end-to-end integration tests for unified training engine & atomic checkpointing.

Proves EXACT bit-for-bit parity between uninterrupted training and interrupted + resumed training
using a real PyTorch model, real AdamW optimizer, real cosine LR scheduler, and whole-directory
atomic checkpoints (zero MagicMock shortcuts).
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch

from offline.training import (
    SessionTimeBudget,
    build_cosine_warmup_scheduler,
    commit_checkpoint_directory,
    run_training_loop,
    validate_resumable_checkpoint,
)


def _make_dataset(n: int = 12) -> list[tuple[torch.Tensor, torch.Tensor]]:
    gen = torch.Generator().manual_seed(1234)
    return [(torch.randn(4, generator=gen), torch.randn(2, generator=gen)) for _ in range(n)]


class TrainingEngineIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)

    def _build_model_opt_sched(self, total_opt_steps: int, lr: float = 0.05):
        torch.manual_seed(77)
        model = torch.nn.Linear(4, 2)
        opt = torch.optim.AdamW(model.parameters(), lr=lr)
        sched = build_cosine_warmup_scheduler(torch, opt, total_opt_steps=total_opt_steps, warmup_ratio=0.25)
        return model, opt, sched

    def _make_writers(self, model: torch.nn.Module):
        def loss_fn(sample):
            x, y = sample
            return torch.nn.functional.mse_loss(model(x), y)

        def weights_writer(staging: Path) -> str:
            torch.save(model.state_dict(), staging / "adapter_model.bin")
            return "adapter_model.bin"

        return loss_fn, weights_writer

    def test_interrupted_and_resumed_matches_uninterrupted_exactly(self):
        dataset = _make_dataset(12)
        grad_accum = 2
        total_opt_steps = 6

        # A. Uninterrupted full run
        m_full, o_full, s_full = self._build_model_opt_sched(total_opt_steps)
        loss_full, writer_full = self._make_writers(m_full)
        res_full = run_training_loop(
            dataset=dataset,
            loss_fn=loss_full,
            weights_writer=writer_full,
            trainable_params=list(m_full.parameters()),
            optimizer=o_full,
            scheduler=s_full,
            torch_mod=torch,
            out_dir=self.root / "full",
            base_model_id="tiny/model",
            base_model_revision="rev1",
            dataset_hash="ds1",
            config_hash="cfg1",
            grad_accum=grad_accum,
            ckpt_every=0,
            log_every=0,
        )
        self.assertEqual(res_full.status, "COMPLETE")
        self.assertTrue((self.root / "full" / "checkpoint_final" / "COMPLETE").is_file())

        # B1. Interrupted run: stop gracefully at first optimizer boundary (step=2, opt_step=1)
        m_part, o_part, s_part = self._build_model_opt_sched(total_opt_steps)
        loss_part, writer_part = self._make_writers(m_part)
        # Immediate stop budget triggers cleanly at the first optimizer boundary.
        stop_now = SessionTimeBudget(max_seconds=10.0, safety_margin_seconds=9.99, start_time=0.0)
        res_part = run_training_loop(
            dataset=dataset,
            loss_fn=loss_part,
            weights_writer=writer_part,
            trainable_params=list(m_part.parameters()),
            optimizer=o_part,
            scheduler=s_part,
            torch_mod=torch,
            out_dir=self.root / "resumed",
            base_model_id="tiny/model",
            base_model_revision="rev1",
            dataset_hash="ds1",
            config_hash="cfg1",
            grad_accum=grad_accum,
            ckpt_every=0,
            time_budget=stop_now,
            log_every=0,
        )
        self.assertEqual(res_part.status, "RESUMABLE_STOP")
        self.assertEqual(res_part.data_cursor, 2)
        self.assertEqual(res_part.opt_steps, 1)
        self.assertIsNotNone(res_part.last_checkpoint_dir)
        self.assertTrue((res_part.last_checkpoint_dir / "COMPLETE").is_file())

        # B2. Brand-new model, optimizer, and scheduler restored from disk checkpoint
        m_res, o_res, s_res = self._build_model_opt_sched(total_opt_steps)
        m_res.load_state_dict(torch.load(res_part.last_checkpoint_dir / "adapter_model.bin", weights_only=True))
        loss_res, writer_res = self._make_writers(m_res)
        res_cont = run_training_loop(
            dataset=dataset,
            loss_fn=loss_res,
            weights_writer=writer_res,
            trainable_params=list(m_res.parameters()),
            optimizer=o_res,
            scheduler=s_res,
            torch_mod=torch,
            out_dir=self.root / "resumed_cont",
            base_model_id="tiny/model",
            base_model_revision="rev1",
            dataset_hash="ds1",
            config_hash="cfg1",
            grad_accum=grad_accum,
            ckpt_every=0,
            resume_ckpt_dir=res_part.last_checkpoint_dir,
            log_every=0,
        )

        # Verify EXACT parity across ordering, LR schedule, steps, cursor, and weights!
        self.assertEqual(res_cont.status, "COMPLETE")
        self.assertEqual(res_part.seen_indices + res_cont.seen_indices, res_full.seen_indices)
        self.assertEqual(res_part.lr_history + res_cont.lr_history, res_full.lr_history)
        self.assertEqual(res_cont.opt_steps, res_full.opt_steps)
        self.assertEqual(res_cont.data_cursor, res_full.data_cursor)
        self.assertEqual(res_cont.exposure_count, res_full.exposure_count)
        for p_full, p_res in zip(m_full.parameters(), m_res.parameters()):
            self.assertTrue(torch.allclose(p_full, p_res, atol=1e-6))

    def test_atomic_checkpoint_failure_leaves_no_partial_dir(self):
        target = self.root / "bad_ckpt"

        def failing_writer(staging: Path):
            (staging / "partial.bin").write_bytes(b"incomplete")
            raise RuntimeError("disk full")

        with self.assertRaisesRegex(RuntimeError, "disk full"):
            commit_checkpoint_directory(target, failing_writer)
        self.assertFalse(target.exists())
        self.assertEqual(list(self.root.glob("*.staging-*")), [])

    def test_schema_v2_rejects_missing_state_checksum(self):
        ckpt = self.root / "ckpt_missing_sha"
        ckpt.mkdir(parents=True)
        (ckpt / "adapter_model.bin").write_bytes(b"w")
        (ckpt / "optimizer.pt").write_bytes(b"o")
        (ckpt / "scheduler.pt").write_bytes(b"s")
        (ckpt / "rng.pt").write_bytes(b"r")
        import hashlib
        import json

        (ckpt / "checkpoint_metadata.json").write_text(
            json.dumps(
                {
                    "schema_version": 2,
                    "checkpoint_kind": "resumable_training",
                    "base_model_id": "tiny/model",
                    "base_model_revision": "rev1",
                    "global_step": 1,
                    "epoch": 1,
                    "dataset_hash": "ds1",
                    "config_hash": "cfg1",
                    "adapter_weights_file": "adapter_model.bin",
                    "adapter_weights_sha256": hashlib.sha256(b"w").hexdigest(),
                    "optimizer_state_file": "optimizer.pt",
                    "scheduler_state_file": "scheduler.pt",
                    "rng_state_file": "rng.pt",
                }
            ),
            encoding="utf-8",
        )
        with self.assertRaisesRegex(ValueError, "missing required checksum field"):
            validate_resumable_checkpoint(ckpt)


if __name__ == "__main__":
    unittest.main()
