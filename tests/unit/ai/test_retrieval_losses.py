"""Unit & gradient-flow tests for multi-positive SigLIP loss, SIGROT UOT solver, and TemporalAttentionPool."""

from __future__ import annotations

import unittest

import torch
import torch.nn.functional as F

from offline.evaluation import extract_unique_captions, split_msvd_by_url_group
from offline.training.retrieval_losses import (
    build_positive_mask,
    multi_positive_sigmoid_loss,
    sigrot_unbalanced_ot_loss,
)
from offline.training.temporal import build_temporal_attention_pool


class RetrievalTrainingTests(unittest.TestCase):
    def test_multi_positive_mask_handles_multiple_captions_and_rectangular_batch(self):
        v_ids = ["img_1", "vid_2"]
        t_ids = ["img_1", "img_1", "vid_2", "img_3"]
        mask = build_positive_mask(v_ids, t_ids, torch.device("cpu"))
        self.assertEqual(tuple(mask.shape), (2, 4))
        expected = torch.tensor([[1.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]])
        self.assertTrue(torch.equal(mask, expected))

    def test_multi_positive_sigmoid_loss_gradients_and_zero_positives(self):
        v = torch.randn(3, 8, requires_grad=True)
        t = torch.randn(5, 8, requires_grad=True)
        scale = torch.tensor(2.3, requires_grad=True)
        bias = torch.tensor(-10.0, requires_grad=True)
        res = multi_positive_sigmoid_loss(
            v,
            t,
            ["m1", "m2", "m3"],
            ["m1", "m1", "m2", "m4", "m5"],
            scale,
            bias,
        )
        self.assertEqual(res["pos_count"], 3)
        self.assertEqual(res["pair_count"], 15)
        self.assertTrue(torch.isfinite(res["loss"]))
        res["loss"].backward()
        self.assertIsNotNone(v.grad)
        self.assertIsNotNone(t.grad)
        self.assertTrue(torch.isfinite(v.grad).all())
        self.assertGreater(float(v.grad.norm()), 0.0)

        # Batch with zero valid positives must still be finite and differentiable.
        res_zero = multi_positive_sigmoid_loss(
            v.detach(), t.detach(), ["a", "b", "c"], ["x", "y", "z", "w", "q"], scale.detach(), bias.detach()
        )
        self.assertEqual(res_zero["pos_count"], 0)
        self.assertTrue(torch.isfinite(res_zero["loss"]))

    def test_sigrot_unbalanced_ot_loss_finite_and_differentiable(self):
        torch.manual_seed(0)
        vs = torch.randn(4, 16, requires_grad=True)
        ts = torch.randn(4, 16, requires_grad=True)
        vt = torch.randn(4, 16)
        tt = torch.randn(4, 16)
        out = sigrot_unbalanced_ot_loss(vs, ts, vt, tt, eps=0.05, reg_m=0.5, max_iter=50)
        self.assertTrue(torch.isfinite(out["loss"]))
        self.assertGreater(out["transport_mass"], 0.0)
        out["loss"].backward()
        self.assertTrue(torch.isfinite(vs.grad).all())
        self.assertTrue(torch.isfinite(ts.grad).all())
        self.assertGreater(float(vs.grad.norm()), 0.0)
        self.assertGreater(float(ts.grad.norm()), 0.0)

        # Rectangular misaligned pairs must raise explicitly instead of silent broadcasting.
        with self.assertRaisesRegex(ValueError, "aligned N x N"):
            sigrot_unbalanced_ot_loss(vs.detach(), ts[:2].detach(), vt, tt[:2])

    def test_temporal_attention_pool_starts_uniform_and_masks_padding(self):
        pool = build_temporal_attention_pool(8)
        frames = torch.randn(2, 4, 8, requires_grad=True)
        # No mask: at zero-init, output must match normalized mean pooling.
        out = pool(frames)
        ref = F.normalize(frames.mean(dim=1), p=2, dim=-1)
        self.assertTrue(torch.allclose(out, ref, atol=1e-6))

        # With mask excluding frames 2 and 3, only frames 0 and 1 contribute.
        mask = torch.tensor([[True, True, False, False], [True, False, False, False]])
        out_m = pool(frames, valid_mask=mask)
        ref_0 = F.normalize(frames[0, :2].mean(dim=0), p=2, dim=-1)
        ref_1 = F.normalize(frames[1, 0], p=2, dim=-1)
        self.assertTrue(torch.allclose(out_m[0], ref_0, atol=1e-6))
        self.assertTrue(torch.allclose(out_m[1], ref_1, atol=1e-6))
        out_m.sum().backward()
        self.assertIsNotNone(pool.score_proj.weight.grad)

    def test_extract_unique_captions_and_url_grouped_split(self):
        caps = extract_unique_captions(["  Người đi\nngười  đi  ", "Mèo ngồi", "Chó chạy"], limit=2)
        self.assertEqual(caps, ["Người đi", "Mèo ngồi"])

        rows = [{"video": f"v{i}", "url": f"u{i // 2}", "captions": ["c"]} for i in range(20)]
        tr, dv, te = split_msvd_by_url_group(rows, seed=42, dev_ratio=0.2, test_ratio=0.2)
        tr_u = {r["url"] for r in tr}
        dv_u = {r["url"] for r in dv}
        te_u = {r["url"] for r in te}
        self.assertEqual(len(tr_u & dv_u), 0)
        self.assertEqual(len(tr_u & te_u), 0)
        self.assertEqual(len(dv_u & te_u), 0)
        self.assertEqual(len(tr) + len(dv) + len(te), 20)
        self.assertEqual(split_msvd_by_url_group(rows, seed=42, dev_ratio=0.2, test_ratio=0.2), (tr, dv, te))


if __name__ == "__main__":
    unittest.main()
