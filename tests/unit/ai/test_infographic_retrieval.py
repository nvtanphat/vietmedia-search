"""Unit tests for infographic retrieval multi-positive grouping, hard-negative masking, and balanced loss."""

from __future__ import annotations

import random
import tempfile
import unittest
from pathlib import Path

import numpy as np

from offline.evaluation.infographic_eval import select_winner_on_dev
from offline.training.infographic_checkpoint import interpolate_lora_state_dict
from offline.training.infographic_data import (
    build_image_sha_canonical_map,
    build_infographic_anchors,
)
from offline.training.infographic_mining import (
    assemble_batch_candidates as assemble_infographic_batch_candidates,
)
from offline.training.infographic_mining import (
    assert_zero_fn_leaks,
    mine_lexical_hard_negatives,
    mine_semantic_hard_negatives,
)
from offline.training.retrieval_losses import multi_positive_sigmoid_loss
from src.vietmedia.qa import build_ocr_bm25_index


class InfographicRetrievalTests(unittest.TestCase):
    def test_sha_dedup_and_anchor_grouping_and_leakage_guard(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "images").mkdir()
            (root / "images/a.jpg").write_bytes(b"same-bytes")
            (root / "images/b.jpg").write_bytes(b"same-bytes")
            (root / "images/c.jpg").write_bytes(b"diff-bytes")
            rel_to_canon, _shas, dups = build_image_sha_canonical_map(
                ["images/a.jpg", "images/b.jpg", "images/c.jpg"], root
            )
            self.assertEqual(dups, [["images/a.jpg", "images/b.jpg"]])
            self.assertEqual(rel_to_canon["images/b.jpg"], "images/a.jpg")

            recs = [
                {"question": "Giá năm 2024 là bao nhiêu?", "image_paths": ["images/b.jpg"], "kind": "single"},
                {"question": "giá năm 2024 là bao nhiêu?", "image_paths": ["images/c.jpg"], "kind": "single"},
                {"question": "Tiêu đề là gì?", "image_paths": [f"images/{i}.jpg" for i in range(6)], "kind": "multi"},
            ]
            anchors, audit = build_infographic_anchors(recs, rel_to_canonical=rel_to_canon, max_positives_per_anchor=4)
            self.assertEqual(len(anchors), 1)
            self.assertEqual(anchors[0].positive_image_ids, ("images/a.jpg", "images/c.jpg"))
            self.assertEqual(audit["skipped_generic_count"], 1)

            # Leakage guard must fail closed when touching excluded val/dev/test images.
            with self.assertRaises(ValueError):
                build_infographic_anchors(recs[:1], excluded_image_ids={"images/b.jpg"})

    def test_semantic_and_lexical_mining_mask_all_positives(self) -> None:
        recs = [{"question": "doanh thu quý 1 tăng 15%", "image_paths": ["p1", "p2"], "kind": "multi"}]
        anchors, _ = build_infographic_anchors(recs)
        gal = ["p1", "p2", "n1", "n2", "n3", "n4", "n5"]
        q_emb = np.array([[1.0, 0.0, 0.0]], dtype=np.float32)
        g_emb = np.array(
            [
                [0.99, 0.01, 0.0],
                [0.98, 0.02, 0.0],
                [0.95, 0.05, 0.0],
                [0.90, 0.10, 0.0],
                [0.85, 0.15, 0.0],
                [0.80, 0.20, 0.0],
                [0.10, 0.90, 0.0],
            ],
            dtype=np.float32,
        )
        sem = mine_semantic_hard_negatives(q_emb, g_emb, gal, anchors, band_start=2, band_end=4, max_per_anchor=3)
        self.assertEqual(sem[anchors[0].anchor_id], ["n2", "n3", "n4"])

        bm25 = build_ocr_bm25_index(
            {
                "p1": "doanh thu quý 1 tăng 15%",
                "p2": "doanh thu quý 1",
                "n1": "doanh thu quý 1 giảm",
                "n2": "doanh thu quý 2",
                "n3": "quý 1 xuất khẩu",
            }
        )
        lex = mine_lexical_hard_negatives(bm25, anchors, band_start=1, band_end=3, max_per_anchor=3)
        chosen = set(lex[anchors[0].anchor_id])
        self.assertFalse(chosen & {"p1", "p2"})
        self.assertGreaterEqual(len(chosen), 2)

        cands, pos_mask, ign_mask = assemble_infographic_batch_candidates(
            anchors,
            gal,
            random.Random(42),
            semantic_neg_map=sem,
            lexical_neg_map=lex,
            num_sem_per_anchor=2,
            num_lex_per_anchor=1,
            num_random_negs=2,
            max_candidates=6,
        )
        self.assertIn("p1", cands)
        self.assertIn("p2", cands)
        self.assertEqual(int(pos_mask.sum()), 2)
        self.assertEqual(int(ign_mask.sum()), 0)

    def test_balanced_multi_positive_loss_and_ignore_mask(self) -> None:
        try:
            import torch
        except ImportError:
            self.skipTest("torch unavailable")
        v = torch.tensor([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0], [-1.0, 0.0]], requires_grad=True)
        t = torch.tensor([[1.0, 0.0], [0.0, 1.0]], requires_grad=True)
        ls = torch.tensor(1.0)
        lb = torch.tensor(-1.0)
        pos_mask = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 0.0]])
        ign_mask = torch.tensor([[0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [1.0, 0.0]])
        res = multi_positive_sigmoid_loss(
            v,
            t,
            ["a", "b", "c", "d"],
            ["q1", "q2"],
            ls,
            lb,
            pos_mask_override=pos_mask,
            ignore_mask=ign_mask,
            balance_pos_neg=True,
        )
        self.assertEqual(res["pos_count"], 3)
        self.assertEqual(res["neg_count"], 4)
        self.assertTrue(torch.isfinite(res["loss"]))
        res["loss"].backward()
        self.assertTrue(torch.isfinite(t.grad).all())

    def test_wise_ft_interpolation_bounds(self) -> None:
        base = {"a": np.array([1.0, 2.0], dtype=np.float32)}
        tuned = {"a": np.array([3.0, 6.0], dtype=np.float32)}
        self.assertTrue(np.allclose(interpolate_lora_state_dict(base, tuned, 0.0)["a"], base["a"]))
        self.assertTrue(np.allclose(interpolate_lora_state_dict(base, tuned, 1.0)["a"], tuned["a"]))
        self.assertTrue(np.allclose(interpolate_lora_state_dict(base, tuned, 0.5)["a"], [2.0, 4.0]))
        with self.assertRaises(ValueError):
            interpolate_lora_state_dict(base, tuned, 1.5)

    def test_select_winner_on_dev_and_zero_fn_leaks_guard(self) -> None:
        recs = [{"question": "doanh thu", "image_paths": ["p1"], "kind": "single"}]
        anchors, _ = build_infographic_anchors(recs)
        self.assertEqual(assert_zero_fn_leaks(anchors, {anchors[0].anchor_id: ["n1"]}, {}), 0)
        with self.assertRaises(ValueError):
            assert_zero_fn_leaks(anchors, {anchors[0].anchor_id: ["p1"]}, {})

        e0 = {
            "openviic_dev_t2i": {"Recall@1": 0.42},
            "openviic_dev_i2t": {"Recall@1": 0.12},
            "msvd_dev_t2v": {"Recall@1": 0.65},
            "viinfo_val300": {"Recall@5": 0.64},
        }
        e2 = {
            "openviic_dev_t2i": {"Recall@1": 0.43},
            "openviic_dev_i2t": {"Recall@1": 0.123},
            "msvd_dev_t2v": {"Recall@1": 0.655},
            "viinfo_val300": {"Recall@5": 0.655},
        }
        regressed = {
            "openviic_dev_t2i": {"Recall@1": 0.40},
            "openviic_dev_i2t": {"Recall@1": 0.12},
            "msvd_dev_t2v": {"Recall@1": 0.65},
            "viinfo_val300": {"Recall@5": 0.70},
        }
        win, _st, _wise = select_winner_on_dev(
            {"E0_locked": e0, "E2": e2, "REG": regressed},
            {"E0_locked": {"k": 0}, "E2": {"k": 2}, "REG": {"k": 9}},
            {"k": 0},
        )
        self.assertEqual(win, "E2")


if __name__ == "__main__":
    unittest.main()
