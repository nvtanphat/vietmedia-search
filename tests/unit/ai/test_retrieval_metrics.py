import math
import unittest

import numpy as np

from offline.evaluation import (
    compute_similarity_matrix,
    evaluate_rankings,
)
from src.vietmedia.retrieval import (
    aggregate_frame_embeddings,
    l2_normalize,
)


class RetrievalMetricsTests(unittest.TestCase):
    def test_exact_hand_calculated_metrics(self):
        # 2 queries, 3 docs
        # q0 ranks: d1 (rel), d2 (non-rel), d0 (non-rel) -> R@1=1, RR=1, AP=1, nDCG=1
        # q1 ranks: d0 (non-rel), d1 (rel), d2 (rel) -> 2 relevant docs:
        #   R@1=0, R@5=1, Hit@1=0, Hit@5=1
        #   RR = 1/2 = 0.5
        #   AP = (1/2 + 2/3) / 2 = 7/12 = 0.583333
        #   DCG@10 = 1/log2(3) + 1/log2(4)
        #   IDCG@10 = 1/log2(2) + 1/log2(3)
        sim = np.array(
            [
                [0.1, 0.9, 0.2],
                [0.9, 0.5, 0.4],
            ],
            dtype=np.float32,
        )
        qids = ["q0", "q1"]
        dids = ["d0", "d1", "d2"]
        qrels = {"q0": {"d1"}, "q1": {"d1", "d2"}}

        summary, rows = evaluate_rankings(sim, qids, dids, qrels, ks=(1, 5, 10))
        self.assertAlmostEqual(summary["Recall@1"], 0.5, places=6)
        self.assertAlmostEqual(summary["Recall@5"], 1.0, places=6)
        self.assertAlmostEqual(summary["MRR"], 0.75, places=6)
        self.assertAlmostEqual(summary["mAP"], (1.0 + 7.0 / 12.0) / 2.0, places=6)
        expected_ndcg_q1 = (1.0 / math.log2(3) + 1.0 / math.log2(4)) / (1.0 + 1.0 / math.log2(3))
        self.assertAlmostEqual(summary["nDCG@10"], (1.0 + expected_ndcg_q1) / 2.0, places=6)
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["first_relevant_rank"], 1)
        self.assertEqual(rows[1]["first_relevant_rank"], 2)

    def test_missing_qrel_raises_instead_of_silent_drop(self):
        sim = np.eye(2, dtype=np.float32)
        with self.assertRaisesRegex(ValueError, "no ground-truth"):
            evaluate_rankings(sim, ["q0", "q1"], ["d0", "d1"], {"q0": {"d0"}})

    def test_frame_aggregation_methods(self):
        frames = np.array([[1.0, 0.0], [0.0, 1.0], [0.8, 0.6]], dtype=np.float32)
        for method in ("mean", "max", "top_m"):
            vec = aggregate_frame_embeddings(frames, method=method, top_m=2)
            self.assertEqual(vec.shape, (2,))
            self.assertAlmostEqual(float(np.linalg.norm(vec)), 1.0, places=5)
        with self.assertRaises(ValueError):
            aggregate_frame_embeddings(frames, method="invalid")

    def test_similarity_matrix_normalized(self):
        a = np.array([[3.0, 4.0]], dtype=np.float32)
        b = np.array([[3.0, 4.0], [-4.0, 3.0]], dtype=np.float32)
        sim = compute_similarity_matrix(a, b)
        self.assertAlmostEqual(float(sim[0, 0]), 1.0, places=5)
        self.assertAlmostEqual(float(sim[0, 1]), 0.0, places=5)
        self.assertAlmostEqual(float(np.linalg.norm(l2_normalize(a)[0])), 1.0, places=5)


if __name__ == "__main__":
    unittest.main()
