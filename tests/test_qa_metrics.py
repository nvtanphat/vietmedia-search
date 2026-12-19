import unittest

from src.vietmedia.eval.qa_metrics import compute_anls, compute_token_f1, normalize_answer_vi


class QAMetricsTests(unittest.TestCase):
    def test_normalize_preserves_diacritics(self):
        self.assertEqual(normalize_answer_vi("  120 Tỷ VND! "), "120 tỷ vnd")
        self.assertEqual(normalize_answer_vi("Ca\u0301 phe\u0302."), "cá phê")

    def test_anls_exact_and_threshold(self):
        self.assertEqual(compute_anls("120 tỷ VND", "120 tỷ vnd"), 1.0)
        self.assertEqual(compute_anls("hoàn toàn khác", "120 tỷ"), 0.0)
        # Small typo should pass threshold 0.5
        self.assertGreater(compute_anls("doanh thu 120 ty", "doanh thu 120 tỷ"), 0.8)

    def test_token_f1(self):
        self.assertEqual(compute_token_f1("120 tỷ đồng", "120 tỷ đồng"), 1.0)
        self.assertAlmostEqual(compute_token_f1("120 tỷ", "120 tỷ đồng"), 0.8, places=5)
        self.assertEqual(compute_token_f1("abc", "xyz"), 0.0)


if __name__ == "__main__":
    unittest.main()
