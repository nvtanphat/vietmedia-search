"""Unit tests for canonical R1/R2/R3 multi-hop Multimodal RAG components."""

from __future__ import annotations

import unittest

import numpy as np

from offline.evaluation.validation.multihop_reasoning import (
    build_conditioned_qa_question,
    needs_evidence_conditioning,
    parse_evidence_extraction,
    safe_eval_arithmetic,
)
from offline.evaluation.validation.multihop_retrieval import (
    needs_decomposition,
    parse_subqueries,
    retrieve_evidence_aware,
)
from src.vietmedia.qa.rag import build_ocr_bm25_index


class MultihopRagUnitTests(unittest.TestCase):
    def test_needs_decomposition_detects_compound_and_skips_simple(self) -> None:
        self.assertFalse(needs_decomposition("Tên giải thưởng trong hình là gì?"))
        self.assertTrue(needs_decomposition("Tổng số ca mắc ngày 11/2/2020 và ngày 12/2/2020 là bao nhiêu?"))
        self.assertTrue(needs_decomposition("So sánh doanh thu năm 2022 với năm 2023"))

    def test_parse_subqueries_blocks_invented_numbers_and_drift(self) -> None:
        orig = "Tổng số ca mắc COVID-19 ngày 11/2/2020 và 12/2/2020 tại Vĩnh Phúc"
        raw = '["ca mắc COVID-19 ngày 11/2/2020 tại Vĩnh Phúc", "ca mắc ngày 99/9/2029", "thời tiết hà nội mưa"]'
        subqs, meta = parse_subqueries(raw, orig)
        self.assertEqual(subqs[0], orig)
        self.assertEqual(len(subqs), 2)
        self.assertEqual(meta["dropped_invented_number"], 1)
        self.assertEqual(meta["dropped_drift"], 1)

    def test_retrieve_evidence_aware_coverage_and_distractor_suppression(self) -> None:
        ocr = {
            "d1": "bản tin covid 19 ngày 11 tháng 2 vĩnh phúc 15 ca",
            "d2": "bản tin covid 19 ngày 12 tháng 2 vĩnh phúc 6 ca",
            "d3": "bản tin covid 19 ngày 11 tháng 2 vĩnh phúc 15 ca bản sao",
            "d4": "dự báo thời tiết hà nội nhiệt độ 20 độ c",
        }
        bm25 = build_ocr_bm25_index(ocr)
        embs = {
            "d1": np.array([1.0, 0.0], dtype=np.float32),
            "d2": np.array([0.0, 1.0], dtype=np.float32),
            "d3": np.array([0.99, 0.14], dtype=np.float32),
            "d4": np.array([-0.5, -0.5], dtype=np.float32),
        }
        # Compound query with 2 sub-queries must cover BOTH d1 and d2 while dropping near-dup d3 and distractor d4.
        q0 = "tổng số ca covid 19 vĩnh phúc ngày 11 và ngày 12"
        q1 = "ca covid 19 vĩnh phúc ngày 11"
        q2 = "ca covid 19 vĩnh phúc ngày 12"
        res = retrieve_evidence_aware(
            q0,
            [q0, q1, q2],
            {q0: ["d1", "d3", "d2", "d4"], q1: ["d1", "d3"], q2: ["d2", "d4"]},
            bm25,
            embeddings_by_id=embs,
            use_visual=True,
            max_images=4,
            single_margin_ratio=0.80,
            multi_margin_ratio=0.85,
        )
        self.assertIn("d1", res["selected_ids"])
        self.assertIn("d2", res["selected_ids"])
        self.assertNotIn("d4", res["selected_ids"])

        # Simple query with sharp top-1 margin stops early instead of padding distractors.
        bm25_s = build_ocr_bm25_index({"a": "giải nobel hóa học năm 2023", "b": "bản đồ thời tiết", "c": "xe máy"})
        res_s = retrieve_evidence_aware(
            "giải nobel hóa học năm 2023",
            ["giải nobel hóa học năm 2023"],
            {"giải nobel hóa học năm 2023": ["a", "b", "c"]},
            bm25_s,
            use_visual=False,
            single_margin_ratio=0.80,
        )
        self.assertEqual(res_s["selected_ids"][0], "a")
        self.assertLessEqual(res_s["effective_k"], 2)

    def test_parse_evidence_extraction_and_safe_arithmetic(self) -> None:
        raw = "[ev_0]: Vĩnh Phúc ghi nhận 15 ca ngày 11/2\n[ev_1]: KHÔNG CÓ\n[ev_2]: 6 ca ngày 12/2\nEXPR: 15 + 6"
        p = parse_evidence_extraction(raw, ["ev_0", "ev_1", "ev_2"])
        self.assertEqual(p["relevant_ids"], ["ev_0", "ev_2"])
        self.assertEqual(p["dropped_distractors"], ["ev_1"])
        self.assertFalse(p["all_absent"])
        self.assertEqual(safe_eval_arithmetic(p["expr"], "15 ca và 6 ca"), "21")
        # Reject fabricated operand & unsafe syntax.
        self.assertIsNone(safe_eval_arithmetic("15 + 99", "15 ca và 6 ca"))
        self.assertIsNone(safe_eval_arithmetic("__import__('os').system('ls')", "15 ca"))
        cond = build_conditioned_qa_question("Tổng?", p["notes"], p["relevant_ids"], calc_result="21")
        self.assertIn("21", cond)
        self.assertNotIn("ev_1", cond)

        p_all = parse_evidence_extraction("[ev_0]: KHÔNG CÓ\n[ev_1]: không liên quan", ["ev_0", "ev_1"])
        self.assertTrue(p_all["all_absent"])
        self.assertTrue(needs_evidence_conditioning("Tổng số ca?", 1))
        self.assertFalse(needs_evidence_conditioning("Tên giải đấu?", 1))


if __name__ == "__main__":
    unittest.main()
