"""Regression tests for FIX-01 (numeric ops), FIX-02 (units), and FIX-03 (invalid QA payload contract)."""

from __future__ import annotations

import time
import unittest

from apps.api.services.qa_pipeline.payloads import QATimings, finalize_qa_payload
from src.vietmedia.grounding import EvidenceItem
from src.vietmedia.numeric_grounding import evaluate_numeric_claim
from src.vietmedia.qa.contracts import (
    QAResponse,
    parse_structured_qa_output,
    wrap_direct_answer_as_grounded_response,
)


class NumericOperationAndUnitContractTests(unittest.TestCase):
    def test_sum_question_with_intervening_noun_rejects_operand_and_accepts_exact_sum(self) -> None:
        ev = ["10 triệu", "20 triệu", "30 triệu"]
        for q in (
            "Tổng doanh thu là bao nhiêu?",
            "Tính tổng chi phí trong kỳ?",
            "Cho biết tổng giá trị của các mục?",
        ):
            bad = evaluate_numeric_claim("20 triệu", ev, question_vi=q)
            self.assertEqual(bad.status, "numeric_mismatch", q)
            self.assertEqual(bad.operation, "sum", q)
            self.assertEqual(bad.expected_values, (60_000_000.0,), q)
            good = evaluate_numeric_claim("60 triệu", ev, question_vi=q)
            self.assertEqual(good.status, "derived_exact", q)

    def test_operation_mismatch_and_non_sum_tong_compounds(self) -> None:
        ev = ["10 triệu", "20 triệu", "30 triệu"]
        wrong_op = evaluate_numeric_claim("Trung bình là 20 triệu", ev, question_vi="Tổng doanh thu là bao nhiêu?")
        self.assertEqual(wrong_op.status, "numeric_mismatch")
        self.assertEqual(wrong_op.operation, "sum")
        self.assertIn("operation_mismatch:mean_vs_sum", wrong_op.reason)

        diff_q = evaluate_numeric_claim("5 triệu", ["15 triệu", "40 triệu"], question_vi="A cao hơn B bao nhiêu?")
        self.assertEqual(diff_q.status, "numeric_mismatch")
        self.assertEqual(diff_q.operation, "diff")
        self.assertEqual(diff_q.expected_values, (25_000_000.0,))

        # Non-sum compounds containing 'tổng' stay literal (never summed).
        ceo = evaluate_numeric_claim(
            "50 triệu", ["50 triệu", "20 triệu"], question_vi="Tổng giám đốc nhận lương bao nhiêu?"
        )
        self.assertEqual(ceo.status, "consistent")
        self.assertEqual(ceo.operation, "literal")
        pres = evaluate_numeric_claim("Tổng thống nói 30", ["10 và 20"])
        self.assertEqual(pres.status, "numeric_mismatch")
        self.assertEqual(pres.operation, "literal")

        # Ambiguous 'tổng' phrasing returns unverified instead of false consistent.
        amb = evaluate_numeric_claim("20 triệu", ev, question_vi="Tổng hợp doanh thu quý 1 là bao nhiêu?")
        self.assertEqual(amb.status, "unverified")
        self.assertEqual(amb.reason, "ambiguous_operation")

    def test_supported_compatible_incompatible_and_unsupported_units(self) -> None:
        self.assertEqual(evaluate_numeric_claim("1 kg", ["1000 g"]).status, "consistent")
        self.assertEqual(evaluate_numeric_claim("1 tấn", ["1.000 kg"]).status, "consistent")
        self.assertEqual(evaluate_numeric_claim("120 phút", ["2 giờ"]).status, "consistent")
        self.assertEqual(evaluate_numeric_claim("1 km", ["1.000 m"]).status, "consistent")
        self.assertEqual(evaluate_numeric_claim("1 lít", ["1000 ml"]).status, "consistent")
        self.assertEqual(evaluate_numeric_claim("100 triệu đồng", ["100.000.000 VND"]).status, "consistent")
        self.assertEqual(
            evaluate_numeric_claim("3 tấn", ["1000 kg", "2 tấn"], question_vi="Tổng khối lượng?").status,
            "derived_exact",
        )

        # Incompatible supported units -> unit_mismatch.
        self.assertEqual(evaluate_numeric_claim("100 tấn", ["100 kg"]).status, "unit_mismatch")
        self.assertEqual(evaluate_numeric_claim("100 kg", ["100 lít"]).status, "unit_mismatch")
        self.assertEqual(evaluate_numeric_claim("100 USD", ["100 VND"]).status, "unit_mismatch")
        self.assertEqual(evaluate_numeric_claim("50%", ["50 triệu"]).status, "unit_mismatch")

        # Unsupported or missing units -> unverified (never falsely consistent).
        self.assertEqual(evaluate_numeric_claim("100 thùng", ["100 thùng"]).status, "unverified")
        self.assertEqual(evaluate_numeric_claim("100 hộp", ["100 thùng"]).status, "unverified")
        self.assertEqual(evaluate_numeric_claim("100", ["100 kg"]).status, "unverified")
        self.assertEqual(
            evaluate_numeric_claim("200", ["100 thùng", "100 thùng"], question_vi="Tổng?").status, "unverified"
        )

    def test_missing_or_mixed_evidence_returns_unverified_for_operations(self) -> None:
        self.assertEqual(
            evaluate_numeric_claim("10 triệu", ["10 triệu"], question_vi="Tổng doanh thu?").status, "unverified"
        )
        self.assertEqual(
            evaluate_numeric_claim("20 triệu", ["10 triệu", "10 kg"], question_vi="Tổng?").status, "unverified"
        )
        self.assertEqual(
            evaluate_numeric_claim("10 triệu", ["10 triệu", "20 triệu", "30 triệu"], question_vi="Chênh lệch?").status,
            "unverified",
        )

    def test_invalid_output_never_leaks_rejected_answer_text(self) -> None:
        ev = [EvidenceItem("ev_0", "a1", "image", ocr_text="Khối lượng là 100 kg.")]
        bad_unit = wrap_direct_answer_as_grounded_response("100 tấn", ev, question_vi="Khối lượng là bao nhiêu?")
        self.assertEqual(bad_unit.status, "invalid_output")
        self.assertEqual(bad_unit.answer_vi, "")
        self.assertEqual(bad_unit.cited_evidence_ids, [])
        self.assertEqual(bad_unit.validation_error, "unit_mismatch_with_evidence")
        self.assertEqual(bad_unit.numeric_consistency_status, "unit_mismatch")

        bad_json = parse_structured_qa_output(
            '{"status":"answered","answer_vi":"100 kg","claims":[{"text_vi":"100 kg","evidence_ids":["ev_fake"]}]}',
            ev,
        )
        self.assertEqual(bad_json.status, "invalid_output")
        self.assertEqual(bad_json.answer_vi, "")
        self.assertEqual(bad_json.validation_error, "invalid_or_incomplete_citations")

        unv = wrap_direct_answer_as_grounded_response("100 thùng", ev, question_vi="Số lượng?")
        self.assertEqual(unv.status, "answered")
        self.assertEqual(unv.answer_vi, "100 thùng")
        self.assertEqual(unv.numeric_consistency_status, "unverified")

        meta = {"ev_0": {"asset_id": "a1"}}
        for bad_st, raw_ans, num_st, err_code in (
            ("invalid_output", "Nội dung bị bác bỏ 99 tỷ", "numeric_mismatch", "numeric_conflict_with_evidence"),
            ("generation_error", "RuntimeError: CUDA secret traceback", "not_evaluated", "runtime_failure"),
        ):
            r = QAResponse(
                status=bad_st,
                answer_vi=raw_ans,
                cited_evidence_ids=["ev_0"],
                validation_error=err_code,
                numeric_consistency_status=num_st,
            )
            payload = finalize_qa_payload(
                "req-1", "QA-S", r, meta, r.status, r.answer_vi, "m", None, QATimings(time.perf_counter())
            )
            self.assertEqual(payload["status"], bad_st)
            self.assertEqual(payload["answer_vi"], "")
            self.assertEqual(payload["citations"], [])
            self.assertEqual(payload["validation_error"], err_code)
            if bad_st == "invalid_output":
                self.assertFalse(payload["schema_valid"])


if __name__ == "__main__":
    unittest.main()
