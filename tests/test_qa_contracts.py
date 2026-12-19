import unittest

from src.vietmedia.qa import (
    EvidenceItem,
    QAClaim,
    Qwen3VLAdapter,
    build_grounded_qa_prompt,
    parse_structured_qa_output,
    validate_citations,
)


class QAContractTests(unittest.TestCase):
    def setUp(self):
        self.evidence = [
            EvidenceItem(evidence_id="ev_1", source_image_id="images/1.jpg", ocr_text="Doanh thu 120 tỷ"),
            EvidenceItem(evidence_id="ev_2", source_image_id="images/2.jpg"),
        ]

    def test_validate_citations_accepts_valid_and_flags_hallucinated(self):
        claims = [QAClaim(text_vi="Doanh thu 120 tỷ", evidence_ids=["ev_1", "ev_fake"])]
        valid, invalid, ok = validate_citations(claims, self.evidence)
        self.assertEqual(valid, ["ev_1"])
        self.assertEqual(invalid, ["ev_fake"])
        self.assertFalse(ok)

    def test_parse_structured_qa_downgrades_on_invalid_citation(self):
        raw = '{"status":"answered","answer_vi":"120 tỷ","claims":[{"text_vi":"120 tỷ","evidence_ids":["ev_999"]}]}'
        resp = parse_structured_qa_output(raw, self.evidence, latency_ms=100.0)
        self.assertEqual(resp.status, "insufficient_evidence")
        self.assertEqual(resp.invalid_evidence_ids, ["ev_999"])

    def test_parse_structured_qa_accepts_grounded_answer(self):
        raw = '{"status":"answered","answer_vi":"120 tỷ","claims":[{"text_vi":"120 tỷ","evidence_ids":["ev_1"]}]}'
        resp = parse_structured_qa_output(raw, self.evidence, latency_ms=50.0)
        self.assertEqual(resp.status, "answered")
        self.assertEqual(resp.cited_evidence_ids, ["ev_1"])
        self.assertEqual(resp.invalid_evidence_ids, [])

    def test_parse_structured_qa_handles_malformed_json(self):
        resp = parse_structured_qa_output("not json at all", self.evidence)
        self.assertEqual(resp.status, "insufficient_evidence")

    def test_prompt_contains_evidence_ids(self):
        prompt = build_grounded_qa_prompt("Doanh thu là bao nhiêu?", self.evidence)
        self.assertIn("ev_1", prompt)
        self.assertIn("images/1.jpg", prompt)
        self.assertIn("ev_2", prompt)

    def test_adapter_requires_load_before_answer(self):
        adapter = Qwen3VLAdapter()
        with self.assertRaisesRegex(RuntimeError, "load"):
            adapter.answer("Câu hỏi?", [], self.evidence)


if __name__ == "__main__":
    unittest.main()
