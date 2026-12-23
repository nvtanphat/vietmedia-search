"""Unit tests for shared Retrieval & QA evaluators (loading, scoring, aggregation, manifest)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from offline.evaluation import (
    assert_eval_isolation,
    load_msvd_queries,
    load_openviic_split,
    normalize_qa_items,
    score_qa_prediction,
    summarize_qa_predictions,
    write_eval_manifest,
)


class SharedEvaluatorsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)

    def test_load_openviic_split_and_require_existing_images(self) -> None:
        img_dir = self.root / "images"
        img_dir.mkdir()
        (img_dir / "a.jpg").write_bytes(b"img")
        split_json = self.root / "dev.json"
        split_json.write_text(
            json.dumps(
                {
                    "a.jpg": {"captions": ["Một con mèo\nMột con mèo", "Chú mèo ngủ"]},
                    "missing.jpg": ["Ảnh thiếu"],
                }
            ),
            encoding="utf-8",
        )
        ids, paths, qids, qtexts, t2i, i2t = load_openviic_split(split_json, img_dir, require_existing_images=True)
        self.assertEqual(ids, ["a.jpg"])
        self.assertEqual(paths, [img_dir / "a.jpg"])
        self.assertEqual(len(qids), 2)
        self.assertEqual(qtexts, ["Một con mèo", "Chú mèo ngủ"])
        self.assertEqual(t2i[qids[0]], {"a.jpg"})
        self.assertEqual(i2t["a.jpg"], set(qids))

    def test_load_msvd_queries_deduplicates_and_caps(self) -> None:
        rows = [
            {"video": "v1.avi", "captions": ["c1", "c1", "c2", "c3", "c4", "c5", "c6"]},
        ]
        doc_ids, qids, qtexts, qrels = load_msvd_queries(rows, max_captions_per_clip=5)
        self.assertEqual(doc_ids, ["v1.avi"])
        self.assertEqual(len(qids), 5)
        self.assertEqual(qtexts, ["c1", "c2", "c3", "c4", "c5"])
        self.assertTrue(all(v == {"v1.avi"} for v in qrels.values()))

    def test_qa_normalize_score_and_summarize(self) -> None:
        items = normalize_qa_items(
            [
                {
                    "question_id": "q1",
                    "image_path": r"images\a.png",
                    "question": "Tỷ lệ?",
                    "answer": "10,5%",
                    "answer_source": "extractive",
                },
                {
                    "question_id": "q2",
                    "image_paths": ["images/b.png", "images/c.png"],
                    "question": "Tổng?",
                    "answer": "20",
                },
            ]
        )
        self.assertEqual(items[0]["kind"], "single")
        self.assertEqual(items[0]["image_paths"], ["images/a.png"])
        self.assertEqual(items[1]["kind"], "multi")
        self.assertEqual(items[1]["answer_source"], "unknown")

        r1 = score_qa_prediction(
            items[0], pred_answer="10.5%", status="answered", latency_ms=100.0, citation_reference_valid=True
        )
        r2 = score_qa_prediction(
            items[1], pred_answer="sai", status="invalid_output", latency_ms=300.0, validation_error="bad_json"
        )
        summary = summarize_qa_predictions([r1, r2])
        self.assertEqual(summary["overall"]["count"], 2)
        self.assertEqual(summary["overall"]["Exact_Match"], 0.5)
        self.assertEqual(summary["overall"]["invalid_output_count"], 1)
        self.assertEqual(summary["overall"]["schema_valid_rate"], 0.5)
        self.assertEqual(summary["single"]["count"], 1)
        self.assertEqual(summary["multi"]["count"], 1)
        self.assertEqual(sorted(summary["by_answer_source"].keys()), ["extractive", "unknown"])

    def test_write_eval_manifest_v2_checksums_and_success_marker(self) -> None:
        rp = self.root / "report.json"
        rp.write_text('{"ok": true}\n', encoding="utf-8")
        mp = write_eval_manifest(
            self.root,
            kind="test_eval",
            stage="qa-eval",
            run_id="run123",
            source_sha256="a" * 64,
            file_paths=[rp],
            extra_meta={"release_id": "vms-test"},
        )
        m = json.loads(mp.read_text(encoding="utf-8"))
        self.assertEqual(m["schema_version"], 2)
        self.assertEqual(m["release_id"], "vms-test")
        self.assertIn("report.json", m["files"])
        self.assertEqual((self.root / "SUCCESS").read_text(encoding="utf-8").strip(), "run123")

    def test_eval_isolation_blocks_cross_mode_leakage(self) -> None:
        # Valid frozen and dev configs pass cleanly.
        assert_eval_isolation(
            mode="frozen",
            stage="frozen-qa-eval",
            expected_frozen_stage="frozen-qa-eval",
            env={"VMS_RELEASE_LOCK_PATH": "configs/releases/release_lock.json"},
        )
        assert_eval_isolation(
            mode="dev_val300_dev60",
            stage="qa-eval",
            expected_frozen_stage="frozen-qa-eval",
            env={"VMS_EVAL_ADAPTER": "/tmp/a.safetensors"},
        )
        # Frozen without lock, with unlocked adapter, or with dev root must fail closed.
        for bad_env in (
            {},
            {"VMS_RELEASE_LOCK_PATH": "lock.json", "VMS_EVAL_ADAPTER": "/tmp/unlocked.safetensors"},
            {"VMS_RELEASE_LOCK_PATH": "lock.json", "VMS_OPENVIIC_DEV_ROOT": "/data/dev"},
        ):
            with self.assertRaises(ValueError):
                assert_eval_isolation(
                    mode="frozen",
                    stage="frozen-retrieval-eval",
                    expected_frozen_stage="frozen-retrieval-eval",
                    env=bad_env,
                )
        # Dev mode with frozen stage or test root env must fail closed.
        with self.assertRaises(ValueError):
            assert_eval_isolation(
                mode="openviic_transfer",
                stage="frozen-retrieval-eval",
                expected_frozen_stage="frozen-retrieval-eval",
                env={},
            )
        for bad_env in (
            {"VMS_OPENVIIC_TEST_ROOT": "/data/test"},
            {"VMS_MSVD_TEST_ROOT": "/data/test"},
            {"VMS_VQA_TEST_ROOT": "/data/test"},
            {"VMS_RELEASE_LOCK_PATH": "lock.json"},
        ):
            with self.assertRaises(ValueError):
                assert_eval_isolation(
                    mode="dev_val300_dev60",
                    stage="qa-eval",
                    expected_frozen_stage="frozen-qa-eval",
                    env=bad_env,
                )


if __name__ == "__main__":
    unittest.main()
