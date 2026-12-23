import json
import tempfile
import unittest
from pathlib import Path

from offline.datasets import qlora_corpus as prep
from offline.training import compute_config_hash, compute_dataset_hash, extract_canonical_qa_pair
from offline.training.qlora_config import is_vision_parameter, mask_prompt_labels


def _write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


def _touch_img(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\xff\xd8\xff\xe0test")


class QLoRACorpusAndMaskingTests(unittest.TestCase):
    def test_mask_prompt_labels_assistant_only(self):
        labels = mask_prompt_labels([10, 20, 30, 40, 50], prompt_len=3)
        self.assertEqual(labels, [-100, -100, -100, 40, 50])
        with self.assertRaises(ValueError):
            mask_prompt_labels([1, 2], prompt_len=3)

    def test_is_vision_parameter(self):
        self.assertTrue(is_vision_parameter("model.visual.blocks.0.attn.qkv.weight"))
        self.assertTrue(is_vision_parameter("vision_tower.layers.0.self_attn.q_proj"))
        self.assertFalse(is_vision_parameter("model.language_model.layers.0.self_attn.q_proj.weight"))

    def test_build_corpus_scopes_qids_and_isolates_groups(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            raw = root / "raw"
            out = root / "out"
            for name in ("images/a.jpg", "images/b.jpg", "images/c.jpg", "images/d.jpg", "images/t.jpg"):
                _touch_img(raw / name)
            # Same numeric question_id "1" across single_train and multi_test must NOT falsely exclude single_train.
            _write_json(
                raw / "data/single_train.json",
                [
                    {"question_id": "1", "image_path": "images/a.jpg", "question": "Q1?", "answer": "A1"},
                    {"question_id": "2", "image_path": "images/b.jpg", "question": "Q2?", "answer": "A2"},
                    {"question_id": "3", "image_path": "images/c.jpg", "question": "Q3?", "answer": "A3"},
                ],
            )
            _write_json(
                raw / "data/multi_train.json",
                [
                    # Links b.jpg and c.jpg in one connected group.
                    {
                        "question_id": "10",
                        "image_paths": ["images/b.jpg", "images/c.jpg"],
                        "question": "QM?",
                        "answer": "AM",
                    },
                    {"question_id": "11", "image_paths": ["images/d.jpg"], "question": "QM2?", "answer": "AM2"},
                ],
            )
            _write_json(
                raw / "data/single_test.json",
                [{"question_id": "99", "image_path": "images/t.jpg", "question": "QT?", "answer": "AT"}],
            )
            _write_json(
                raw / "data/multi_test.json",
                [{"question_id": "1", "image_paths": ["images/t.jpg"], "question": "QMT?", "answer": "AMT"}],
            )

            manifest = prep.build_corpus(
                raw_dir=raw,
                out_dir=out,
                existing_dev_report=None,
                g0_manifest=None,
                dev_per_kind=1,
                pilot_per_kind=1,
                seed=42,
            )
            self.assertEqual(manifest["counts"]["train_dev_image_overlap"], 0)
            self.assertEqual(manifest["counts"]["train_test_image_overlap"], 0)
            self.assertEqual(manifest["counts"].get("excluded_test_qid", 0), 0)
            self.assertEqual(manifest["counts"]["dev_total"], 2)
            # Verify single canonical internal schema (no redundant messages/images or fabricated citation keys).
            first_row = json.loads((out / "train_eligible.jsonl").read_text(encoding="utf-8").splitlines()[0])
            self.assertEqual(first_row["schema_version"], 1)
            self.assertEqual(first_row["dataset"], "viinfographicvqa")
            self.assertEqual(first_row["split"], "train")
            self.assertEqual(first_row["supervision_type"], "answer_level_vi_qa")
            for removed_key in (
                "images",
                "messages",
                "sft_prompt",
                "sft_target_json",
                "sft_direct_prompt",
                "sft_direct_target",
            ):
                self.assertNotIn(removed_key, first_row)

            img_refs, q_vi, a_vi = extract_canonical_qa_pair(first_row)
            self.assertEqual(img_refs, first_row["image_paths"])
            self.assertEqual(q_vi, first_row["question"])
            self.assertEqual(a_vi, first_row["answer"])

            # compute_dataset_hash verifies actual JSONL file checksums against manifest!
            ds_hash = compute_dataset_hash(out / "training_manifest.json")
            self.assertEqual(len(ds_hash), 64)
            (out / "train_eligible.jsonl").write_text("corrupted\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "integrity mismatch"):
                compute_dataset_hash(out / "training_manifest.json")
            self.assertEqual(compute_config_hash({"a": 1, "b": 2}), compute_config_hash({"b": 2, "a": 1}))


if __name__ == "__main__":
    unittest.main()
