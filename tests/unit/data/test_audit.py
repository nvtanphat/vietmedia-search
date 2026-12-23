import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from offline.datasets import audit, audit_io, audit_splits

JPEG_MAGIC = b"\xff\xd8\xff\xe0\x00\x10JFIF"


def _write_fake_image(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(JPEG_MAGIC + payload)


def _write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")


class G0AuditTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.addCleanup(self.temp.cleanup)

    def _build_fixture(self, approved: bool = False, leak_openviic: bool = False):
        raw = self.root / "raw"
        # 1. openviic
        _write_fake_image(raw / "openviic/images/img_train.jpg", b"train-bytes-1")
        _write_fake_image(
            raw / "openviic/images/img_test.jpg",
            b"train-bytes-1" if leak_openviic else b"test-bytes-2",
        )
        _write_json(raw / "openviic/train.json", {"img_train.jpg": ["Người đang nấu ăn\nngười đang nấu ăn", ""]})
        _write_json(raw / "openviic/test.json", {"img_test.jpg": ["Con mèo ngồi trên ghế"]})

        # 2. msvd_vi (prompts must be ignored)
        msvd_vid = raw / "msvd_vi/videos/clip1.avi"
        msvd_vid.parent.mkdir(parents=True, exist_ok=True)
        msvd_vid.write_bytes(b"RIFF\x00\x00\x00\x00AVI ")
        _write_json(
            raw / "msvd_vi/rows.json",
            [
                {
                    "video": "videos/clip1.avi",
                    "url": "https://example.com/v1",
                    "split": "train",
                    "prompts": ["Hãy mô tả video này"],
                    "captions": ["Một người đang chạy bộ"],
                }
            ],
        )

        # 3. viinfographicvqa
        _write_fake_image(raw / "viinfographicvqa/images/1.jpg", b"vqa-single-1")
        _write_fake_image(raw / "viinfographicvqa/images/2.jpg", b"vqa-multi-2")
        _write_json(
            raw / "viinfographicvqa/data/single_test.json",
            [
                {
                    "question_id": "s1",
                    "image_path": "images/1.jpg",
                    "image_type": "infographic",
                    "answer_source": "text",
                    "element": "chart",
                    "question": "Tổng số là bao nhiêu?",
                    "answer": "100",
                }
            ],
        )
        _write_json(
            raw / "viinfographicvqa/data/multi_test.json",
            [
                {
                    "question_id": "m1",
                    "image_paths": ["images/2.jpg"],
                    "image_type": "infographic",
                    "answer_source": "text",
                    "question": "Màu nào cao nhất?",
                    "answer": "Xanh",
                }
            ],
        )

        plan_path = self.root / "datasets.plan.json"
        status = "approved" if approved else "unreviewed"
        _write_json(
            plan_path,
            {
                "datasets": [
                    {"id": "openviic", "rights_status": status},
                    {"id": "msvd_vi", "rights_status": status},
                    {"id": "viinfographicvqa", "rights_status": status, "external_api_rights": status},
                ]
            },
        )
        return raw, plan_path

    def test_normalize_and_dedup_vietnamese(self):
        # NFD "a" + combining acute vs NFC "á"
        nfd = "Ca\u0301 phe\u0302  su\u031b\u0303a   đa\u0301"
        self.assertEqual(audit.normalize_vi_text(nfd), "Cá phê sữa đá")
        caps = audit.split_and_dedup_captions("id1", ["Dòng một\ndòng một", "", "  Dòng hai  "])
        self.assertEqual(len(caps), 2)
        self.assertEqual(caps[0]["normalized"], "Dòng một")
        self.assertEqual(caps[1]["normalized"], "Dòng hai")

    def test_html_detection(self):
        self.assertTrue(audit.is_probably_html(b"<!DOCTYPE html><html>Google Drive virus scan"))
        self.assertFalse(audit.is_probably_html(JPEG_MAGIC + b"data"))

    def test_audit_blocks_when_rights_unreviewed(self):
        raw, plan_path = self._build_fixture(approved=False)
        out = self.root / "out"
        report = audit.run_audit(raw, out, plan_path)
        self.assertEqual(report["gate_status"], "BLOCKED")
        for rel in (
            "reports/data_audit.json",
            report["manifest_file"],
            "split_manifest.json",
            "qrels.tsv",
            "license_register.csv",
            "SHA256SUMS",
            "dataset_card.md",
        ):
            self.assertTrue((out / rel).is_file(), f"Missing artifact: {rel}")

    def test_audit_passes_clean_approved_fixture(self):
        raw, plan_path = self._build_fixture(approved=True)
        out = self.root / "out"
        valid_probe = {"decode_status": "ok", "duration_ms": 3000, "has_video": True, "has_audio": False}
        with patch.object(audit_splits, "probe_media_ffprobe", return_value=valid_probe):
            report = audit.run_audit(raw, out, plan_path)
        self.assertEqual(report["gate_status"], "PASS", report["blockers"])
        qrels_text = (out / "qrels.tsv").read_text(encoding="utf-8")
        self.assertNotIn("Hãy mô tả video này", qrels_text)
        self.assertIn("msvd_vi:train:videos/clip1.avi:c0", qrels_text)

    def test_audit_blocks_cross_split_exact_leakage(self):
        raw, plan_path = self._build_fixture(approved=True, leak_openviic=True)
        out = self.root / "out"
        report = audit.run_audit(raw, out, plan_path)
        self.assertEqual(report["gate_status"], "BLOCKED")
        self.assertEqual(report["leakage"]["exact_sha256_cross_split_count"], 1)

    def test_download_file_rejects_html_and_verifies_sha(self):
        class _FakeResp(io.BytesIO):
            status = 200

            def __enter__(self):
                return self

            def __exit__(self, *args):
                self.close()

        dest = self.root / "dl" / "sample.bin"
        with (
            patch.object(audit_io.urllib.request, "urlopen", return_value=_FakeResp(b"<!DOCTYPE html>login")),
            self.assertRaisesRegex(ValueError, "HTML response"),
        ):
            audit.download_file("https://example.com/file.zip", dest)
        self.assertFalse(dest.exists())

        payload = b"valid-binary-data"
        import hashlib

        digest = hashlib.sha256(payload).hexdigest()
        with patch.object(audit_io.urllib.request, "urlopen", return_value=_FakeResp(payload)):
            audit.download_file("https://example.com/file.zip", dest, expected_sha256=digest)
        self.assertEqual(dest.read_bytes(), payload)

    def test_kaggle_manifest_and_success_marker(self):
        raw, plan_path = self._build_fixture(approved=True)
        out = self.root / "out_kaggle"
        old_env = {k: os.environ.get(k) for k in ("VMS_RUN_ID", "VMS_STAGE", "VMS_SOURCE_SHA256")}
        try:
            os.environ["VMS_RUN_ID"] = "abc123"
            os.environ["VMS_STAGE"] = "data-audit"
            os.environ["VMS_SOURCE_SHA256"] = "0" * 64
            audit.run_audit(raw, out, plan_path)
        finally:
            for k, v in old_env.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
        manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["run_id"], "abc123")
        self.assertEqual(manifest["stage"], "data-audit")
        self.assertEqual((out / "SUCCESS").read_text(encoding="utf-8").strip(), "abc123")


if __name__ == "__main__":
    unittest.main()
