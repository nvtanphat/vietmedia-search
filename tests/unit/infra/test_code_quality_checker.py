"""Regression tests proving offline.check_code_quality fails non-zero on real violations."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from offline.check_code_quality import main as quality_main
from offline.check_code_quality import run_audit


def _write(base: Path, rel: str, content: str) -> None:
    fp = base / rel
    fp.parent.mkdir(parents=True, exist_ok=True)
    fp.write_text(content, encoding="utf-8")


class CodeQualityCheckerTests(unittest.TestCase):
    def test_clean_tree_passes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write(root, "src/vietmedia/ok.py", "def add(a: int, b: int) -> int:\n    return a + b\n")
            _write(root, "apps/web/src/ok.ts", "export const ok = true;\n")
            self.assertEqual(quality_main(["--root", str(root)]), 0)

    def test_detects_long_file_and_long_function_and_high_cc(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            long_py = "\n".join(f"X_{i} = {i}" for i in range(305)) + "\n"
            _write(root, "offline/too_long.py", long_py)
            long_fn = "def big(x: int) -> int:\n" + "".join("    x += 1\n" for _ in range(42)) + "    return x\n"
            _write(root, "src/vietmedia/big_fn.py", long_fn)
            branches = "\n".join(f"    if x == {i}: return {i}" for i in range(11))
            _write(root, "apps/api/high_cc.py", f"def branchy(x: int) -> int:\n{branches}\n    return -1\n")

            rep = run_audit(root)
            errs = "\n".join(rep["hard_errors"])
            self.assertIn("file exceeds 300 lines", errs)
            self.assertIn("function exceeds 40 lines", errs)
            self.assertIn("function exceeds CC cap 10", errs)
            self.assertEqual(quality_main(["--root", str(root)]), 1)

    def test_detects_boundaries_secrets_catchall_and_web_length(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write(root, "src/vietmedia/bad_import.py", "import apps.api.main\nimport offline.training\n")
            _write(root, "apps/api/utils.py", "def f() -> None:\n    pass\n")
            _write(root, "offline/leak.py", "TOK = 'hf_' + 'abcdefghijklmnopqrstuvwxyz123456'\n")
            _write(root, "offline/sec.py", 'KEY = "AKIA1234567890ABCDEF"\n')
            _write(root, "apps/web/src/BigComponent.tsx", "\n".join("export const a = 1;" for _ in range(302)))

            rep = run_audit(root)
            errs = "\n".join(rep["hard_errors"])
            self.assertIn("forbidden import 'apps.api.main'", errs)
            self.assertIn("forbidden import 'offline.training'", errs)
            self.assertIn("forbidden catch-all filename", errs)
            self.assertIn("secret pattern (aws_access_key)", errs)
            self.assertIn("BigComponent.tsx", errs)
            self.assertEqual(quality_main(["--root", str(root)]), 1)

    def test_detects_folder_cap_and_duplicates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for i in range(13):
                _write(root, f"src/vietmedia/crowded/m_{i}.py", f"VAL = {i}\n")
            dup_body = "\n".join(f"    v{i} = x + {i}" for i in range(9)) + "\n    return v8\n"
            _write(root, "offline/dup_a.py", f"def fn_a(x: int) -> int:\n{dup_body}")
            _write(root, "offline/dup_b.py", f"def fn_b(x: int) -> int:\n{dup_body}")

            rep = run_audit(root)
            errs = "\n".join(rep["hard_errors"])
            self.assertIn("folder exceeds 12 source files", errs)
            self.assertIn("cross-file duplicate block", errs)
            self.assertEqual(quality_main(["--root", str(root)]), 1)


if __name__ == "__main__":
    unittest.main()
