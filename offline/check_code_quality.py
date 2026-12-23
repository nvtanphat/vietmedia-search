"""Automated code-organization, complexity, and architecture-boundary checker."""

from __future__ import annotations

import argparse
import ast
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SCAN_ROOTS = ("apps", "src", "offline")
EXCLUDE_DIRS = {".git", "__pycache__", ".venv", "node_modules", ".next", "dist", "runs", "data", "releases"}
BAD_STEMS = {"utils", "helpers", "helper", "util", "common_utils", "misc"}


def _is_forbidden_name(path: Path) -> bool:
    stem = path.stem.lower()
    if stem in BAD_STEMS:
        return True
    return stem.endswith("_helpers") or stem.endswith("_utils")


def _cyclomatic_complexity(node: ast.AST) -> int:
    cc = 1
    for child in ast.walk(node):
        if isinstance(
            child, (ast.If, ast.While, ast.For, ast.AsyncFor, ast.ExceptHandler, ast.With, ast.AsyncWith, ast.IfExp)
        ):
            cc += 1
        elif isinstance(child, ast.BoolOp):
            cc += max(0, len(child.values) - 1)
        elif isinstance(child, ast.comprehension):
            cc += 1 + len(child.ifs)
    return cc


def _iter_python_files(root: Path) -> list[Path]:
    files: list[Path] = []
    for sub in SCAN_ROOTS:
        base = root / sub
        if not base.is_dir():
            continue
        for p in sorted(base.rglob("*.py")):
            if not any(part in EXCLUDE_DIRS for part in p.parts):
                files.append(p)
    return files


def _check_boundaries(rel: str, tree: ast.AST) -> list[str]:
    violations: list[str] = []
    in_src = rel.startswith("src/vietmedia/")
    in_apps = rel.startswith("apps/")
    if not (in_src or in_apps):
        return violations
    for node in ast.walk(tree):
        names: list[str] = []
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module:
            names = [node.module]
        for mod in names:
            if mod == "offline" or mod.startswith("offline."):
                violations.append(f"{rel}:{getattr(node, 'lineno', 1)} forbidden import '{mod}' from production")
            if in_src and (mod == "apps" or mod.startswith("apps.")):
                violations.append(f"{rel}:{getattr(node, 'lineno', 1)} forbidden import '{mod}' from src/vietmedia")
    return violations


def run_audit(
    root: Path = REPO_ROOT,
    *,
    max_lines: int = 400,
    warn_lines: int = 300,
    max_folder_files: int = 12,
    warn_cc: int = 10,
    max_cc: int = 60,
) -> dict[str, Any]:
    """Scan Python source files and return hard violations and advisory metrics."""
    files = _iter_python_files(root)
    folder_counts: dict[str, int] = {}
    hard_errors: list[str] = []
    files_warn: list[dict[str, Any]] = []
    cc_warn: list[dict[str, Any]] = []

    for fp in files:
        rel = fp.relative_to(root).as_posix()
        text = fp.read_text(encoding="utf-8")
        lines = text.splitlines()
        n_lines = len(lines)
        folder = fp.parent.relative_to(root).as_posix()
        if fp.name != "__init__.py":
            folder_counts[folder] = folder_counts.get(folder, 0) + 1

        if _is_forbidden_name(fp):
            hard_errors.append(f"forbidden catch-all filename: {rel}")
        if n_lines > max_lines:
            hard_errors.append(f"file exceeds {max_lines} lines ({n_lines}): {rel}")
        elif n_lines > warn_lines:
            files_warn.append({"file": rel, "lines": n_lines})

        tree = ast.parse(text, filename=rel)
        hard_errors.extend(_check_boundaries(rel, tree))
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                cc = _cyclomatic_complexity(node)
                end_line = getattr(node, "end_lineno", node.lineno)
                fn_len = end_line - node.lineno + 1
                if cc > max_cc:
                    hard_errors.append(
                        f"function exceeds hard CC cap {max_cc} (CC={cc}): {rel}:{node.lineno}:{node.name}"
                    )
                elif cc > warn_cc:
                    cc_warn.append({"file": rel, "line": node.lineno, "function": node.name, "cc": cc, "lines": fn_len})

    for folder, count in sorted(folder_counts.items()):
        if count > max_folder_files:
            hard_errors.append(f"folder exceeds {max_folder_files} source files ({count}): {folder}")

    files_warn.sort(key=lambda x: -x["lines"])
    cc_warn.sort(key=lambda x: (-x["cc"], -x["lines"], x["file"]))
    return {
        "scanned_files": len(files),
        "hard_error_count": len(hard_errors),
        "hard_errors": hard_errors,
        "files_over_warn_lines": files_warn,
        "functions_over_warn_cc": cc_warn,
        "max_folder_files": max(folder_counts.values(), default=0),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="Print full JSON report")
    parser.add_argument("--max-lines", type=int, default=400)
    parser.add_argument("--warn-lines", type=int, default=300)
    parser.add_argument("--max-folder-files", type=int, default=12)
    parser.add_argument("--warn-cc", type=int, default=10)
    parser.add_argument("--max-cc", type=int, default=60)
    parser.add_argument("--strict-cc", action="store_true", help="Fail if any function exceeds --warn-cc")
    parser.add_argument("--strict-lines", action="store_true", help="Fail if any file exceeds --warn-lines")
    args = parser.parse_args(argv)

    rep = run_audit(
        REPO_ROOT,
        max_lines=args.max_lines,
        warn_lines=args.warn_lines,
        max_folder_files=args.max_folder_files,
        warn_cc=args.warn_cc,
        max_cc=args.max_cc,
    )
    if args.json:
        print(json.dumps(rep, indent=2, ensure_ascii=False))
    else:
        print(
            f"CODE_QUALITY scanned={rep['scanned_files']} hard_errors={rep['hard_error_count']} "
            f"files_gt_{args.warn_lines}={len(rep['files_over_warn_lines'])} "
            f"fns_cc_gt_{args.warn_cc}={len(rep['functions_over_warn_cc'])} "
            f"max_folder_files={rep['max_folder_files']}"
        )
        for err in rep["hard_errors"]:
            print(f"ERROR: {err}", file=sys.stderr)
    failed = rep["hard_error_count"] > 0
    if args.strict_cc and rep["functions_over_warn_cc"]:
        failed = True
    if args.strict_lines and rep["files_over_warn_lines"]:
        failed = True
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
