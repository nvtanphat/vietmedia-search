"""Automated code-organization, complexity, duplication, hardcoding, secret, and boundary checker."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SCAN_ROOTS = ("apps", "src", "offline")
EXCLUDE_DIRS = {
    ".git",
    "__pycache__",
    ".venv",
    "node_modules",
    ".next",
    "dist",
    "runs",
    "data",
    "releases",
    "migrations",
}
BAD_STEMS = {"utils", "helpers", "helper", "util", "common_utils", "misc"}

_SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("private_key", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----")),
    ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("github_token", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{36,}\b")),
    ("hf_token", re.compile(r"\bhf_[A-Za-z0-9]{30,}\b")),
    ("openai_key", re.compile(r"\bsk-[A-Za-z0-9_-]{32,}\b")),
    ("kaggle_key_literal", re.compile(r"""["']KAGGLE_KEY["']\s*[:=]\s*["'][0-9a-f]{32}["']""")),
)
_HARDCODE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("windows_user_path", re.compile(r"""["'][A-Za-z]:\\(?:Users|LastDance)\\""")),
    ("fabricated_logprob", re.compile(r"mean_logprob\s*=\s*-?\d+\.\d+")),
)


def _is_forbidden_name(path: Path) -> bool:
    stem = path.stem.lower()
    return stem in BAD_STEMS or stem.endswith("_helpers") or stem.endswith("_utils")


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


def _scan_text_patterns(rel: str, text: str) -> list[str]:
    errors: list[str] = []
    for idx, line in enumerate(text.splitlines(), start=1):
        for label, pat in _SECRET_PATTERNS:
            if pat.search(line):
                errors.append(f"secret pattern ({label}): {rel}:{idx}")
        if rel != "offline/check_code_quality.py":
            for label, pat in _HARDCODE_PATTERNS:
                if pat.search(line):
                    errors.append(f"hardcoding violation ({label}): {rel}:{idx}")
    return errors


def _collect_duplicate_blocks(parsed: list[tuple[str, ast.AST]], window: int = 8) -> list[str]:
    seen: dict[str, set[str]] = defaultdict(set)
    for rel, tree in parsed:
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            stmts = [ast.dump(s, include_attributes=False) for s in node.body]
            if len(stmts) < window:
                continue
            for i in range(len(stmts) - window + 1):
                digest = hashlib.sha1("\n".join(stmts[i : i + window]).encode("utf-8")).hexdigest()[:16]
                seen[digest].add(f"{rel}:{node.name}")
    dups: list[str] = []
    for locs in seen.values():
        files = {loc.split(":", 1)[0] for loc in locs}
        if len(files) >= 2:
            dups.append(" <-> ".join(sorted(locs)[:3]))
    return sorted(set(dups))


def run_audit(
    root: Path = REPO_ROOT,
    *,
    max_lines: int = 400,
    prod_max_lines: int = 300,
    warn_lines: int = 300,
    max_folder_files: int = 12,
    warn_cc: int = 10,
    prod_max_cc: int = 28,
    max_cc: int = 60,
    dup_window: int = 8,
) -> dict[str, Any]:
    """Scan Python source files and return hard violations and advisory metrics."""
    files = _iter_python_files(root)
    folder_counts: dict[str, int] = {}
    hard_errors: list[str] = []
    files_warn: list[dict[str, Any]] = []
    cc_warn: list[dict[str, Any]] = []
    parsed: list[tuple[str, ast.AST]] = []

    for fp in files:
        rel = fp.relative_to(root).as_posix()
        is_prod = rel.startswith(("src/", "apps/"))
        text = fp.read_text(encoding="utf-8")
        n_lines = len(text.splitlines())
        folder = fp.parent.relative_to(root).as_posix()
        if fp.name != "__init__.py":
            folder_counts[folder] = folder_counts.get(folder, 0) + 1

        if _is_forbidden_name(fp):
            hard_errors.append(f"forbidden catch-all filename: {rel}")
        file_cap = prod_max_lines if is_prod else max_lines
        if n_lines > file_cap:
            hard_errors.append(f"file exceeds {file_cap} lines ({n_lines}): {rel}")
        elif n_lines > warn_lines:
            files_warn.append({"file": rel, "lines": n_lines})

        hard_errors.extend(_scan_text_patterns(rel, text))
        tree = ast.parse(text, filename=rel)
        parsed.append((rel, tree))
        hard_errors.extend(_check_boundaries(rel, tree))
        fn_cap = prod_max_cc if is_prod else max_cc
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                cc = _cyclomatic_complexity(node)
                fn_len = getattr(node, "end_lineno", node.lineno) - node.lineno + 1
                if cc > fn_cap:
                    hard_errors.append(f"function exceeds CC cap {fn_cap} (CC={cc}): {rel}:{node.lineno}:{node.name}")
                elif cc > warn_cc:
                    cc_warn.append({"file": rel, "line": node.lineno, "function": node.name, "cc": cc, "lines": fn_len})

    for folder, count in sorted(folder_counts.items()):
        if count > max_folder_files:
            hard_errors.append(f"folder exceeds {max_folder_files} source files ({count}): {folder}")
    dup_blocks = _collect_duplicate_blocks(parsed, window=dup_window)
    for dup in dup_blocks:
        hard_errors.append(f"cross-file duplicate block (>={dup_window} stmts): {dup}")

    files_warn.sort(key=lambda x: -x["lines"])
    cc_warn.sort(key=lambda x: (-x["cc"], -x["lines"], x["file"]))
    return {
        "scanned_files": len(files),
        "hard_error_count": len(hard_errors),
        "hard_errors": hard_errors,
        "duplicate_block_count": len(dup_blocks),
        "files_over_warn_lines": files_warn,
        "functions_over_warn_cc": cc_warn,
        "max_folder_files": max(folder_counts.values(), default=0),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="Print full JSON report")
    parser.add_argument("--max-lines", type=int, default=400)
    parser.add_argument("--prod-max-lines", type=int, default=300)
    parser.add_argument("--warn-lines", type=int, default=300)
    parser.add_argument("--max-folder-files", type=int, default=12)
    parser.add_argument("--warn-cc", type=int, default=10)
    parser.add_argument("--prod-max-cc", type=int, default=28)
    parser.add_argument("--max-cc", type=int, default=60)
    parser.add_argument("--strict-cc", action="store_true")
    parser.add_argument("--strict-lines", action="store_true")
    args = parser.parse_args(argv)

    rep = run_audit(
        REPO_ROOT,
        max_lines=args.max_lines,
        prod_max_lines=args.prod_max_lines,
        warn_lines=args.warn_lines,
        max_folder_files=args.max_folder_files,
        warn_cc=args.warn_cc,
        prod_max_cc=args.prod_max_cc,
        max_cc=args.max_cc,
    )
    if args.json:
        print(json.dumps(rep, indent=2, ensure_ascii=False))
    else:
        print(
            f"CODE_QUALITY scanned={rep['scanned_files']} hard_errors={rep['hard_error_count']} "
            f"dups={rep['duplicate_block_count']} files_gt_{args.warn_lines}={len(rep['files_over_warn_lines'])} "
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
