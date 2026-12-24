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
WEB_SRC_ROOT = "apps/web/src"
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
            child,
            (
                ast.If,
                ast.While,
                ast.For,
                ast.AsyncFor,
                ast.ExceptHandler,
                ast.With,
                ast.AsyncWith,
                ast.IfExp,
                ast.Assert,
            ),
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


def _iter_web_files(root: Path) -> list[Path]:
    base = root / WEB_SRC_ROOT
    if not base.is_dir():
        return []
    out: list[Path] = []
    for p in sorted(base.rglob("*")):
        if (
            p.is_file()
            and p.suffix in (".ts", ".tsx")
            and not p.name.endswith(".d.ts")
            and not any(part in EXCLUDE_DIRS for part in p.parts)
        ):
            out.append(p)
    return out


def _imported_modules(node: ast.AST) -> list[str]:
    if isinstance(node, ast.Import):
        return [alias.name for alias in node.names]
    if isinstance(node, ast.ImportFrom) and node.module:
        return [node.module]
    return []


def _check_boundaries(rel: str, tree: ast.AST) -> list[str]:
    violations: list[str] = []
    in_src = rel.startswith("src/vietmedia/")
    if not (in_src or rel.startswith("apps/")):
        return violations
    for node in ast.walk(tree):
        for mod in _imported_modules(node):
            ln = getattr(node, "lineno", 1)
            if mod == "offline" or mod.startswith("offline."):
                violations.append(f"{rel}:{ln} forbidden import '{mod}' from production")
            if in_src and (mod == "apps" or mod.startswith("apps.")):
                violations.append(f"{rel}:{ln} forbidden import '{mod}' from src/vietmedia")
    return violations


def _scan_text_patterns(rel: str, text: str) -> list[str]:
    errors: list[str] = []
    is_checker = rel == "offline/check_code_quality.py"
    for idx, line in enumerate(text.splitlines(), start=1):
        for label, pat in _SECRET_PATTERNS:
            if pat.search(line):
                errors.append(f"secret pattern ({label}): {rel}:{idx}")
        if not is_checker:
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
            for i in range(max(0, len(stmts) - window + 1)):
                digest = hashlib.sha1("\n".join(stmts[i : i + window]).encode("utf-8")).hexdigest()[:16]
                seen[digest].add(f"{rel}:{node.name}")
    dups = [
        " <-> ".join(sorted(locs)[:3]) for locs in seen.values() if len({loc.split(":", 1)[0] for loc in locs}) >= 2
    ]
    return sorted(set(dups))


def _audit_python_file(
    fp: Path,
    root: Path,
    *,
    max_lines: int,
    max_fn_lines: int,
    max_cc: int,
    folder_counts: dict[str, int],
    parsed: list[tuple[str, ast.AST]],
) -> list[str]:
    errors: list[str] = []
    rel = fp.relative_to(root).as_posix()
    text = fp.read_text(encoding="utf-8")
    n_lines = len(text.splitlines())
    folder = fp.parent.relative_to(root).as_posix()
    if fp.name != "__init__.py":
        folder_counts[folder] = folder_counts.get(folder, 0) + 1
    if _is_forbidden_name(fp):
        errors.append(f"forbidden catch-all filename: {rel}")
    if n_lines > max_lines:
        errors.append(f"file exceeds {max_lines} lines ({n_lines}): {rel}")
    errors.extend(_scan_text_patterns(rel, text))
    tree = ast.parse(text, filename=rel)
    parsed.append((rel, tree))
    errors.extend(_check_boundaries(rel, tree))
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            cc = _cyclomatic_complexity(node)
            fn_len = getattr(node, "end_lineno", node.lineno) - node.lineno + 1
            if fn_len > max_fn_lines:
                errors.append(f"function exceeds {max_fn_lines} lines ({fn_len}): {rel}:{node.lineno}:{node.name}")
            if cc > max_cc:
                errors.append(f"function exceeds CC cap {max_cc} (CC={cc}): {rel}:{node.lineno}:{node.name}")
    return errors


def _audit_web_files(root: Path, *, max_lines: int, folder_counts: dict[str, int]) -> tuple[int, list[str]]:
    web_files = _iter_web_files(root)
    errors: list[str] = []
    for fp in web_files:
        rel = fp.relative_to(root).as_posix()
        text = fp.read_text(encoding="utf-8")
        n_lines = len(text.splitlines())
        folder = fp.parent.relative_to(root).as_posix()
        folder_counts[folder] = folder_counts.get(folder, 0) + 1
        if _is_forbidden_name(fp):
            errors.append(f"forbidden catch-all filename: {rel}")
        if n_lines > max_lines:
            errors.append(f"file exceeds {max_lines} lines ({n_lines}): {rel}")
        errors.extend(_scan_text_patterns(rel, text))
    return len(web_files), errors


def run_audit(
    root: Path = REPO_ROOT,
    *,
    max_lines: int = 300,
    max_fn_lines: int = 40,
    max_folder_files: int = 12,
    max_cc: int = 10,
    dup_window: int = 8,
) -> dict[str, Any]:
    """Scan Python and TypeScript/TSX source files and enforce strict quality gates."""
    py_files, folder_counts, hard_errors, parsed = _iter_python_files(root), {}, [], []
    cfg = {"max_lines": max_lines, "max_fn_lines": max_fn_lines, "max_cc": max_cc}
    for fp in py_files:
        hard_errors.extend(_audit_python_file(fp, root, **cfg, folder_counts=folder_counts, parsed=parsed))
    web_count, web_errors = _audit_web_files(root, max_lines=max_lines, folder_counts=folder_counts)
    hard_errors.extend(web_errors)
    hard_errors.extend(
        f"folder exceeds {max_folder_files} source files ({count}): {folder}"
        for folder, count in sorted(folder_counts.items())
        if count > max_folder_files
    )
    dup_blocks = _collect_duplicate_blocks(parsed, window=dup_window)
    hard_errors.extend(f"cross-file duplicate block (>={dup_window} stmts): {dup}" for dup in dup_blocks)
    return {
        "scanned_files": len(py_files) + web_count,
        "scanned_python_files": len(py_files),
        "scanned_web_files": web_count,
        "hard_error_count": len(hard_errors),
        "hard_errors": hard_errors,
        "duplicate_block_count": len(dup_blocks),
        "max_folder_files": max(folder_counts.values(), default=0),
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="Print full JSON report")
    parser.add_argument("--root", type=Path, default=REPO_ROOT)
    parser.add_argument("--max-lines", type=int, default=300)
    parser.add_argument("--max-fn-lines", type=int, default=40)
    parser.add_argument("--max-folder-files", type=int, default=12)
    parser.add_argument("--max-cc", type=int, default=10)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    rep = run_audit(
        args.root,
        max_lines=args.max_lines,
        max_fn_lines=args.max_fn_lines,
        max_folder_files=args.max_folder_files,
        max_cc=args.max_cc,
    )
    if args.json:
        print(json.dumps(rep, indent=2, ensure_ascii=False))
    else:
        print(
            f"CODE_QUALITY scanned={rep['scanned_files']} py={rep['scanned_python_files']} "
            f"web={rep['scanned_web_files']} hard_errors={rep['hard_error_count']} "
            f"dups={rep['duplicate_block_count']} max_folder_files={rep['max_folder_files']}"
        )
        for err in rep["hard_errors"]:
            print(f"ERROR: {err}", file=sys.stderr)
    return 1 if rep["hard_error_count"] > 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())
