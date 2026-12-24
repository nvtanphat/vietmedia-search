"""Offline R3 (evidence-conditioned reasoning + safe AST arithmetic) ablation helpers.

Kept strictly outside production `src/vietmedia/` for offline ablation reproducibility.
"""

from __future__ import annotations

import ast
import operator
import re
from typing import Any

import numpy as np

from .retrieval import DIGIT_RE, canonical_num_set, norm_vi

_REASON_ARITH_CUES = (
    "tổng ",
    "chênh lệch",
    "nhiều hơn",
    "ít hơn",
    "gấp mấy",
    "cao hơn",
    "thấp hơn",
    "hơn hay kém",
    "tăng bao nhiêu",
    "giảm bao nhiêu",
    "trung bình",
    "hiệu số",
)
_SAFE_BINOPS: dict[type[ast.operator], Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}
_SAFE_UNARYOPS: dict[type[ast.unaryop], Any] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def needs_evidence_conditioning(question_vi: str, num_images: int) -> bool:
    """Trigger joint extraction/filtering only for multi-image or arithmetic/comparative cases."""
    if num_images >= 2:
        return True
    q = f" {norm_vi(question_vi)} "
    return any(cue in q for cue in _REASON_ARITH_CUES)


def build_evidence_extract_prompt(question_vi: str, evidence_ids: list[str]) -> str:
    """Single joint VLM extraction prompt across all supplied images."""
    tags = ", ".join(evidence_ids)
    return (
        f"Bạn được cung cấp {len(evidence_ids)} hình ảnh theo thứ tự: {tags}.\n"
        "Với MỖI ảnh, ghi đúng 1 dòng ngắn gọn trích số liệu/thông tin trực tiếp trả lời câu hỏi, "
        "hoặc ghi `KHÔNG CÓ` nếu ảnh không liên quan.\n"
        "Nếu cần tính toán số học, thêm dòng cuối: `EXPR: <biểu thức chỉ gồm số và + - * / ()>`.\n"
        "Không bịa số. Định dạng:\n" + "\n".join(f"[{eid}]: ..." for eid in evidence_ids) + f"\nCâu hỏi: {question_vi}"
    )


def _parse_ev_notes(raw_text: str, valid_set: set[str]) -> tuple[dict[str, str], str | None]:
    notes: dict[str, str] = {}
    expr: str | None = None
    for line in str(raw_text or "").splitlines():
        if not (s := line.strip()):
            continue
        if m_expr := re.match(r"^(?:EXPR|BIỂU THỨC)\s*:\s*(.+)$", s, flags=re.IGNORECASE):
            expr = m_expr.group(1).strip().strip("`")
        elif (m_ev := re.match(r"^\[?(ev_\d+)\]?\s*:\s*(.+)$", s, flags=re.IGNORECASE)) and m_ev.group(
            1
        ).lower() in valid_set:
            notes[m_ev.group(1).lower()] = m_ev.group(2).strip()
    return notes, expr


def parse_evidence_extraction(raw_text: str, evidence_ids: list[str]) -> dict[str, Any]:
    """Parse joint per-image notes, classify relevant vs distractor IDs, and extract optional EXPR."""
    notes, expr = _parse_ev_notes(raw_text, set(evidence_ids))
    absent_tokens = ("không có", "khong co", "không liên quan", "n/a", "none")
    relevant_ids, dropped_distractors = [], []
    for eid in evidence_ids:
        note = notes.get(eid)
        nlow = norm_vi(note) if note is not None else ""
        if note is not None and (nlow in absent_tokens or nlow.startswith("không có")):
            dropped_distractors.append(eid)
        else:
            relevant_ids.append(eid)
    return {
        "notes": notes,
        "relevant_ids": relevant_ids,
        "dropped_distractors": dropped_distractors,
        "all_absent": bool(evidence_ids) and len(dropped_distractors) == len(evidence_ids),
        "expr": expr,
        "parsed_count": len(notes),
    }


def _eval_binop(node: ast.BinOp) -> float:
    left, right = _eval_ast_node(node.left), _eval_ast_node(node.right)
    if isinstance(node.op, ast.Div) and abs(right) < 1e-12:
        raise ZeroDivisionError("division by zero")
    return float(_SAFE_BINOPS[type(node.op)](left, right))


def _eval_ast_node(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_ast_node(node.body)
    if isinstance(node, ast.Constant) and not isinstance(node.value, bool) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_UNARYOPS:
        return float(_SAFE_UNARYOPS[type(node.op)](_eval_ast_node(node.operand)))
    if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_BINOPS:
        return _eval_binop(node)
    raise ValueError(f"Disallowed AST node: {type(node).__name__}")


def _operands_grounded(operands: list[str], source_text: str) -> bool:
    src_nums = canonical_num_set(source_text)
    return all(op in src_nums or (op.lstrip("0") or "0") in src_nums for op in operands)


def safe_eval_arithmetic(expr: str, source_text: str) -> str | None:
    """Safely evaluate simple arithmetic only when every operand appears in extracted observations."""
    if not expr or len(expr) > 80:
        return None
    clean = re.sub(r"(\d),(\d)", r"\1.\2", expr.strip()).replace("×", "*").replace("÷", "/").replace("−", "-")
    if not re.fullmatch(r"[0-9+\-*/().\s]+", clean):
        return None
    operands = DIGIT_RE.findall(clean)
    if len(operands) < 2 or not _operands_grounded(operands, source_text):
        return None
    try:
        val = _eval_ast_node(ast.parse(clean, mode="eval"))
    except (SyntaxError, ValueError, ZeroDivisionError, OverflowError):
        return None
    if not np.isfinite(val):
        return None
    return str(int(round(val))) if abs(val - round(val)) < 1e-9 else f"{val:.4f}".rstrip("0").rstrip(".")


def build_conditioned_qa_question(
    question_vi: str,
    notes: dict[str, str],
    kept_ids: list[str],
    calc_result: str | None = None,
) -> str:
    """Augment question lightly with verified source-linked facts while keeping option_c_direct_wrapper."""
    lines = [f"- [{eid}]: {notes[eid][:180]}" for eid in kept_ids if eid in notes]
    if calc_result is not None:
        lines.append(f"- [kiểm chứng phép tính]: {calc_result}")
    if not lines:
        return question_vi
    return f"{question_vi}\n(Bằng chứng liên quan:\n" + "\n".join(lines) + ")"
